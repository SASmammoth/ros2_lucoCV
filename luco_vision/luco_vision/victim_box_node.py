"""victim_box_node: 탐지 미션 4개(원형 표적 · 회전 원판 · QR · 하즈맷) 통합 라이프사이클 노드.

  tools/all_live.py 의 AllJudge(세그 1회 + 하즈맷 1회 → 미션별 판정 + 다수결)와 화면 구성(compose)을
  그대로 가져다 쓴다. 판정 결과는 all_live 와 같고, 입력이 카메라 직접 대신 ROS 영상 토픽이다.

  라이프사이클 (box_pose_node 와 같은 방식)
    configure  : 모델 로드 (세그 / 하즈맷 / WeChat). 몇 초 걸림
    activate   : 영상 구독 + 처리 스레드 시작
    deactivate : 구독 끊고 스레드 정지 (CPU 를 안 씀)
    cleanup    : 모델 해제
    autostart  : active (기본, all_live 처럼 바로 계속 판정) / inactive (모델만 올리고 대기, 태스크 플래너용)
                 / unconfigured

  태스크 플래너 규약 (luco_taskplanner Job, lane_drive 와 같음)
    /victim_box/start           (std_srvs/Trigger) missions 파라미터의 미션을 모두
    /victim_box/<미션>/start     (std_srvs/Trigger) 그 미션 하나만 (ring / rot / qr / hazmat)
    /victim_box/cancel          (std_srvs/Trigger) 지금 작업 취소
    /victim_box/reset           (std_srvs/Trigger) 다수결 · 트래커 초기화 (all_live 의 r 키)
    /victim_box/status          (std_msgs/String, 마지막 값 유지)
        waiting_start -> starting -> running: ring,qr (확정 0/2) -> succeeded: <결과> | failed: <이유>
    시작 요청은 바로 응답하고, 비활성이면 스스로 configure / activate. 끝나면(성공 / 실패 / 취소)
    작업 때문에 켰던 것이면 다시 비활성 (deactivate_on_finish).
    태스크 플래너 상태(planner_state_topic)가 planner_stage 에서 다른 것으로 바뀌면 작업을 끝낸다.

  확정 기준 (작업 중)
    ring   : 다수결 창(vote 프레임)이 찼고 level 1..min_levels 가 득표율 ≥ ring_ratio 이면 후보.
             level 1..levels 까지 다 확정되면 바로 끝, 아니면 ring_extra_wait 초 더 기다렸다가
             그때까지 확정된 level 로 끝 (예: C형 클램프 3개 중 2개만 보여도 통과, 결과에 '(L3 안 보임)')
    rot    : RotTracker DONE (TIMEOUT 이면 그 미션 실패)
    qr     : QRVoter 확정
    hazmat : 확정 목록이 비지 않고 hazmat_settle 초 동안 안 바뀜
    timeout 초 안에 다 확정 못 하면 failed (확정된 것은 같이 적음)

  발행
    /victim_box/status                     위 상태 (태스크 플래너, 모니터 로그)
    /victim_box/result                     확정 결과 한 줄 (작업 끝 = status 와 같은 글, 자유 실행 중엔
                                       새로 확정될 때 '<미션> <결과>', 마지막 값 유지)
    /victim_box/debug/image/compressed     all_live 화면 (JPEG, 구독자가 있을 때만, 최대 debug_fps)
    ~/state                            라이프사이클 상태 (모니터가 큰 칸을 VISION 으로)

  실행 (ultralytics 가 있는 python 이 필요. launch 가 venv 를 prefix 로 씀)
    ros2 launch luco_vision victim_box.launch.py
"""
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.lifecycle import Node, State, TransitionCallbackReturn
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import String
from std_srvs.srv import Trigger

TASKS = ['ring', 'rot', 'qr', 'hazmat']
NAME = {'ring': 'RING', 'rot': 'ROT', 'qr': 'QR', 'hazmat': 'HAZMAT'}

NO_IMAGE_S = 5.0        # 활성인데 영상이 이만큼 안 오면 경고 (해상도 전환 중 1~3 초 끊기는 것은 정상)


def tools_dir():
    """*_lib.py 가 있는 tools 폴더 (소스 → symlink-install, 아니면 share/luco_vision/tools)."""
    src = Path(__file__).resolve().parents[1] / 'tools'
    if (src / 'all_live.py').exists():
        return src
    from ament_index_python.packages import get_package_share_directory
    return Path(get_package_share_directory('luco_vision')) / 'tools'


def image_to_bgr(msg):
    """sensor_msgs/Image (bgr8 / rgb8 / mono8) → BGR uint8. cv_bridge 를 안 씀 (venv numpy 와 충돌 방지)."""
    enc = msg.encoding.lower()
    if enc in ('bgr8', 'rgb8'):
        a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
        a = a.reshape(msg.height, msg.width, 3)
        return a[..., ::-1].copy() if enc == 'rgb8' else a.copy()
    if enc == 'mono8':
        a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width]
        return cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
    raise ValueError(f'지원하지 않는 영상 인코딩: {msg.encoding}')


FONT = cv2.FONT_HERSHEY_DUPLEX


def fit_scale(text, w, h, max_h=0.55):
    """폭 w, 높이 h 칸에 들어가는 가장 큰 글자 배율 (글자 높이 <= h * max_h)"""
    (tw, th), _ = cv2.getTextSize(text, FONT, 1.0, 2)
    return min(h * max_h / max(th, 1), w / max(tw, 1))


def fit_text(img, text, rect, color, max_h=0.55, scale=None):
    """rect = (x, y, w, h) 안에 글씨 (scale 이 없으면 가능한 크게), 세로 가운데."""
    x, y, w, h = rect
    if scale is None:
        scale = fit_scale(text, w, h, max_h)
    th_px = max(1, int(round(2 * scale)))
    (_, th), _ = cv2.getTextSize(text, FONT, scale, th_px)
    org = (int(x), int(y + (h + th) / 2))
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), th_px + max(2, th_px), cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, th_px, cv2.LINE_AA)


class VisionNode(Node):
    def __init__(self):
        super().__init__('victim_box_node')
        p = self.declare_parameter
        sys.path.insert(0, str(tools_dir()))
        import paths            # tools/paths.py: 모델 기본 경로

        # 입력
        self.image_topic = p('image_topic', '/camera/camera/color/image_raw').value
        self.compressed = p('compressed', False).value     # true: <image_topic>/compressed 구독
        self.qos = (QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
                    if p('qos_reliable', True).value else qos_profile_sensor_data)
        # 활성화 뒤 카메라가 고해상도로 바뀔 때까지 (depth_switch_node 가 올림) 낮은 해상도 영상은 안 씀.
        # 섞이면 다수결 · 회전 추적이 틀어짐. 시간이 지나도 안 바뀌면 경고하고 그 해상도로 진행
        self.want_width = p('want_width', 0).value         # 0 = 안 기다림
        self.want_width_wait = p('want_width_wait', 8.0).value
        # 모델 / 판정 (all_live.py 옵션과 같은 이름 · 기본값)
        self.missions = [m for m in p('missions', TASKS).value if m in TASKS]
        self.args = SimpleNamespace(
            only=list(self.missions),
            weights=p('weights', str(paths.SEG_WEIGHTS)).value,
            hazmat_weights=p('hazmat_weights', str(paths.HAZMAT_WEIGHTS)).value,
            wechat=p('wechat', str(paths.WECHAT_DIR)).value,
            conf=p('conf', 0.25).value,
            ring_conf=p('ring_conf', 0.5).value,
            levels=p('levels', 3).value,
            min_levels=p('min_levels', 2).value,
            rel=p('rel', False).value,
            hazmat_conf=p('hazmat_conf', 0.5).value,
            hazmat_imgsz=p('hazmat_imgsz', 640).value,
            vote=p('vote', 15).value,
            skip=p('skip', 1.0).value,
            stop_deg=p('stop_deg', 10.0).value,
            max_t=p('max_t', 60.0).value,
        )
        # 작업(태스크 플래너) 확정 기준
        self.ring_ratio = p('ring_ratio', 0.6).value
        self.ring_extra_wait = p('ring_extra_wait', 5.0).value
        self.hazmat_settle = p('hazmat_settle', 2.0).value
        self.timeout = p('timeout', 60.0).value
        self.deactivate_on_finish = p('deactivate_on_finish', True).value
        self.planner_stage = p('planner_stage', 'VICTIM_BOX').value
        planner_topic = p('planner_state_topic', '/task_planner/state').value
        # 화면
        self.debug_fps = p('debug_fps', 5.0).value
        self.debug_scale = p('debug_scale', 0.6).value
        self.debug_quality = p('debug_quality', 85).value
        # monitor = all_live 화면(글씨 없이) + 위아래 결과 띠, 모니터 칸 비율에 맞춤 (기본)
        # full = all_live 화면 그대로, overlay = 왼쪽 원본만
        self.debug_layout = p('debug_layout', 'monitor').value
        self.debug_text_scale = p('debug_text_scale', 1.6).value   # full / overlay 글자 크기 배율
        self.debug_width = p('debug_width', 1600).value       # monitor: 보내는 영상 가로 (px)
        self.debug_aspect = p('debug_aspect', 1.42).value     # monitor: 가로 / 세로 (모니터 큰 칸 비율)
        self.show = p('show', False).value                    # true: 이 PC 에 cv2 창도 띄움
        autostart = p('autostart', 'active').value

        self.J = None                       # all_live.AllJudge (configure 에서)
        self.al = None                      # all_live 모듈
        self.lock = threading.Lock()        # J · 작업 상태
        self.frame_lock = threading.Lock()
        self.frame = None                   # 가장 최근 영상 메시지 (처리 스레드가 가져감)
        self.frame_evt = threading.Event()
        self.worker = None
        self.running = False                # 처리 스레드가 돌아야 함
        self.io = []
        self.lc_state = ''
        self.starting = False               # 작업 시작을 위해 activate 하는 중 (로그 구분)

        # 작업 상태 (태스크 플래너)
        self.job = None                     # None = 작업 없음, 아니면 dict (missions, t0, done, ...)
        self.pending_start = None           # 시작 요청된 미션 목록 (tick 이 configure / activate)
        self.finish_req = None              # 처리 스레드가 정한 끝 (text, warn) → tick 이 처리
        self.free = {}                      # 자유 실행 중 이미 알린 확정 (all_live 처럼 새로 확정된 것만 로그)
        self.ring_min_t = None              # 원형 표적 min_levels 까지 확정된 시각 (나머지 level 기다림)
        self.planner_state = ''
        self.last_status = None
        self.fps = 0.0
        self.t_prev = None
        self.t_debug = 0.0

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.status_pub = self.create_publisher(String, '/victim_box/status', latched)
        self.result_pub = self.create_publisher(String, '/victim_box/result', latched)
        self.debug_pub = self.create_publisher(CompressedImage,
                                               '/victim_box/debug/image/compressed', 1)
        self.state_pub = self.create_publisher(String, '~/state', latched)

        # 서비스는 상태와 상관없이 항상 있음 (부르는 쪽이 기다리다 멈추지 않게)
        srv_group = MutuallyExclusiveCallbackGroup()
        self.create_service(Trigger, '/victim_box/start',
                            lambda req, res: self.on_start(self.missions, res),
                            callback_group=srv_group)
        for m in TASKS:
            self.create_service(Trigger, f'/victim_box/{m}/start',
                                lambda req, res, m=m: self.on_start([m], res),
                                callback_group=srv_group)
        self.create_service(Trigger, '/victim_box/cancel', self.on_cancel, callback_group=srv_group)
        self.create_service(Trigger, '/victim_box/reset', self.on_reset, callback_group=srv_group)
        if planner_topic:
            self.create_subscription(String, planner_topic, self.on_planner, 10,
                                     callback_group=srv_group)
        self.create_timer(0.1, self.tick, callback_group=MutuallyExclusiveCallbackGroup())

        self.set_lc('unconfigured')
        self.status('waiting_start')
        if autostart in ('active', 'inactive'):
            self.trigger_configure()
            if autostart == 'active' and self.lc_state == 'inactive':
                self.trigger_activate()
        if self.lc_state == 'inactive':
            self.get_logger().info('비활성으로 대기 (/victim_box/start 또는 lifecycle activate)')

    # ---------------- 라이프사이클 ----------------
    def on_configure(self, state: State) -> TransitionCallbackReturn:
        t0 = time.time()
        try:
            import all_live     # ultralytics 를 불러옴 (configure 때만)
            self.al = all_live
            self.J = all_live.AllJudge(self.args)
        except (SystemExit, Exception) as e:     # 모델 폴더 없음, ultralytics 없음 등
            self.get_logger().error(f'모델 로드 실패: {e}')
            self.J = None
            return TransitionCallbackReturn.FAILURE
        self.set_lc('inactive')
        self.get_logger().info(
            f'configure: 미션 {",".join(self.missions)}, QR 판독기 {self.J.qr_mode}, '
            f'모델 로드 {time.time() - t0:.1f}s')
        return TransitionCallbackReturn.SUCCESS

    def on_activate(self, state: State) -> TransitionCallbackReturn:
        with self.lock:
            self.J.reset()
            self.free = {}
        self.open_io()
        self.set_lc('active')
        self.get_logger().info(f'활성: 구독 {self.input_topic()}' + (
            '' if self.starting else f', 자유 실행 (작업 없이 계속 판정): {",".join(self.missions)}'))
        return TransitionCallbackReturn.SUCCESS

    def on_deactivate(self, state: State) -> TransitionCallbackReturn:
        self.close_io()
        self.set_lc('inactive')
        self.get_logger().info('비활성: 영상 구독 끊음')
        return TransitionCallbackReturn.SUCCESS

    def on_cleanup(self, state: State) -> TransitionCallbackReturn:
        self.close_io()
        self.J = None
        self.set_lc('unconfigured')
        return TransitionCallbackReturn.SUCCESS

    def on_shutdown(self, state: State) -> TransitionCallbackReturn:
        self.close_io()
        self.J = None
        self.set_lc('finalized')
        return TransitionCallbackReturn.SUCCESS

    def set_lc(self, s):
        self.lc_state = s
        self.state_pub.publish(String(data=s))

    def input_topic(self):
        return self.image_topic + ('/compressed' if self.compressed else '')

    def open_io(self):
        if self.io:
            return
        typ = CompressedImage if self.compressed else Image
        self.io = [self.create_subscription(typ, self.input_topic(), self.on_image, self.qos)]
        self.running = True
        self.t_prev = None
        self.t_open = self.t_rx = time.monotonic()
        self.size_ok = self.want_width <= 0
        self.worker = threading.Thread(target=self.work_loop, daemon=True)
        self.worker.start()

    def close_io(self):
        for s in self.io:
            self.destroy_subscription(s)
        self.io = []
        self.running = False
        self.frame_evt.set()
        if self.worker is not None and self.worker is not threading.current_thread():
            self.worker.join(timeout=5.0)
        self.worker = None
        with self.frame_lock:
            self.frame = None
        if self.show:
            cv2.destroyAllWindows()

    # ---------------- 영상 처리 ----------------
    def on_image(self, msg):
        self.t_rx = time.monotonic()
        with self.frame_lock:
            self.frame = msg                # 처리가 느리면 중간 프레임은 버림 (항상 최신만)
        self.frame_evt.set()

    def work_loop(self):
        while self.running and rclpy.ok():
            if not self.frame_evt.wait(0.5):
                continue
            self.frame_evt.clear()
            with self.frame_lock:
                msg, self.frame = self.frame, None
            if msg is None or not self.running:
                continue
            try:
                if self.compressed:
                    img = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
                else:
                    img = image_to_bgr(msg)
            except ValueError as e:
                self.get_logger().error(str(e), throttle_duration_sec=5.0)
                continue
            if not self.size_ok and not self.check_size(img):
                continue
            st = msg.header.stamp
            t = st.sec + st.nanosec * 1e-9 if st.sec else time.time()
            try:
                with self.lock:
                    res = self.J(img, t)
                    was_running = self.job is not None and self.finish_req is None
                    self.after_frame()
                    # 방금 다 확정됐으면 debug_fps 와 상관없이 그 화면을 꼭 보냄 (모니터가 마지막 화면 유지)
                    done_now = was_running and self.finish_req is not None
                    self.publish_debug(img, res, force=done_now)
            except Exception as e:      # 한 프레임 실패로 노드가 죽지 않게
                self.get_logger().error(f'처리 실패: {e!r}', throttle_duration_sec=5.0)
            if self.t_prev is not None:
                self.fps = 0.8 * self.fps + 0.2 / max(t - self.t_prev, 1e-6)
            self.t_prev = t

    def check_size(self, img):
        """활성화 뒤 첫 판정 전: 영상이 want_width 이상이거나 기다릴 만큼 기다렸으면 True."""
        h, w = img.shape[:2]
        if w >= self.want_width:
            self.get_logger().info(f'영상 {w}x{h}, 판정 시작')
        elif time.monotonic() - self.t_open < self.want_width_wait:
            return False
        else:
            self.get_logger().warn(
                f'영상이 {w}x{h} 그대로 ({self.want_width_wait:.0f}s 기다림, 바란 폭 {self.want_width}) '
                '→ 이 해상도로 진행. depth_switch_node 가 떠 있는지, 카메라가 USB 3 인지 확인')
        self.size_ok = True
        return True

    # ---------------- 확정 판단 ----------------
    def confirmed(self, m):
        """미션 m 의 지금 확정 결과 문자열 (없으면 None, 실패면 'FAIL: ...')."""
        J = self.J
        if m == 'ring':
            return self.ring_confirmed()
        if m == 'rot':
            if J.rot_t.status == 'DONE':
                return J.rot_t.result
            if J.rot_t.status == 'TIMEOUT':
                return f'FAIL(시간 초과 {J.args.max_t:.0f}s, 변화 {J.rot_t.change:+.1f}deg)'
            return None
        if m == 'qr':
            return J.qr_v.result
        if m == 'hazmat':
            c = J.haz_v.confirmed()
            return ', '.join(sorted(c)) if c else None
        return None

    def ring_confirmed(self):
        """원형 표적: level 1..min_levels 확정이 기본, levels 까지 다 되면 바로, 아니면 ring_extra_wait 뒤."""
        J = self.J
        r = J.ring_v.result()
        n_max = J.args.levels
        n_min = max(1, min(J.args.min_levels, n_max))
        min_frames = max(1, J.args.vote // 2)       # 안쪽 level 은 가끔만 보이면 안 믿음

        def ok(lv):
            return lv in r and r[lv][1] >= self.ring_ratio and r[lv][2] >= min_frames

        if len(J.ring_v.hist) < J.args.vote or not all(ok(lv) for lv in range(1, n_min + 1)):
            self.ring_min_t = None
            return None
        n = n_min
        while n < n_max and ok(n + 1):
            n += 1
        if n < n_max:
            now = time.time()
            if self.ring_min_t is None:
                self.ring_min_t = now
                self.get_logger().info(f'RING L1~L{n} 확정, L{n + 1} 을 {self.ring_extra_wait:.0f}s 더 '
                                       '기다림 (안 보이면 그대로 통과)')
            if now - self.ring_min_t < self.ring_extra_wait:
                return None
        name = (lambda d: str(d)) if J.rel else (lambda d: self.al.ring_lib.DIR_NAME[d])
        text = ' '.join(f'L{lv}:{name(r[lv][0])}' for lv in range(1, n + 1))
        return text + (f' (L{n + 1} 안 보임)' if n < n_max else '')

    def after_frame(self):
        """한 프레임 처리 뒤 (lock 안): 새 확정 로그, 작업이면 끝났는지."""
        job = self.job
        if job is None:                     # 자유 실행: all_live 처럼 새로 확정된 것만 한 번씩
            for m in TASKS:
                if not self.J.on[m]:
                    continue
                c = self.confirmed(m)
                if c and c != self.free.get(m):
                    self.get_logger().info(f'{NAME[m]} 확정: {c}')
                    self.result_pub.publish(String(data=f'{NAME[m]} {c}'))
                self.free[m] = c
            return
        if self.finish_req is not None:
            return
        now = time.time()
        for m in job['missions']:
            if m in job['done']:
                continue
            c = self.confirmed(m)
            if m == 'hazmat' and c and not c.startswith('FAIL'):
                if c != job['haz_last']:
                    job['haz_last'], job['haz_t'] = c, now
                    self.get_logger().info(
                        f'HAZMAT 후보: {c} ({self.hazmat_settle:.0f}s 동안 안 바뀌면 확정)')
                if now - job['haz_t'] < self.hazmat_settle:
                    continue
            if c:
                job['done'][m] = c
                if c.startswith('FAIL'):
                    self.get_logger().warn(f'{NAME[m]} 실패: {c}')
                else:
                    self.get_logger().info(f'{NAME[m]} 확정: {c}')
        if len(job['done']) == len(job['missions']):
            text = self.result_text(job)
            fail = any(v.startswith('FAIL') for v in job['done'].values())
            self.finish_req = (('failed: ' if fail else 'succeeded: ') + text, fail)
        else:
            n = len(job['done'])
            self.status(f'running: {",".join(job["missions"])} (확정 {n}/{len(job["missions"])})')

    def result_text(self, job):
        return ' | '.join(f'{NAME[m]} {job["done"].get(m, "-")}' for m in job['missions'])

    # ---------------- 화면 ----------------
    def publish_debug(self, img, res, force=False):
        want_pub = self.debug_pub.get_subscription_count() > 0
        now = time.time()
        if not (want_pub or self.show):
            return
        if not force and now - self.t_debug < 1.0 / max(self.debug_fps, 0.1):
            return
        self.t_debug = now
        job = self.job
        if job is not None:
            extra = (f'JOB {",".join(job["missions"])}  {now - job["t0"]:.0f}/{self.timeout:.0f}s  '
                     f'done {len(job["done"])}/{len(job["missions"])}')
        else:
            extra = 'FREE RUN'
        if self.debug_layout == 'monitor':
            vis = self.monitor_view(img, res, now)
        elif self.debug_layout == 'overlay':
            vis = self.al.draw_all(img, res)
            s = self.al.VIEW_H / vis.shape[0]
            vis = cv2.resize(vis, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            k = self.debug_text_scale
            y = int(30 * k)
            for _, line, col in self.J.summary(res, live=True):
                self.al.put_lines(vis, [line], org=(10, y), scale=0.6 * k, color=col)
                y += int(28 * k)
            self.al.put_lines(vis, [f'{self.fps:.1f} fps  {extra}'],
                              org=(10, self.al.VIEW_H - 20), scale=0.55 * k)
        else:
            vis = self.al.compose(img, res, self.J, live=True, fps=self.fps, extra=extra,
                                  text_scale=self.debug_text_scale)
        if self.show:
            cv2.imshow('victim_box_node', vis)
            cv2.waitKey(1)
        if not want_pub:
            return
        if self.debug_scale != 1.0 and self.debug_layout != 'monitor':
            vis = cv2.resize(vis, None, fx=self.debug_scale, fy=self.debug_scale,
                             interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode('.jpg', vis, [cv2.IMWRITE_JPEG_QUALITY, int(self.debug_quality)])
        if ok:
            m = CompressedImage()
            m.header.stamp = self.get_clock().now().to_msg()
            m.format = 'jpeg'
            m.data = buf.tobytes()
            self.debug_pub.publish(m)

    def mission_text(self, m, res):
        """미션 m 의 결과 한 줄과 색: 확정 = 초록, 실패 = 빨강, 진행 중 = 노랑."""
        J, job, al = self.J, self.job, self.al
        done = job['done'].get(m) if job is not None else self.free.get(m)
        if done:
            return f'{NAME[m]} {done}', (al.RED if done.startswith('FAIL') else al.GREEN)
        if m == 'ring':
            r = res.get('ring')
            st = r.status.value if r is not None else '-'
            msg = f'{st}  vote {len(J.ring_v.hist)}/{J.args.vote}'
        elif m == 'rot':
            tr = J.rot_t
            msg = 'searching' if tr.t_start is None else f'{tr.status}  {tr.change:+.1f} deg'
        elif m == 'qr':
            q = res.get('qr')
            msg = 'reading' if q is not None and q.poly is not None else 'searching'
        else:
            c = J.haz_v.confirmed()
            msg = (', '.join(sorted(c)) + '  (settling)') if c else 'searching'
        return f'{NAME[m]} ... {msg}', al.YELLOW

    def monitor_view(self, img, res, now):
        """모니터 큰 칸용: all_live 화면(글씨 없이)을 debug_width 로 맞추고, 칸 비율(debug_aspect)이
        되게 위아래 띠를 붙여 위에는 미션 결과(크게), 아래에는 작업 상태를 씀. 글씨는 최종 해상도에서
        그려서 선명하게."""
        al = self.al
        body = al.compose(img, res, self.J, live=True, text=False)
        W = int(self.debug_width)
        s = W / body.shape[1]
        body = cv2.resize(body, (W, int(round(body.shape[0] * s))),
                          interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        H = max(int(round(W / max(self.debug_aspect, 0.1))), body.shape[0])
        band = H - body.shape[0]
        top_h = int(band * 0.62)
        bot_h = band - top_h
        out = np.zeros((H, W, 3), np.uint8)
        out[top_h:top_h + body.shape[0]] = body

        # 위: 미션 결과 2 × 2 (켜진 미션만, 1개면 한 줄 전체)
        items = [self.mission_text(m, res) for m in TASKS if self.J.on[m]]
        if items and top_h > 20:
            cols = 1 if len(items) == 1 else 2
            rows = (len(items) + cols - 1) // cols
            cw, ch = W // cols, top_h // rows
            pad = 24
            # 네 칸 글자 크기를 같게 (가장 긴 글이 들어가는 크기)
            sc = min(fit_scale(text, cw - 2 * pad, ch, 0.5) for text, _ in items)
            for i, (text, col) in enumerate(items):
                x0, y0 = (i % cols) * cw, (i // cols) * ch
                fit_text(out, text, (x0 + pad, y0, cw - 2 * pad, ch), col, scale=sc)
        # 아래: 작업 상태 (크게) + fps / 처리 시간 (작게)
        job = self.job
        if job is not None:
            line1 = (f'JOB  {now - job["t0"]:.0f}/{self.timeout:.0f}s   '
                     f'done {len(job["done"])}/{len(job["missions"])}')
            col1 = al.WHITE
        else:
            st = (self.last_status or 'FREE RUN').split(':')[0]
            line1 = st.upper() if st != 'waiting_start' else 'FREE RUN'
            col1 = al.GREEN if st == 'succeeded' else (al.RED if st == 'failed' else al.WHITE)
        ms = res.get('_ms', {})
        line2 = f'{self.fps:.1f} fps   ' + '  '.join(f'{n} {v:.0f}ms' for n, v in ms.items())
        if bot_h > 20:
            y0 = H - bot_h
            fit_text(out, line1, (24, y0, W - 48, int(bot_h * 0.6)), col1, max_h=0.42)
            fit_text(out, line2, (24, y0 + int(bot_h * 0.6), W - 48, bot_h - int(bot_h * 0.6)),
                     al.GRAY, max_h=0.4)
        return out

    # ---------------- 태스크 플래너 ----------------
    def status(self, s, warn=False):
        if s == self.last_status:
            return
        self.last_status = s
        self.status_pub.publish(String(data=s))
        if s.startswith('running'):
            return                      # 진행 개수는 로그를 어지럽히지 않게 (확정은 따로 로그)
        if warn:        # rclpy 는 한 줄에서 심각도를 바꿔 부르면 에러 → 줄을 나눔
            self.get_logger().warn(f'status: {s}')
        else:
            self.get_logger().info(f'status: {s}')

    def on_start(self, missions, res):
        missions = [m for m in missions if m in TASKS]
        not_loaded = [m for m in missions if m not in self.missions]
        if self.job is not None or self.pending_start is not None:
            res.success, res.message = False, '이미 실행 중 (/victim_box/cancel 먼저)'
        elif not missions:
            res.success, res.message = False, '켤 미션이 없음 (missions 파라미터 확인)'
        elif not_loaded:
            res.success, res.message = False, (
                f'모델을 안 불러온 미션: {",".join(not_loaded)} (missions 파라미터에 넣고 다시 실행)')
        else:
            self.pending_start = missions
            res.success, res.message = True, f'시작: {",".join(missions)}'
        if not res.success:
            self.get_logger().warn(f'시작 거부: {res.message}')
        return res

    def on_cancel(self, req, res):
        if self.job is None and self.pending_start is None:
            res.success, res.message = True, '실행 중인 작업 없음'
            return res
        if self.job is None:                # 아직 시작 전 (tick 이 안 돌았음)
            self.pending_start = None
            self.status('failed: 취소됨', warn=True)
        else:
            with self.lock:
                self.finish_req = ('failed: 취소됨', True)
        res.success, res.message = True, '취소'
        return res

    def on_reset(self, req, res):
        """다수결 · 트래커 초기화 (all_live 의 r 키). 작업 중이면 확정된 것도 지움."""
        if self.J is None:
            res.success, res.message = False, '모델이 안 불러와짐 (configure 전)'
            return res
        with self.lock:
            self.J.reset()
            self.free = {}
            if self.job is not None:
                self.job.update(done={}, haz_last=None, haz_t=0.0)
        self.get_logger().info('다수결 · 트래커 초기화')
        res.success, res.message = True, '초기화'
        return res

    def on_planner(self, msg):
        prev, self.planner_state = self.planner_state, msg.data
        if (self.planner_stage and prev == self.planner_stage and msg.data != prev
                and (self.job is not None or self.pending_start is not None)):
            with self.lock:
                self.finish_req = (f'failed: 태스크 플래너가 {self.planner_stage} 를 나감 ({msg.data})',
                                   True)

    def tick(self):
        """시작 요청 → configure / activate → 작업 시작, 시간 초과, 끝 처리 (라이프사이클 전환은 여기서만)."""
        if self.lc_state == 'active' and self.io and time.monotonic() - self.t_rx > NO_IMAGE_S:
            self.get_logger().warn(
                f'영상이 안 옴: {self.input_topic()} ({time.monotonic() - self.t_rx:.0f}s)',
                throttle_duration_sec=5.0)
            if self.job is not None and self.finish_req is None:
                self.status(f'running: {",".join(self.job["missions"])} (영상 없음, 카메라 확인)')
        if self.pending_start is not None:
            missions, self.pending_start = self.pending_start, None
            self.finish_req = None
            self.status('starting')
            was_active = self.lc_state == 'active'
            self.starting = True
            if self.lc_state == 'unconfigured':
                self.trigger_configure()
            if self.lc_state == 'inactive':
                self.trigger_activate()
            self.starting = False
            if self.lc_state != 'active':
                self.status(f'failed: 활성화 실패 ({self.lc_state}, 로그 확인)', warn=True)
                return
            with self.lock:
                self.J.on = {k: (k in missions) for k in TASKS}
                self.J.reset()
                self.ring_min_t = None
                self.job = {'missions': missions, 't0': time.time(), 'done': {},
                            'haz_last': None, 'haz_t': 0.0, 'activated': not was_active}
            self.get_logger().info(f'작업 시작: {",".join(missions)} (제한 {self.timeout:.0f}s)')
            self.status(f'running: {",".join(missions)} (확정 0/{len(missions)})')
            return
        if self.job is None:
            if self.finish_req is not None:     # 시작 전에 취소됨
                self.finish_req = None
            return
        with self.lock:
            if self.finish_req is None and time.time() - self.job['t0'] > self.timeout:
                done = self.result_text(self.job)
                left = [m for m in self.job['missions'] if m not in self.job['done']]
                self.finish_req = (f'failed: 시간 초과 {self.timeout:.0f}s, 미확정 {",".join(left)} '
                                   f'({done})', True)
            req, job = self.finish_req, self.job
            if req is None:
                return
        # 비활성은 작업을 지우기 전에 (그 사이 처리 스레드가 자유 실행으로 결과를 또 알리지 않게.
        # finish_req 가 있는 동안 after_frame 은 아무것도 안 함). 처리 스레드를 join 하므로 lock 밖에서
        if self.deactivate_on_finish and job['activated'] and self.lc_state == 'active':
            self.trigger_deactivate()
        with self.lock:
            self.job, self.finish_req = None, None
            self.J.on = {k: (k in self.missions) for k in TASKS}   # 자유 실행으로 돌아갈 때 전부
            self.free = {m: job['done'].get(m) for m in TASKS}     # 이미 알린 것은 다시 안 알림
        text, warn = req
        self.result_pub.publish(String(data=text[:300]))
        self.status(text[:300], warn)


def main(args=None):
    rclpy.init(args=args)
    node = VisionNode()
    ex = MultiThreadedExecutor(num_threads=3)
    ex.add_node(node)
    try:
        ex.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.close_io()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
