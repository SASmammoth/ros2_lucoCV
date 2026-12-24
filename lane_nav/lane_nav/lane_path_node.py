"""lane_path_node: 벽 격자 → 차로 중심 경로 /lane/path + 상태 머신 + 카메라 pan 목표 (명세 8~9장).

  /lane_grid (벽), /lane/known (본 칸), /lane/finish (노란 선), TF odom ← base_front
    → ④ 로봇이 있는 차로만 채우기 + 새는지 검사 → ⑤ 중심 경로 (core.center_path)
    → /lane/path (odom, yaw 포함), /lane/state, /lane/pan_target (camera_pan_joint, rad)

3단계: 경로와 상태만 만든다 (주행 명령 없음). 4단계에서 /lane/path 를 Nav2 FollowPath(RPP)로 보낸다.

상태 (명세 9장)
  IDLE    정지. ~/start → lane_grid_node 출발 가상 벽 → RUN
  RUN     경로를 path_rate 로 갱신. 노란 선 확정 → FINISH
  FINISH  경로를 노란 선 너머 (바퀴 뒤끝이 선을 finish_gap 만큼 넘은 곳) 에서 자름. 그 자리에 오면 DONE
  STOP    새는 것 leak_frames 연속 / 경로 < min_path_len 이 short_path_time 지속 / 격자가 sensor_timeout 넘게 안 옴
          → 원인이 사라지고 recover_frames 연속 정상이면 RUN(또는 FINISH) 로 복귀
  DONE    정지 유지. ~/stop 또는 ~/start 로 다시

서비스: ~/start, ~/stop, ~/scan (std_srvs/Trigger)
  ~/scan : 상태와 상관없이 팬으로 좌우 끝까지 한 번 훑음 (pan_rescan_time 초). lane_drive 가 제어기가
           104(갈 수 있는 궤적 없음)로 멈추면 부름 -> 격자가 옆 / 코너 출구를 다시 봐서 경로가 바뀜

라이프사이클 노드: 활성일 때만 격자 / TF 를 구독하고 path_rate 로 계산한다. 비활성이 되면 IDLE (팬 0 을 한 번 냄).
  autostart (기본 true) : 켜자마자 activate. lane_stack.launch.py 는 false 로 띄우고 lane_drive 가 켜고 끈다.
"""
import math
import time

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Path
import numpy as np
import rclpy
from rclpy.lifecycle import Node, State, TransitionCallbackReturn
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from std_msgs.msg import Float64, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener

from .core import center_path, ground
from .core.footprint import Footprint
from .ros_util import planar_pose, transform_to_matrix, yaw_to_quat

IDLE, RUN, FINISH, STOP, DONE = 'IDLE', 'RUN', 'FINISH', 'STOP', 'DONE'


class LanePathNode(Node):
    def __init__(self):
        super().__init__('lane_path_node')
        p = self.declare_parameter
        self.odom_frame = p('odom_frame', 'odom').value
        self.base_frame = p('base_frame', 'base_front').value
        self.pan_frame = p('pan_frame', 'camera_pan_link').value
        self.grid_node = p('grid_node', 'lane_grid_node').value
        # 외형 = 바퀴 (대회 기준 "바퀴가 선에 닿으면"). 몸체는 0.37 / 0.31 / 0.46
        self.fp = Footprint(front=p('robot_front', 0.292).value, rear=p('robot_rear', 0.292).value,
                            width=p('robot_width', 0.424).value)
        self.pp = center_path.PathParams(
            leak_dist=p('leak_dist', 0.50).value,
            d_goal_min=p('d_goal_min', 0.25).value,
            smooth_sigma=p('smooth_sigma', 0.20).value,
            path_step=p('path_step', 0.05).value,
            fill_front=p('fill_front', 0.60).value,
            goal_min_forward=p('goal_min_forward', 0.20).value,
            corner_len=p('corner_len', 0.60).value,
            corner_side=p('corner_side', 0.25).value,
            corner_unseen=p('corner_unseen', 0.06).value,
            goal_pass=p('goal_pass', 0.15).value,
            relax_target=p('relax_target', 0.04).value,
            min_wall_cells=p('min_wall_cells', 0).value,
            footprint=self.fp)
        self.path_rate = p('path_rate', 5.0).value
        self.leak_frames = p('leak_frames', 5).value
        self.min_path_len = p('min_path_len', 0.3).value
        self.short_path_time = p('short_path_time', 1.0).value
        self.sensor_timeout = p('sensor_timeout', 0.5).value
        self.recover_frames = p('recover_frames', 10).value
        self.finish_gap = p('finish_gap', 0.05).value       # 노란 선 너머 정지 여유 (바퀴 뒤끝 기준)
        self.finish_tol = p('finish_tol', 0.05).value       # 남은 경로가 이보다 짧으면 도착 (DONE)
        # 카메라 pan: 경로를 따라 pan_look 앞 점을 본다 (sim_track 에서 135° 코너 통과에 필요)
        self.pan_enable = p('pan_enable', True).value
        # 팬 목표만 경로(path_rate)보다 자주 계산 / 발행. 5 Hz 계단 목표는 모터가 돌다 멈추다 해서
        # 약 0.46 초 늦었음 (2026-12-22 bag). 사이 주기는 마지막 경로 + 지금 자세로 계산
        self.pan_hz = p('pan_hz', 30.0).value
        self.pan_look = p('pan_look', 1.0).value
        self.pan_limit = math.radians(p('pan_limit_deg', 55.0).value)
        self.pan_sign = p('pan_sign', 1.0).value           # URDF camera_pan_joint: 위에서 반시계 방향 +
        self.pan_xy = tuple(p('pan_xy', [0.268, 0.008]).value)   # TF 를 못 받을 때 (base_front)
        # 목표는 이 길이 이상인 경로로만 바꿈 (짧은 경로는 목표가 반대편으로 튀어 팬이 양 끝을 오감, 2026-12-16 bag)
        self.pan_min_path = p('pan_min_path', 0.4).value
        self.pan_rate = math.radians(p('pan_rate_deg', 90.0).value)   # 목표 변화 속도 제한 (흔들림 / 시야 공백)
        # STOP 이 이만큼 이어지면 팬으로 좌우 끝까지 훑어 코너 출구를 찾는다 (0 이면 안 함).
        # 2026-12-16 bag: 90° 가까운 코너에서 출구가 시야(팬 +24°) 밖이라 경로가 짧은 채로 멈춤
        self.pan_scan_after = p('pan_scan_after', 1.5).value
        self.pan_scan_rate = math.radians(p('pan_scan_rate_deg', 45.0).value)   # 훑을 때는 천천히 (흔들림)
        # ~/scan 한 번에 훑는 시간: 지금 각도 -> 한쪽 끝 -> 반대쪽 끝 (±55°, 45°/s 면 최대 약 3.7 초) + 여유
        self.pan_rescan_time = p('pan_rescan_time', 4.5).value

        self.state = IDLE
        self.reason = ''
        self.grid = None
        self.known = None
        self.grid_t = 0.0
        self.finish = None              # (점, 법선)
        self.path = None
        self.leak_n = 0
        self.short_t = 0.0
        self.good_n = 0
        self.pan_xy_tf = None
        self.path_len = 0.0
        self.pan_hold = 0.0             # 마지막으로 좋은 경로에서 정한 팬 목표 (STOP 중에도 유지)
        self.pan_cmd = 0.0              # 속도 제한을 건 실제 발행 값
        self.pan_t = 0.0                # 마지막으로 팬 목표를 낸 시각 (monotonic)
        self.stop_since = None          # STOP 에 들어간 시각 (팬 훑기)
        self.scan_dir = 0.0             # 훑는 방향 (+1 / -1, 0 = 안 훑는 중)
        self.scan_until = 0.0           # ~/scan 으로 훑는 끝 시각 (monotonic)

        self.tf_buf = Buffer()
        self.tf_listener = None
        self.io = []                    # 활성일 때만 있는 구독 / 타이머
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.latched = latched
        self.path_pub = self.create_publisher(Path, '/lane/path', 1)
        self.state_pub = self.create_publisher(String, '/lane/state', latched)
        self.pan_pub = self.create_publisher(Float64, '/lane/pan_target', 1)
        self.create_service(Trigger, '~/start', self.on_start)
        self.create_service(Trigger, '~/stop', self.on_stop)
        self.create_service(Trigger, '~/scan', self.on_scan)
        self.walls_cli = self.create_client(Trigger, f'/{self.grid_node}/start_walls')
        self.publish_state('대기')
        if self.declare_parameter('autostart', True).value:
            self.trigger_configure()
            self.trigger_activate()
        else:
            self.get_logger().info('비활성으로 대기 (lane_drive 가 출발할 때 활성)')

    # ---------------- 라이프사이클 ----------------
    def on_configure(self, state: State) -> TransitionCallbackReturn:
        return TransitionCallbackReturn.SUCCESS

    def on_activate(self, state: State) -> TransitionCallbackReturn:
        if not self.io:
            self.tf_buf.clear()
            self.tf_listener = TransformListener(self.tf_buf, self)
            self.grid, self.known, self.grid_t = None, None, 0.0
            self.io = [
                self.create_subscription(OccupancyGrid, '/lane_grid', self.on_grid, self.latched),
                self.create_subscription(OccupancyGrid, '/lane/known', self.on_known, self.latched),
                self.create_subscription(PoseStamped, '/lane/finish', self.on_finish, 1),
                self.create_timer(1.0 / self.path_rate, self.tick),
                self.create_timer(1.0 / self.pan_hz, self.pan_tick)]
        self.get_logger().info('활성: 격자 / TF 구독')
        return TransitionCallbackReturn.SUCCESS

    def on_deactivate(self, state: State) -> TransitionCallbackReturn:
        self.close_io()
        self.get_logger().info('비활성: IDLE, 구독 끊음')
        return TransitionCallbackReturn.SUCCESS

    def on_cleanup(self, state: State) -> TransitionCallbackReturn:
        self.close_io()
        return TransitionCallbackReturn.SUCCESS

    def on_shutdown(self, state: State) -> TransitionCallbackReturn:
        self.close_io()
        return TransitionCallbackReturn.SUCCESS

    def close_io(self):
        if self.state != IDLE:
            self.set_state(IDLE, '비활성')
        self.path = None
        if self.io:
            self.publish_path(None)                     # 빈 경로 (따라가던 쪽이 멈추게)
            self.publish_pan(None)                      # IDLE -> 팬 가운데 쪽으로
            self.publish_state('비활성')
        for x in self.io:
            if hasattr(x, 'cancel'):
                self.destroy_timer(x)
            else:
                self.destroy_subscription(x)
        self.io = []
        if self.tf_listener is not None:
            self.tf_listener.unregister()
            self.tf_listener = None

    def active(self):
        return bool(self.io)

    # ---------------- 입력 ----------------
    def on_grid(self, msg):
        self.grid = msg
        self.grid_t = time.monotonic()

    def on_known(self, msg):
        self.known = msg

    def on_finish(self, msg):
        q = msg.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        nv = np.array([math.cos(yaw), math.sin(yaw)])          # 로봇 → 선 (진행 방향)
        mid = np.array([msg.pose.position.x, msg.pose.position.y])
        # lane_grid_node 는 매 프레임 "로봇 → 선" 으로 법선 부호를 다시 정한다. 로봇 중심이 선을 넘으면
        # 부호가 뒤집혀 정지 평면이 선 뒤로 반사되므로, 처음 받은 방향에 맞춘다 (덮어쓰기 전에 비교)
        if self.finish is not None and nv @ self.finish[1] < 0:
            nv = -nv
        # 정지 평면 = 선 너머 (rear + finish_gap): 로봇 중심이 여기 서면 바퀴 뒤끝이 선을 finish_gap 넘음
        self.finish = (mid + nv * (self.fp.rear + self.finish_gap), nv)
        if self.state == RUN:
            self.set_state(FINISH, '노란 선 확정')

    def on_start(self, req, res):
        if not self.active():
            res.success, res.message = False, '비활성 (lane_drive 가 먼저 활성으로 바꿔야 함)'
            return res
        if not self.walls_cli.service_is_ready():
            res.success, res.message = False, f'{self.walls_cli.srv_name} 없음 (lane_grid_node 확인)'
            return res
        self.walls_cli.call_async(Trigger.Request())
        self.path, self.finish = None, None
        self.leak_n, self.short_t, self.good_n = 0, 0.0, 0
        self.pan_hold = 0.0
        self.set_state(RUN, '시작')
        res.success, res.message = True, '출발 가상 벽 요청, RUN'
        return res

    def on_scan(self, req, res):
        if not self.active() or not self.pan_enable or self.state in (IDLE, DONE):
            res.success = False
            res.message = f'훑지 않음 (상태 {self.state}, pan_enable {self.pan_enable})'
            return res
        self.scan_until = time.monotonic() + self.pan_rescan_time
        self.scan_dir = 0.0             # 마지막 목표 쪽부터
        self.get_logger().info(f'팬으로 다시 보기: {self.pan_rescan_time:.1f}초 동안 좌우 끝까지')
        res.success, res.message = True, f'{self.pan_rescan_time:.1f}초 훑기'
        return res

    def on_stop(self, req, res):
        self.scan_until = 0.0
        self.set_state(IDLE, '수동 정지')
        self.path = None
        res.success, res.message = True, 'IDLE'
        return res

    # ---------------- 한 주기 ----------------
    def set_state(self, state, reason=''):
        if state != self.state or reason != self.reason:
            text = f'{self.state} → {state}: {reason}'
            # rclpy 는 같은 호출 위치에서 로그 레벨이 바뀌면 에러 → 호출을 나눔
            if state == STOP:
                self.get_logger().warn(text)
            else:
                self.get_logger().info(text)
        if state == STOP and self.state != STOP:
            self.stop_since = time.monotonic()
        elif state != STOP:
            self.stop_since, self.scan_dir = None, 0.0
        self.state, self.reason = state, reason

    def robot_pose(self):
        T = transform_to_matrix(self.tf_buf.lookup_transform(self.odom_frame, self.base_frame,
                                                             Time()))
        if self.pan_xy_tf is None:
            try:
                Tp = transform_to_matrix(self.tf_buf.lookup_transform(self.base_frame,
                                                                      self.pan_frame, Time()))
                self.pan_xy_tf = (float(Tp[0, 3]), float(Tp[1, 3]))
            except TransformException:
                pass
        return planar_pose(T)

    def grids(self):
        g, k = self.grid, self.known
        if g is None or k is None:
            return None
        if (g.info.width, g.info.height) != (k.info.width, k.info.height) or \
           abs(g.info.origin.position.x - k.info.origin.position.x) > 1e-6 or \
           abs(g.info.origin.position.y - k.info.origin.position.y) > 1e-6:
            return None                     # 두 격자가 아직 같은 창이 아님 (다음 주기)
        shape = (g.info.height, g.info.width)
        walls = np.asarray(g.data, np.int8).reshape(shape) >= 50
        known = np.asarray(k.data, np.int8).reshape(shape) >= 50
        origin = (g.info.origin.position.x, g.info.origin.position.y)
        return walls, known, origin, g.info.resolution

    def tick(self):
        if self.state in (IDLE, DONE):
            self.path = None
            self.publish_path(None)         # 빈 경로: rviz 등에 지난 경로가 남지 않게
            self.publish_state(self.reason)
            return
        # 아래에서 일찍 끝나는 경우도 /lane/state 를 냄. 안 내면 토픽에 지난 값(IDLE 등)이 남아
        # lane_drive 가 진짜 이유 대신 'RUN 이 안 됨 (IDLE)' 로 실패함 (2026-12-16: pan TF 가 끊겨 격자가 안 옴)
        if time.monotonic() - self.grid_t > self.sensor_timeout:
            self.stop('격자(/lane_grid)가 안 옴 (lane_grid_node 로그: 영상 / 카메라 TF 확인)')
            self.publish_state(self.reason)
            return
        try:
            pose = self.robot_pose()
        except TransformException as e:
            self.stop(f'TF {self.odom_frame} ← {self.base_frame} 실패: {e}')
            self.publish_state(self.reason)
            return
        g = self.grids()
        if g is None:
            self.get_logger().warn('격자 / known 이 아직 없거나 창(origin)이 다름 → 이번 주기 건너뜀',
                                   throttle_duration_sec=2.0)
            self.publish_state(f'{self.reason} | 격자 / known 기다림')
            return
        walls, known, origin, res = g
        stop_line = self.finish if self.state in (FINISH, STOP) and self.finish else None
        t0 = time.perf_counter()
        r = center_path.plan(walls, known, origin, res, pose, self.pp, stop_line=stop_line)
        ms = (time.perf_counter() - t0) * 1000

        arrived = r.ok and self.state == FINISH and r.length < self.finish_tol
        if r.reason == 'at_stop_line' or arrived:
            # 정지 위치 도착 (경로 첫 자세가 이미 정지 평면 너머이거나, 남은 경로 < finish_tol)
            self.set_state(DONE, '노란 선 너머 도착')
            self.path = None
            self.publish_path(pose)
            self.publish_state(self.reason)
            return
        ok = True
        plen = 0.0
        if r.ok:
            self.leak_n = 0
            self.path = r.path
            plen = r.length
        elif r.leak:
            self.leak_n += 1                # 이번 경로는 버리고 직전 경로 유지
            ok = self.leak_n < self.leak_frames
            if not ok:
                self.stop(f'새는 것 {self.leak_n}회 연속 (maxD {r.max_d:.2f} m)')
        self.path_len = plen                # 이번 주기 경로 길이 (실패면 0 → 팬 목표 유지)
        if self.finish is None or self.state == RUN:
            self.short_t = self.short_t + 1.0 / self.path_rate if plen < self.min_path_len else 0.0
            if self.short_t >= self.short_path_time:
                ok = False
                self.stop(f'경로가 짧음 ({plen:.2f} m, {r.reason})')
        if self.state == STOP:
            self.good_n = self.good_n + 1 if ok and r.ok else 0
            if self.good_n >= self.recover_frames:
                self.set_state(FINISH if self.finish else RUN, f'정상 {self.good_n}회 → 복귀')
        self.publish_path(pose)
        clr = f'{r.min_clear * 100:.1f}cm' if math.isfinite(r.min_clear) else '-'
        self.publish_state(f'{self.reason} | len {plen:.2f} m clr {clr} maxD {r.max_d:.2f} '
                           f'{r.reason} {ms:.0f} ms')

    def pan_tick(self):
        """팬 목표만 따로 pan_hz 로 (경로 계산은 path_rate 그대로)."""
        pose = None
        if self.pan_enable and self.state in (RUN, FINISH):
            try:
                pose = self.robot_pose()
            except TransformException:
                pass                        # 목표 유지 (STOP 처리는 tick 이 함)
        self.publish_pan(pose)

    def stop(self, reason):
        self.good_n = 0
        self.set_state(STOP, reason)

    # ---------------- 출력 ----------------
    def publish_path(self, pose):
        m = Path()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = self.odom_frame
        if self.path is not None and self.state != STOP:
            for x, y, yaw in self.path:
                ps = PoseStamped()
                ps.header = m.header
                ps.pose.position.x, ps.pose.position.y = float(x), float(y)
                q = yaw_to_quat(float(yaw))
                ps.pose.orientation.z, ps.pose.orientation.w = q[2], q[3]
                m.poses.append(ps)
        self.path_pub.publish(m)

    def publish_pan(self, pose):
        """경로를 따라 pan_look 앞 점 방향 → camera_pan_joint 각도.

        - 목표는 RUN / FINISH 에서 길이 pan_min_path 이상인 경로로만 바꾼다
        - STOP 중에는 마지막 목표를 유지 (가운데로 돌리면 코너 출구를 다시 못 봐서 복귀 못 함, 2026-12-16 bag)
        - STOP 이 pan_scan_after 넘게 이어지면 좌우 끝까지 훑는다 (마지막 목표 쪽부터). 로봇은 멈춰 있고
          격자는 본 것을 기억하므로 출구가 한 번 보이면 경로가 살아나 RUN 으로 복귀
        - ~/scan 을 받으면 pan_rescan_time 동안 상태와 상관없이 같은 방식으로 훑는다
        - IDLE / DONE 이면 가운데. 발행 값은 pan_rate 로 속도 제한
        """
        if not self.pan_enable:
            return
        if self.state in (IDLE, DONE):
            self.pan_hold = 0.0
        elif pose is not None and self.path is not None and len(self.path) > 1 and \
                self.state in (RUN, FINISH) and self.path_len >= self.pan_min_path:
            seg = np.hypot(*np.diff(self.path[:, :2], axis=0).T)
            s = np.concatenate([[0.0], np.cumsum(seg)])
            look = self.path[min(int(np.searchsorted(s, self.pan_look)), len(self.path) - 1), :2]
            lb = ground.se2_inverse_apply(*pose, [look])[0]
            px, py = self.pan_xy_tf or self.pan_xy
            yaw = math.atan2(lb[1] - py, lb[0] - px)          # base_front 기준 왼쪽 +
            self.pan_hold = float(np.clip(self.pan_sign * yaw, -self.pan_limit, self.pan_limit))
        goal, rate = self.pan_hold, self.pan_rate
        now = time.monotonic()
        dt, self.pan_t = min(now - self.pan_t, 0.2), now    # 타이머가 밀려도 pan_rate 를 지키게 실제 간격으로
        rescan = now < self.scan_until and self.state not in (IDLE, DONE)
        long_stop = self.state == STOP and self.stop_since is not None and \
            self.pan_scan_after > 0 and now - self.stop_since > self.pan_scan_after
        if not rescan and not long_stop:
            self.scan_dir = 0.0
        if rescan or long_stop:
            if self.scan_dir == 0.0:
                self.scan_dir = 1.0 if self.pan_hold >= 0 else -1.0
            elif abs(self.pan_cmd - self.scan_dir * self.pan_limit) < 1e-3:
                self.scan_dir = -self.scan_dir          # 끝에 닿으면 반대로
            goal, rate = self.scan_dir * self.pan_limit, self.pan_scan_rate
        step = rate * dt
        self.pan_cmd += float(np.clip(goal - self.pan_cmd, -step, step))
        self.pan_pub.publish(Float64(data=self.pan_cmd))

    def publish_state(self, detail):
        self.state_pub.publish(String(data=f'{self.state} {detail}'))


def main():
    rclpy.init()
    node = LanePathNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
