"""
깊이 스트림 켜고 끄기 (depth_switch_node): 깊이를 쓰는 라이프사이클 노드가 active 일 때만 D435 깊이를 켬.

깊이를 쓰는 노드 (기본값):
  head  카메라 /head/camera   ← /box_pose_node (상자 위치 인식), /lane_grid_node (2D 주행)
  wrist 카메라 /camera/camera ← /box_pose_node

사용하는 노드 중 하나라도 active 면 그 카메라의 enable_depth 를 true, 모두 아니면 off_delay 초 뒤 false.
상태 토픽 사용자 (<cam>.status_users, std_msgs/String, 마지막 값 유지): 값이 'running' 으로 시작하면 사용 중.
  head 기본 /camera_calib/status (lane_nav camera_calib_tf: 카메라 보정이 깊이로 바닥을 잼, 2026-12-21 —
  없으면 차선 주행 중이 아닐 때 깊이가 꺼져 있어 보정이 '60초 안에 못 끝남' 으로 실패)
realsense2_camera 의 enable_depth 는 실행 중에 바꿀 수 있는 파라미터 (스테레오 모듈만 다시 켜지고
컬러는 그대로). 켜는 데 1~2 초 걸림.

컬러 해상도 (2026-12-24, 원형 표적의 안쪽 링까지 읽으려고):
  wrist 카메라 ← /victim_box_node 가 active 인 동안만 1920x1080x15, 아니면 off_delay 초 뒤 원래 해상도로.
  원래 해상도 = 올리기 전에 카메라에서 읽은 값 (이 노드가 올려 둔 채 다시 켜졌으면 <cam>.color_base).
  rgb_camera.color_profile 을 바꾼 뒤 enable_color=true 를 '한 번만' 보냄 → 드라이버가 컬러를 멈췄다가 새
  해상도로 다시 켬 (영상이 1~3 초 끊김). enable_color 를 false → true 로 잇달아 보내면 안 됨: 드라이버의 스트림
  갱신 스레드(_profile_changes_mutex 를 잡고 파라미터 선언)와 파라미터 콜백이 서로 기다려 카메라 노드가 영영
  멈춤 (2026-12-24 실차). 같은 이유로 갱신을 일으키는 설정(깊이 포함) 사이는 QUIET_S 이상 띄움.
  지원 안 하는 값(USB 2 연결 등)은 드라이버가 되돌리므로, 다시 읽어 확인한 뒤에만 켬. 켠 뒤 camera_info 로
  새 해상도 영상이 오는지 보고, VERIFY_S 안에 안 오면 원래 해상도로 되돌림 (이번 활성 동안은 다시 안 올림).
  끄려면 -p wrist.color_high:="''"

사용 노드 상태는 각 노드의 ~/transition_event (rclpy 라이프사이클 노드가 자동으로 냄) 로 바로 알고,
period 마다 ~/get_state 로도 확인 (이 노드가 늦게 떠도, 이벤트를 놓쳐도 맞춰짐).
카메라 쪽도 period 마다 enable_depth 를 읽어 다르면 다시 설정 (카메라가 다시 켜져도 맞춰짐).
사용 노드가 없거나 응답이 없으면 active 가 아닌 것으로 봄.

사용:
    ros2 run luco_vision depth_switch_node
    ros2 run luco_vision depth_switch_node --ros-args -p wrist.camera_node:=/wrist/camera

이 노드가 없으면 깊이는 카메라를 띄운 설정(보통 켜짐) 그대로.
"""
import time

import rclpy
from lifecycle_msgs.msg import State, TransitionEvent
from lifecycle_msgs.srv import GetState
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import GetParameters, SetParameters
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo
from std_msgs.msg import String

DEFAULT_STATUS_USERS = {
    # 3D Nav VICTIM 단계 (luco3dnav victim_detector): 카메라를 쓰는 동안 running (2026-12-21)
    'head': ['/camera_calib/status', '/victim_detector/head/status'],
    'wrist': ['/victim_detector/wrist/status'],
}
# 카메라 → (컬러 해상도를 올릴 사용 노드, 올릴 프로파일, 원래 값을 모를 때 되돌릴 프로파일)
DEFAULT_COLOR = {
    'wrist': (['/victim_box_node'], '1920x1080x15', '640x480x15'),
}
COLOR_PARAM = 'rgb_camera.color_profile'
COLOR_CHECK_S = 0.5         # 프로파일을 넣은 뒤 드라이버가 되돌렸는지 읽어 보기까지
QUIET_S = 4.0               # 스트림 갱신을 일으키는 설정 사이 최소 간격 (드라이버 교착 방지)
VERIFY_S = 7.0              # 컬러를 다시 켠 뒤 새 해상도 영상을 기다리는 시간
COLOR_TIMEOUT_S = 10.0      # 전환 중 카메라가 응답이 없으면 포기하고 다시 시도
DEFAULT_USERS = {
    'head': ('/head/camera', ['/box_pose_node', '/lane_grid_node']),
    'wrist': ('/camera/camera', ['/box_pose_node']),
}


def want_depth(active_users, off_since, now, off_delay):
    """
    깊이를 True(켬) / False(끔) / None(그대로) 중 어떻게 할지.

    active_users: 지금 active 인 사용 노드 수. off_since: 마지막으로 사용자가 없어진 시각
    (사용자가 있으면 None). 작업 전환(상자 → 주행) 사이에 껐다 켜지 않게, 사용자가 없어진 뒤
    off_delay 동안은 그대로 둠 (켜져 있으면 켠 채로, 꺼져 있으면 켜지 않음).
    """
    if active_users > 0:
        return True
    if off_since is not None and now - off_since < off_delay:
        return None
    return False


def norm_profile(s):
    """'1920,1080,15' / '1920 x 1080 x 15' → '1920x1080x15' (비교용)."""
    return 'x'.join(s.lower().replace(',', 'x').replace(' ', '').split('x'))


class DepthSwitch(Node):

    def __init__(self):
        super().__init__('depth_switch_node')
        cams = self.declare_parameter('cameras', list(DEFAULT_USERS)).value
        self.period = self.declare_parameter('period', 1.0).value
        self.off_delay = self.declare_parameter('off_delay', 3.0).value
        self.cams = {}
        self.states = {}                    # 사용 노드 → 최근 상태 id
        self.status_busy = {}               # 상태 토픽 → 'running' 중인지
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        for cam in cams:
            node, users = DEFAULT_USERS.get(cam, (f'/{cam}/camera', []))
            node = self.declare_parameter(f'{cam}.camera_node', node).value.rstrip('/')
            users = [u.rstrip('/') for u in
                     self.declare_parameter(f'{cam}.users', users).value]
            status_users = [t for t in self.declare_parameter(
                f'{cam}.status_users', DEFAULT_STATUS_USERS.get(cam, [''])).value if t]
            for topic in status_users:
                if topic not in self.status_busy:
                    self.status_busy[topic] = False
                    self.create_subscription(String, topic,
                                             lambda msg, t=topic: self.on_status(t, msg), latched)
            self.cams[cam] = {
                'node': node, 'users': users, 'status_users': status_users,
                'off_since': time.monotonic(), 'depth': None,
                'get': self.create_client(GetParameters, f'{node}/get_parameters'),
                'set': self.create_client(SetParameters, f'{node}/set_parameters'),
                'busy': False,
                'quiet_until': 0.0,         # 이 시각까지 스트림 갱신을 일으키는 설정을 안 보냄
            }
            c_users, high, base = DEFAULT_COLOR.get(cam, ([''], '', ''))
            c_users = [u.rstrip('/') for u in
                       self.declare_parameter(f'{cam}.color_users', c_users).value if u]
            high = norm_profile(self.declare_parameter(f'{cam}.color_high', high).value)
            base = norm_profile(self.declare_parameter(f'{cam}.color_base', base).value)
            self.cams[cam].update({
                'color_users': c_users if high else [], 'high': high, 'base': base,
                'color_off_since': time.monotonic(),
                'color_seq': None,          # 전환 중이면 {'target', 't0'}
                'color_dirty': False,       # 프로파일을 바꿨는데 컬러를 아직 다시 안 켬
                'rejected': None,           # 거절됐거나 영상이 안 나온 프로파일 (계속 다시 시도하지 않게)
                'verify': None,             # 영상 확인 중이면 {'target', 't0'}
            })
            if self.cams[cam]['color_users']:
                self.create_subscription(CameraInfo, f'{node}/color/camera_info',
                                         lambda msg, c=cam: self.on_info(c, msg),
                                         qos_profile_sensor_data)
            for user in users + self.cams[cam]['color_users']:
                if user in self.states:
                    continue
                self.states[user] = State.PRIMARY_STATE_UNKNOWN
                self.create_subscription(TransitionEvent, f'{user}/transition_event',
                                         lambda msg, u=user: self.on_event(u, msg), 10)
        self.state_clients = {u: self.create_client(GetState, f'{u}/get_state')
                              for u in self.states}
        self.create_timer(self.period, self.tick)
        self.get_logger().info('깊이 스위치: ' + ', '.join(
            f'{c} {v["node"]} ← {v["users"] + v["status_users"]}' for c, v in self.cams.items()))
        for c, v in self.cams.items():
            if v['color_users']:
                self.get_logger().info(f'컬러 해상도: {c} {v["high"]} ← {v["color_users"]}')

    def on_status(self, topic, msg):
        busy = msg.data.startswith('running')
        if busy != self.status_busy[topic]:
            self.get_logger().info(f'{topic}: {"사용 중" if busy else "끝"} ({msg.data[:40]})')
        self.status_busy[topic] = busy
        self.update(time.monotonic())

    def on_event(self, user, msg):
        self.states[user] = msg.goal_state.id
        self.update(time.monotonic())
        for name, cam in self.cams.items():
            if user in cam['color_users']:
                self.read_color(name, cam)

    def poll_states(self):
        for user, client in self.state_clients.items():
            if not client.service_is_ready():
                self.states[user] = State.PRIMARY_STATE_UNKNOWN     # 노드 없음
                continue
            future = client.call_async(GetState.Request())
            future.add_done_callback(lambda f, u=user: self.on_state(u, f))

    def on_state(self, user, future):
        res = future.result()
        if res is not None:
            self.states[user] = res.current_state.id
            self.update(time.monotonic())

    def tick(self):
        self.poll_states()
        now = time.monotonic()
        self.update(now)
        for name, cam in self.cams.items():
            self.read_depth(cam)
            if cam['color_users']:
                self.read_color(name, cam)

    def update(self, now):
        """사용 노드 상태 → 카메라마다 원하는 깊이 상태를 정하고, 아는 값과 다르면 설정."""
        for name, cam in self.cams.items():
            active = sum(self.states[u] == State.PRIMARY_STATE_ACTIVE for u in cam['users']) + \
                sum(self.status_busy[t] for t in cam['status_users'])
            if active:
                cam['off_since'] = None
            elif cam['off_since'] is None:
                cam['off_since'] = now
            want = want_depth(active, cam['off_since'], now, self.off_delay)
            if want is not None and cam['depth'] is not None and cam['depth'] != want:
                self.set_depth(name, cam, want)

    def read_depth(self, cam):
        """카메라의 지금 enable_depth (카메라가 다시 켜져서 바뀐 것도 알도록 주기적으로 읽음)."""
        if not cam['get'].service_is_ready():
            cam['depth'] = None
            return
        future = cam['get'].call_async(GetParameters.Request(names=['enable_depth']))

        def done(f):
            res = f.result()
            ok = res is not None and res.values
            if ok and res.values[0].type == ParameterType.PARAMETER_BOOL:
                if cam['depth'] is None:
                    self.get_logger().info(
                        f'{cam["node"]} enable_depth={res.values[0].bool_value} (연결됨)')
                cam['depth'] = res.values[0].bool_value
                self.update(time.monotonic())
        future.add_done_callback(done)

    def set_depth(self, name, cam, on):
        now = time.monotonic()
        if (cam['busy'] or cam['color_seq'] is not None or now < cam['quiet_until']
                or not cam['set'].service_is_ready()):
            return                          # 다음 tick 에 다시
        cam['busy'] = True
        cam['quiet_until'] = now + QUIET_S
        value = ParameterValue(type=ParameterType.PARAMETER_BOOL, bool_value=on)
        future = cam['set'].call_async(SetParameters.Request(
            parameters=[Parameter(name='enable_depth', value=value)]))
        active = [u for u in cam['users'] if self.states[u] == State.PRIMARY_STATE_ACTIVE] + \
            [t for t in cam['status_users'] if self.status_busy[t]]

        def done(f):
            cam['busy'] = False
            res = f.result()
            if res is not None and res.results and res.results[0].successful:
                cam['depth'] = on
                self.get_logger().info(
                    f'{name} 깊이 {"켬" if on else "끔"} ({", ".join(active) or "사용 노드 없음"})')
            else:
                reason = res.results[0].reason if res is not None and res.results else '응답 없음'
                self.get_logger().warning(f'{name} enable_depth={on} 실패: {reason}')
        future.add_done_callback(done)

    # ---------------- 컬러 해상도 ----------------
    def call(self, client, request, done):
        """비동기 호출. 서비스가 없거나 실패하면 done(None)."""
        if not client.service_is_ready():
            done(None)
            return
        client.call_async(request).add_done_callback(
            lambda f: done(f.result() if f.exception() is None else None))

    def get_profile(self, cam, done):
        def on(res):
            ok = res is not None and res.values and \
                res.values[0].type == ParameterType.PARAMETER_STRING
            done(norm_profile(res.values[0].string_value) if ok else None)
        self.call(cam['get'], GetParameters.Request(names=[COLOR_PARAM]), on)

    def set_param(self, cam, name, value, done):
        """done(성공 여부)."""
        if isinstance(value, bool):
            v = ParameterValue(type=ParameterType.PARAMETER_BOOL, bool_value=value)
        else:
            v = ParameterValue(type=ParameterType.PARAMETER_STRING, string_value=value)
        self.call(cam['set'], SetParameters.Request(parameters=[Parameter(name=name, value=v)]),
                  lambda res: done(res is not None and bool(res.results)
                                   and res.results[0].successful))

    def on_info(self, name, msg):
        """컬러를 다시 켠 뒤 새 해상도 영상이 오는지 확인."""
        cam = self.cams[name]
        v = cam['verify']
        if v is not None and v['target'].startswith(f'{msg.width}x{msg.height}x'):
            cam['verify'] = None
            self.get_logger().info(f'{name} 컬러 {msg.width}x{msg.height} 영상 확인 '
                                   f'({time.monotonic() - v["t0"]:.1f}s)')

    def read_color(self, name, cam):
        """지금 프로파일을 읽어, 사용 노드 상태에 맞는 것과 다르면 전환 시작."""
        seq = cam['color_seq']
        if seq is not None:
            if time.monotonic() - seq['t0'] < COLOR_TIMEOUT_S:
                return
            self.get_logger().warning(f'{name} 컬러 해상도 전환 응답 없음, 다시 시도')
            cam['color_seq'] = None
        now = time.monotonic()
        v = cam['verify']
        if v is not None:
            if now - v['t0'] < VERIFY_S:
                return
            cam['verify'] = None
            if v['target'] == cam['high']:
                cam['rejected'] = cam['high']       # on_color 가 원래 해상도로 되돌림
                self.get_logger().warning(f'{name} 컬러 {v["target"]} 영상이 {VERIFY_S:.0f}s 동안 안 옴 '
                                          '→ 원래 해상도로 (USB 3 연결 / 대역폭 확인)')
            else:
                self.get_logger().error(f'{name} 컬러 {v["target"]} 영상이 안 옴 '
                                        '→ 카메라 노드를 다시 켤 것')
        if cam['busy'] or now < cam['quiet_until']:
            return
        if cam['color_dirty']:              # 전환하다 만 것부터 (컬러가 꺼져 있을 수 있음)
            self.start_color(name, cam)
            return
        self.get_profile(cam, lambda p: self.on_color(name, cam, p))

    def on_color(self, name, cam, profile):
        if profile is None or cam['color_seq'] is not None:
            return
        now = time.monotonic()
        active = [u for u in cam['color_users'] if self.states[u] == State.PRIMARY_STATE_ACTIVE]
        if active:
            cam['color_off_since'] = None
            cam['color_used'] = True
        else:
            if cam.pop('color_used', False):
                cam['color_off_since'] = now
            cam['rejected'] = None
        if profile != cam['high']:
            cam['base'] = profile           # 올리기 전 해상도를 기억
        want = want_depth(len(active), cam['color_off_since'], now, self.off_delay)
        if want is None:
            return
        target = cam['high'] if want and cam['rejected'] != cam['high'] else cam['base']
        if not target or target == profile:
            return
        self.switch_color(name, cam, target)

    def switch_color(self, name, cam, target):
        """프로파일 설정 → 받아들였는지 확인 → enable_color=true 한 번 (드라이버가 다시 켬)."""
        seq = cam['color_seq'] = {'target': target, 't0': time.monotonic()}

        def live():                         # 시간 초과로 버린 전환의 늦은 응답은 무시
            return cam['color_seq'] is seq

        def fail(why):
            cam['color_seq'] = None
            self.get_logger().warning(f'{name} 컬러 {target} 전환 실패: {why}')

        def on_set(ok):
            if not live():
                return
            cam['color_dirty'] = True       # 실패로 보여도 카메라에는 들어갔을 수 있음
            if not ok:
                fail('설정 응답 없음')
                return

            def later():
                self.destroy_timer(timer)
                if live():
                    self.get_profile(cam, on_check)
            timer = self.create_timer(COLOR_CHECK_S, later)

        def on_check(profile):
            if not live():
                return
            if profile is None:
                fail('확인 응답 없음')
            elif profile != target:
                cam['rejected'], cam['color_dirty'] = target, False
                fail(f'카메라가 지원하지 않음 ({profile} 그대로, USB 3 연결인지 확인)')
            else:
                self.start_color(name, cam)

        self.set_param(cam, COLOR_PARAM, target, on_set)

    def start_color(self, name, cam):
        """enable_color=true: 이미 true 여도 드라이버가 바뀐 프로파일을 보고 멈췄다 다시 켬. false 는 안 보냄."""
        seq = cam['color_seq'] = cam['color_seq'] or {'target': None, 't0': time.monotonic()}

        def done(ok):
            if cam['color_seq'] is not seq:
                return
            cam['color_seq'] = None
            if ok:
                cam['color_dirty'] = False
                if seq['target']:
                    cam['verify'] = {'target': seq['target'], 't0': time.monotonic()}
                self.get_logger().info(f'{name} 컬러 해상도 {seq["target"] or "다시 켬"}')
            else:
                self.get_logger().warning(f'{name} 컬러 다시 켜기 실패, 다시 시도')
        cam['quiet_until'] = time.monotonic() + QUIET_S
        self.set_param(cam, 'enable_color', True, done)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = DepthSwitch()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
