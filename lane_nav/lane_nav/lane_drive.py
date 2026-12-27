"""lane_drive: 차선 주행 모듈 (4단계). /lane/path 를 전용 제어기(Nav2 controller_server, RPP / MPPI)로 따라간다.

  drive.launch.py 가 띄움 (lane_nav.launch.py 와 같이).

  태스크 플래너 규약 (luco3dnav mission.py 와 같음)
    /lane_drive/start   (std_srvs/Trigger)  바로 응답. lane_path_node 를 시작(출발 가상 벽)하고 주행
    /lane_drive/cancel  (std_srvs/Trigger)  현재 목표 취소 → 정지, lane_path_node 정지
    /lane_drive/status  (std_msgs/String, 마지막 값 유지)
        waiting_start -> starting -> running | finishing | stopped: <lane_path_node 이유>
        -> succeeded | failed: <이유>

  주행 모드 (drive_mode 파라미터, 주행 중이 아닐 때만 바뀜. 지금 값은 /lane_drive/drive_mode, 마지막 값 유지)
    rpp        rpp_server       (/lane/controller_server, RPP)
    mppi       mppi_server      (/lane_mppi/controller_server, MPPI, 지역 지도 = 장애물)
    mppi_lane  mppi_lane_server (/lane_mppi_lane/controller_server, MPPI, 지역 지도 = 흰 선 벽)
    mppi_1218  mppi_1218_server (/lane_mppi_1218/controller_server, 12-18 처음 MPPI 그대로, 비교용)
    MPPI 모드는 장애물 앞 정지를 stop_guard(collision_monitor)에 맡기므로 stop_guard 가 비면 출발 거절.
    출발할 때 고른 제어기만 활성 (다른 제어기는 비활성). luco_monitor 2D DRIVE 가 이 파라미터를 바꿈.

  흐름
    /lane/path (odom, 자세 = 카메라 쪽) → 자세를 180° 돌려 base_footprint 앞(+x, 라이다 쪽) 기준으로
    → 고른 제어기의 FollowPath 액션 (controller_id LaneFollow) 을 send_rate 로 다시 보냄 (새 경로로 교체)
    → controller_server 가 cmd_vel 을 냄 (카메라 쪽 = base_footprint 뒤쪽이라 후진으로 달림:
      RPP allow_reversing / MPPI PathAngleCritic mode 2)
    /lane/state 가
      RUN / FINISH      → 경로를 계속 보냄
      STOP              → 목표 취소(정지)하고 기다림. hold_timeout 넘게 이어지면 실패
      DONE              → 목표 취소, succeeded. reset_on_finish 면 lane_path_node 정지(IDLE)
                          + lane_grid_node 격자 초기화 (벽 / 본 칸 / 출발 벽 / 노란 선): 다음 출발은 처음부터
    제어기가 목표를 거부/중단하면(충돌 예상, 진행 없음) retry_delay 뒤 다시. 다시 보낸 뒤 clear_time 동안 중단이
    없고, 막힌 자리에서 clear_dist / clear_yaw_deg 넘게 움직였으면 막힘이 풀린 것으로 봄 (기다리는 시간은 세지 않음).
    중단 코드가 rescan_codes(기본 104 = 제어기가 갈 궤적을 못 찾음, MPPI 차선 지도 빠듯한 구간)면 lane_path_node ~/scan
    으로 카메라를 좌우 끝까지 훑게 함 (격자가 옆 / 코너 출구를 다시 봄). 훑는 동안에도 retry_delay 뒤 목표를 다시
    보내 제어기가 계속 시도함 (MPPI 는 매번 궤적을 새로 뽑아서 계속 시도하면 결국 지나가는 경우가 많음, 실차 12-21).
    훑기는 한 번 막힐 때 rescan_max 번까지, 훑는 중(rescan_wait)에는 다시 부르지 않음.
    이 코드의 막힘은 rescan_hold_timeout(30 초), 그 밖은 hold_timeout(15 초) 넘으면 실패.
    단 MPPI 모드에서 104 막힘이 rpp_assist_after 이상이면 (0 = 첫 104 에서 바로) RPP 로 잠깐 (rpp_assist_time 2 초):
      RPP 제어기도 활성 -> 같은 경로를 RPP 로 rpp_assist_time 동안 -> RPP 목표 취소(정지) -> 0.2 초 뒤 MPPI 로
      다시 목표, RPP 는 비활성. 막힘 시간 처음부터.
      RPP 는 차선 지도를 안 보고 경로만 따라가서 빠듯한 구간을 지나감. 한 주행에 rpp_assist_max 번까지,
      다 쓴 뒤에는 rescan_hold_timeout 을 넘으면 실패.
    (기본 끔) 훑는 동안 지나온 차로 중심선을 따라 backup_dist 만큼 후진:
      주행 중 /lane/path 마다 crumb_ahead 앞 점(이미 차로 가운데로 들어간 점)을 모아 두고(crumbs),
      로봇 뒤쪽(base_footprint +x, 라이다 쪽)에 있는 점들을 lane_drive 가 직접 따라감 (차로 방향 + 중심선 쪽으로
      천천히 돌며 backup_speed, odom 으로 backup_dist 를 재서 멈춤) -> 직선이 아니라 차로를 따라 물러남.
      제어기에 맡기지 않는 이유: 104 는 지금 자세에서 모든 궤적이 선에 닿는다고 본 것이라, 후진 경로를 줘도 같은
      이유로 거부함 (시뮬 2026-12-21). 명령은 backup_cmd_topic (launch: 제어기와 같은 곳 -> collision_monitor).
      모은 점이 모자라면(출발 직후) 후진 없이 훑기만. backup_dist 0 이면 안 함.
      후진 쪽은 지나온 길이라 비어 있다고 봄 (라이다를 안 쓰면 그쪽 장애물은 못 봄).
    중단이 hold_timeout 넘게 이어지면 실패 (장애물이 비키길 기다림)

  팬 (pan_mode)
    none : 팬을 건드리지 않음 (bringup 의 LucoPanFixed 가 0 도, 또는 lane_nav.launch.py 의 pan_node)
    node : 출발할 때만 pan_node 를 실행하고 끝나면 끈다 (팔과 같은 U2D2 라 평소엔 못 켬)
      출발: [arm_release_service 호출] → pan_node 실행 → 노드가 뜨면 lane_path_node 시작
      끝  : 팬 가운데로 (pan_center_time) → pan_node 종료(SIGINT: 가운데 + 포트 닫음) → [arm_acquire_service]
            → 그 뒤에 succeeded / failed 를 냄 (다음 단계가 팔을 쓸 수 있게)
      pan_fixed_publish: pan_node 가 없는 동안 camera_pan_joint = 0 을 /joint_states 로
                         (bringup pan_fixed:=false 일 때 LucoPanFixed 대신. 보정 버튼 등으로
                         다른 pan_node 가 떠 있으면 내지 않음)
    상태: waiting_start -> preparing -> starting -> ... -> stopping -> succeeded | failed: <이유>

  라이프사이클 (managed_nodes, 기본 /lane/controller_server, /lane/collision_monitor, lane_grid_node,
    lane_path_node): 켜지면 configure 만 해 두고(비활성), 출발할 때 활성, 끝나면(succeeded / failed / 취소)
    다시 비활성. 차선 주행이 아닐 때는 영상 처리 / 지역 지도 / 제어기가 CPU 를 안 씀 (3D 주행과 같이 켜 둠).
    태스크 플래너 상태(planner_state_topic)가 LANE_DRIVE 에서 다른 것으로 바뀌면 실행 중이어도 끝내고 끈다
    (보통은 플래너가 /lane_drive/cancel 을 먼저 부름).

  출발 준비 (preparing): [노드 활성] -> [팔 해제] -> [pan_node]
    -> [격자 초기화 (reset_on_start): /lane_grid_node/reset 뒤 새 /lane_grid 가 한 번 올 때까지 기다림 (격자가 로봇 위치를 다시 잡아야 출발 가상 벽이 그려짐)] -> 경로 시작
"""
import math
import os
import re
import signal
import subprocess
import time

from action_msgs.msg import GoalStatus
from geometry_msgs.msg import TwistStamped
from nav2_msgs.action import FollowPath
from nav2_msgs.msg import SpeedLimit
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rcl_interfaces.msg import SetParametersResult
import rclpy
from rclpy.action import ActionClient
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger

from .core.turn import TurnSpeed
from .lifecycle_group import LifecycleGroup

IDLE, PREPARE, STARTING, RUNNING, CLEANUP = 'IDLE', 'PREPARE', 'STARTING', 'RUNNING', 'CLEANUP'
MODES = ('rpp', 'mppi', 'mppi_lane', 'mppi_1218')
PAN_CMD = ['ros2', 'run', 'luco_vision', 'pan_node', '--ros-args',
           '-p', 'target_topic:=/lane/pan_target']


def flip_path(msg):
    """자세를 z 축으로 180° (q * Rz(180)). 위치는 그대로. front_drive.py 의 /front/plan 과 반대 방향."""
    out = Path()
    out.header = msg.header
    for ps in msg.poses:
        q = ps.pose.orientation
        q.x, q.y, q.z, q.w = q.y, -q.x, q.w, -q.z
        out.poses.append(ps)
    return out


class LaneDrive(Node):
    def __init__(self):
        super().__init__('lane_drive')
        p = self.declare_parameter
        self.wait_start = p('wait_start', True).value
        self.controller_id = p('controller_id', 'LaneFollow').value
        # 주행 모드별 제어기 (위 docstring)
        self.drive_mode = p('drive_mode', 'mppi_lane').value
        ns = {m: 'lane' if m == 'rpp' else f'lane_{m}' for m in MODES}     # 기본 네임스페이스
        servers = {m: p(f'{m}_server', f'{ns[m]}/controller_server').value for m in MODES}
        actions = {m: p(f'{m}_action', f'/{ns[m]}/follow_path').value for m in MODES}
        self.stop_guard = p('stop_guard', 'lane/collision_monitor').value
        self.goal_checker_id = p('goal_checker_id', '').value
        self.path_node = p('lane_path_node', 'lane_path_node').value
        self.grid_node = p('lane_grid_node', 'lane_grid_node').value
        self.reset_on_finish = p('reset_on_finish', True).value   # 완주(DONE)하면 경로 / 격자 초기화
        self.reset_on_start = p('reset_on_start', True).value     # 출발할 때 격자 초기화 (태스크 플래너도)
        self.grid_wait = p('grid_wait_timeout', 3.0).value        # 초기화 뒤 새 격자를 기다리는 최대 시간
        self.send_rate = p('send_rate', 2.0).value              # 새 경로로 목표를 바꾸는 주기 (Hz)
        self.path_timeout = p('path_timeout', 1.0).value        # 경로가 이만큼 안 오면 정지
        self.hold_timeout = p('hold_timeout', 15.0).value       # lane STOP 이 이만큼 이어지면 실패
        self.retry_delay = p('retry_delay', 1.0).value
        self.clear_time = p('clear_time', 3.0).value         # 이만큼 중단이 없고
        self.clear_dist = p('clear_dist', 0.05).value        # 막힌 자리에서 이만큼(m) 또는
        self.clear_yaw = math.radians(p('clear_yaw_deg', 10.0).value)   # 이만큼 돌았으면 막힘 풀림
        # RPP 회전 감속: 경로가 꺾인 양 -> 속도 비율(%) 을 RPP 제어기 speed_limit 토픽으로 (core/turn.py)
        self.turn_slow = p('turn_slow', True).value
        self.turn = TurnSpeed(p('turn_slow_from_deg', 15.0).value, p('turn_slow_full_deg', 40.0).value,
                              p('turn_slow_min_pct', 50.0).value, p('turn_slow_hold', 1.0).value,
                              p('turn_slow_rise_pct', 50.0).value)
        speed_topic = p('speed_limit_topic', '/lane/speed_limit').value
        # 이 중단 코드면 카메라로 다시 보고 재시도 (위 docstring). 104 = controller patience exceeded
        self.rescan_codes = list(p('rescan_codes', [104]).value)
        self.rescan_max = p('rescan_max', 2).value
        self.rescan_wait = p('rescan_wait', 5.0).value   # 훑는 시간: pan_rescan_time(4.5) + 여유
        self.rescan_hold = p('rescan_hold_timeout', 30.0).value   # rescan_codes 막힘은 이만큼 넘어야 실패
        # 104 로 끼면 지나온 중심선을 따라 후진 (위 docstring)
        self.backup_dist = p('backup_dist', 0.0).value          # 12-21 기본 끔 (실차에서 선을 넘음)
        self.backup_speed = p('backup_speed', 0.17).value        # drive_guard 가 0.17 m/s 아래는 올림
        self.backup_max_w = p('backup_max_w', 0.25).value        # 후진 중 최대 각속도 (rad/s)
        self.backup_k_yaw = p('backup_k_yaw', 1.0).value         # 차로 방향 차이 -> 각속도
        self.backup_k_lat = p('backup_k_lat', 1.5).value         # 중심선까지 옆 거리 (m) -> 각속도
        self.backup_timeout = p('backup_timeout', 3.0).value
        backup_topic = p('backup_cmd_topic', '/lane/cmd_vel_raw').value
        self.crumb_ahead = p('crumb_ahead', 0.40).value          # 경로에서 이만큼 앞 점을 모음
        self.crumb_step = p('crumb_step', 0.02).value            # 모으는 간격
        self.crumb_keep = p('crumb_keep', 1.5).value             # 최근 이 길이만 남김
        odom_topic = p('odom_topic', '/diff_drive_controller/odom').value
        self.flip = p('flip_yaw', True).value
        # 팬 / 팔 (위 docstring)
        self.pan_mode = p('pan_mode', 'none').value
        self.pan_cmd = list(p('pan_node_cmd', PAN_CMD).value)
        self.pan_node_name = p('pan_node_name', 'pan_node').value
        self.pan_start_timeout = p('pan_start_timeout', 10.0).value
        self.pan_center_time = p('pan_center_time', 1.0).value
        self.pan_fixed_publish = p('pan_fixed_publish', False).value
        self.pan_joint = p('pan_joint', 'camera_pan_joint').value
        self.arm_timeout = p('arm_service_timeout', 10.0).value
        # 라이프사이클 (위 docstring). 비우면 노드 상태를 건드리지 않음
        # 제어기(servers)는 drive_mode 로 골라서 따로 더함
        managed = list(p('managed_nodes', ['lane/collision_monitor',
                                           'lane_grid_node', 'lane_path_node']).value)
        self.lc_timeout = p('lifecycle_timeout', 20.0).value
        self.planner_stage = p('planner_stage', 'LANE_DRIVE').value
        planner_topic = p('planner_state_topic', '/task_planner/state').value
        arm_rel = p('arm_release_service', '').value
        arm_acq = p('arm_acquire_service', '').value

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.status_pub = self.create_publisher(String, '/lane_drive/status', latched)
        self.create_subscription(Path, '/lane/path', self.on_path, 5)
        self.create_subscription(String, '/lane/state', self.on_state, latched)
        self.grid_t = -1e9              # 마지막 /lane_grid 받은 시각
        self.create_subscription(OccupancyGrid, '/lane_grid', self.on_grid, latched)
        self.create_service(Trigger, '/lane_drive/start', self.on_start)
        self.create_service(Trigger, '/lane_drive/cancel', self.on_cancel)
        self.drive_mode_pub = self.create_publisher(String, '/lane_drive/drive_mode', latched)
        # 제어기별: 라이프사이클 이름, FollowPath 액션 (서버 이름이 비면 그 제어기는 없음)
        self.ctrl = {k: (servers[k], ActionClient(self, FollowPath, actions[k]))
                     for k in servers if servers[k]}
        self.common = managed
        self.run_mode = self.drive_mode                  # 이번 주행의 모드 (출발할 때 정함)
        self.path_start = self.create_client(Trigger, f'/{self.path_node}/start')
        self.path_stop = self.create_client(Trigger, f'/{self.path_node}/stop')
        self.path_scan = self.create_client(Trigger, f'/{self.path_node}/scan')
        self.rescans = 0                # 지금 막힘에서 훑은 횟수
        # MPPI 가 104 로 오래 막히면 RPP 로 잠깐 (위 docstring)
        self.assist_after = p('rpp_assist_after', 5.0).value
        self.assist_time = p('rpp_assist_time', 2.0).value
        self.assist_max = p('rpp_assist_max', 3).value
        self.assist = None              # None / 'activating' / 'driving'
        self.assist_t = 0.0
        self.assists = 0                # 이번 주행에서 RPP 로 넘긴 횟수
        self.scan_until = 0.0           # 훑는 중이면 끝 시각
        self.create_subscription(Odometry, odom_topic, self.on_odom, 10)
        self.odom_pose = None           # 마지막 odom (x, y, yaw) base_footprint
        self.speed_pub = self.create_publisher(SpeedLimit, speed_topic, 10)
        self.crumbs = []                # 지나온 차로 중심선 점 [(x, y, yaw_base)], odom
        self.backup_pub = self.create_publisher(TwistStamped, backup_topic, 10)
        self.backup = None              # 후진 중: (시작 (x, y), 시작 시각, 따라갈 점 [(x, y)])
        self.grid_reset = self.create_client(Trigger, f'/{self.grid_node}/reset')
        self.arm_release = self.create_client(Trigger, arm_rel) if arm_rel else None
        self.arm_acquire = self.create_client(Trigger, arm_acq) if arm_acq else None
        self.js_pub = self.create_publisher(JointState, '/joint_states', 10) \
            if self.pan_fixed_publish else None
        self.pan_proc = None            # 실행 중인 pan_node (subprocess)
        self.pan_other, self.pan_seen_t = False, -1e9   # 다른 프로그램이 켠 pan_node 가 있음
        self.arm_released = False
        self.step, self.step_t, self.step_fut = '', 0.0, None
        self.final = None               # CLEANUP 뒤에 낼 (상태, warn)
        self.start_fut = None           # lane_path_node ~/start 응답

        why = self.mode_error(self.drive_mode)
        if why:
            self.get_logger().error(f'drive_mode {self.drive_mode}: {why} -> rpp')
            self.drive_mode = self.run_mode = 'rpp'
            self.set_parameters([Parameter('drive_mode', value='rpp')])
        # 처음엔 configure 까지만 (비활성). 제어기는 있는 것 모두
        self.lc = LifecycleGroup(self, managed + [srv for srv, _ in self.ctrl.values()])
        self.add_on_set_parameters_callback(self.on_params)
        self.planner_state = ''
        if planner_topic:
            self.create_subscription(String, planner_topic, self.on_planner, 10)
        self.mode = IDLE
        self.lane_state, self.lane_text = '', ''
        self.path, self.path_t = None, -1e9
        self.goal = None                # 현재 목표 핸들
        self.goal_seq = 0               # 보낸 목표 번호 (오래된 결과 무시용)
        self.cancel_seq = 0             # 이 번호까지의 목표는 취소된 것 (늦게 수락돼도 바로 취소)
        self.last_send = -1e9
        self.hold_since = None
        self.aborts = 0
        self.block_since = None         # 제어기 중단이 이어진 시작 시각
        self.block_pose = None          # 그때 자리 (odom x, y, yaw)
        self.last_abort = -1e9
        self.retry_at = 0.0
        self.start_t = 0.0
        self.last_status = None
        self.create_timer(0.1, self.tick)
        if self.js_pub is not None:
            self.create_timer(0.1, self.publish_fixed_pan)
        self.status('waiting_start')
        self.publish_drive_mode()
        self.get_logger().info(f'주행 모드 {self.drive_mode} (제어기 {", ".join(self.ctrl)}), '
                               f'/lane/path 를 따라감. '
                               f'{"/lane_drive/start 를 기다림" if self.wait_start else "켜자마자 출발"}, '
                               f'팬 {self.pan_mode}, 팔 해제 {arm_rel or "안 함"}')

    @staticmethod
    def now():
        return time.monotonic()

    def status(self, s, warn=False):
        if s == self.last_status:
            return
        self.last_status = s
        self.status_pub.publish(String(data=s))
        if warn:        # rclpy: 한 줄에서 로그 등급을 바꿔 부르면 ValueError -> 따로 호출 (mission.py 와 같음)
            self.get_logger().warn(f'status: {s}')
        else:
            self.get_logger().info(f'status: {s}')

    @property
    def follow(self):
        if self.assist == 'driving':
            return self.ctrl['rpp'][1]
        return self.ctrl[self.run_mode][1]

    @property
    def action_name(self):
        return self.follow._action_name

    def mode_error(self, mode):
        """이 모드로 달릴 수 없는 이유 ('' = 가능)."""
        if mode not in MODES:
            return f'{" / ".join(MODES)} 중 하나'
        if mode not in self.ctrl:
            return f'{mode} 제어기가 없음 (drive.launch.py with_mppi:=false)'
        if mode != 'rpp' and not self.stop_guard:
            return 'MPPI 는 장애물 앞 정지를 collision_monitor 에 맡김 (use_collision_monitor:=false)'
        return ''

    def on_params(self, params):
        for prm in params:
            if prm.name != 'drive_mode':
                continue
            mode = prm.value
            why = self.mode_error(mode) if self.mode == IDLE else '주행 중 (끝난 뒤 바꿀 것)'
            if why:
                self.get_logger().warn(f'drive_mode {mode} 거절: {why}')
                return SetParametersResult(successful=False, reason=why)
            if mode != self.drive_mode:
                self.get_logger().info(f'주행 모드 {self.drive_mode} -> {mode} (다음 출발부터)')
            self.drive_mode = mode
            self.publish_drive_mode()
        return SetParametersResult(successful=True)

    def publish_drive_mode(self):
        self.drive_mode_pub.publish(String(data=self.drive_mode))

    # ---------------- 입력 ----------------
    def on_path(self, msg):
        self.path = msg
        self.path_t = self.now()
        if self.mode == RUNNING and self.backup is None:
            self.add_crumb(msg)
        self.update_speed(msg)

    def update_speed(self, msg):
        """RPP 모드 주행 중이면 경로 회전량에 맞춰 감속. 그 밖(MPPI, 끼임 복구 RPP 2 초)은 100 %."""
        if self.mode != RUNNING:
            self.turn.reset()
            return
        if self.turn_slow and self.run_mode == 'rpp':
            pct = self.turn.update([(q.pose.position.x, q.pose.position.y) for q in msg.poses],
                                   self.now())
        else:
            self.turn.reset()
            pct = 100.0
        self.speed_pub.publish(SpeedLimit(percentage=True, speed_limit=pct))

    def on_odom(self, msg):
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.odom_pose = (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw)

    def on_grid(self, msg):
        self.grid_t = self.now()

    def on_state(self, msg):
        self.lane_text = msg.data
        self.lane_state = msg.data.split(' ', 1)[0] if msg.data else ''

    def on_planner(self, msg):
        prev, self.planner_state = self.planner_state, msg.data
        if prev == self.planner_stage and msg.data != prev and self.mode in (PREPARE, STARTING,
                                                                             RUNNING):
            self.end(f'failed: 태스크 플래너가 {self.planner_stage} 를 나감 ({msg.data})', warn=True)

    def on_start(self, req, res):
        if self.mode != IDLE:
            res.success, res.message = False, '이미 실행 중'
            return res
        why = self.mode_error(self.drive_mode)
        if why:
            res.success, res.message = False, f'주행 모드 {self.drive_mode}: {why}'
            self.status(f'failed: {res.message}', warn=True)
            return res
        # 제어기 액션 서버는 활성으로 바꾼 뒤에 확인 (configure 전에는 없음)
        need = [(self.path_start.srv_name, self.path_start.service_is_ready())]
        srv = self.ctrl[self.drive_mode][0]
        use = {'/' + n.strip('/') for n in self.common + [srv]}
        need += [(f'{n}/change_state', False) for n in self.lc.missing() if n in use]
        for cli in (self.arm_release, self.arm_acquire):
            if cli is not None:
                need.append((cli.srv_name, cli.service_is_ready()))
        missing = [n for n, ok in need if not ok]
        if missing:
            res.success, res.message = False, f'없음: {", ".join(missing)}'
            self.status(f'failed: {res.message}', warn=True)
            return res
        self.begin()
        res.success, res.message = True, '출발'
        return res

    def on_cancel(self, req, res):
        if self.mode == IDLE:
            res.success, res.message = True, '실행 중 아님'
            return res
        if self.mode == CLEANUP:
            res.success, res.message = True, '이미 정리 중'
            return res
        self.end('failed: 취소됨', warn=True)
        res.success, res.message = True, '취소'
        return res

    # ---------------- 상태 ----------------
    def begin(self):
        self.path, self.path_t = None, -1e9
        self.hold_since, self.aborts, self.retry_at = None, 0, 0.0
        self.block_since, self.last_abort = None, -1e9
        self.rescans = 0
        self.crumbs, self.backup = [], None
        self.assist, self.assists = None, 0
        self.lane_state = ''
        self.run_mode = self.drive_mode             # 이번 주행 동안 고정
        self.mode = PREPARE
        self.get_logger().info(f'출발 준비: 주행 모드 {self.run_mode} ({self.action_name})')
        self.status('preparing')
        self.prepare_next('')

    def prepare_next(self, done):
        """출발 준비 다음 단계: 노드 활성 -> 팔 해제 -> pan_node -> 격자 초기화 -> 경로 시작."""
        order = ['activate', 'arm', 'pan', 'grid']
        for step in order[order.index(done) + 1 if done in order else 0:]:
            if step == 'activate' and self.lc.items:
                self.lc.set_target('active', only=self.common + [self.ctrl[self.run_mode][0]])
                self.set_step('activate')
                return
            if step == 'arm' and self.arm_release is not None:
                self.set_step('arm', self.arm_release.call_async(Trigger.Request()))
                return
            if step == 'pan' and self.pan_mode == 'node':
                self.spawn_pan()
                return
            if step == 'grid' and self.reset_on_start:
                if self.grid_reset.service_is_ready():
                    self.set_step('grid', self.grid_reset.call_async(Trigger.Request()))
                    return
                self.get_logger().warn(f'{self.grid_reset.srv_name} 없음: 격자 초기화 없이 출발')
            if step == 'grid' and self.lc.items and done != 'grid':
                self.set_step('grid_wait')      # 막 활성: 처리된 프레임(자세)이 있어야 출발 가상 벽을 그림
                return
        self.go_starting()

    def go_starting(self):
        self.mode = STARTING
        self.start_t = self.now()
        self.status('starting')
        self.start_fut = self.path_start.call_async(Trigger.Request())

    def set_step(self, step, fut=None):
        self.step, self.step_t, self.step_fut = step, self.now(), fut

    def end(self, text, warn=False, stop_path=True):
        self.assist = None                  # 노드는 go_idle 이 모두 비활성으로
        self.stop_backup()
        self.cancel_goal()
        if stop_path and self.path_stop.service_is_ready():
            self.path_stop.call_async(Trigger.Request())
        if self.pan_proc is None and not self.arm_released:
            self.go_idle(text, warn)
            return
        # 팬 가운데 → pan_node 종료 → 팔 다시 잡기 → 그 뒤에 최종 상태 (tick_cleanup)
        self.mode = CLEANUP
        self.final = (text, warn)
        self.status('stopping')
        self.set_step('center' if self.pan_proc is not None else 'pan_exit')

    def go_idle(self, text, warn=False):
        """끝: 노드 비활성 + 최종 상태."""
        self.mode = IDLE
        self.lc.set_target('inactive')
        self.status(text, warn)

    def tick(self):
        t = self.now()
        self.lc.tick(t)
        if self.mode == IDLE:
            if not self.wait_start and self.follow.server_is_ready() \
                    and self.path_start.service_is_ready():
                self.wait_start = True          # 한 번만
                self.begin()
            return
        if self.mode == PREPARE:
            self.tick_prepare(t)
            return
        if self.mode == CLEANUP:
            self.tick_cleanup(t)
            return
        if self.pan_proc is not None and self.pan_proc.poll() is not None:
            self.pan_proc = None
            self.end('failed: pan_node 가 꺼짐 (U2D2 / 모터 확인)', warn=True)
            return
        if self.mode == STARTING:
            fut, self.start_fut = self.start_fut, None
            if fut is not None and not fut.done():
                self.start_fut = fut                    # 아직 응답 없음
            elif fut is not None:
                r = fut.result()
                if r is None or not r.success:          # 거절 이유를 그대로 (예: 비활성)
                    why = getattr(r, 'message', '응답 없음')
                    self.end(f'failed: lane_path_node 출발 거절 ({why})', warn=True)
                    return
            if self.lane_state in ('RUN', 'FINISH'):
                self.mode = RUNNING
            elif t - self.start_t > 5.0:
                self.end(f'failed: lane_path_node 가 RUN 이 안 됨 ({self.lane_text or "상태 없음"})',
                         warn=True)
            return

        self.tick_backup(t)
        if self.tick_assist(t):
            return
        st = self.lane_state
        if st == 'DONE':
            if self.reset_on_finish:
                self.reset_lane()
            self.end('succeeded', stop_path=self.reset_on_finish)
            return
        if st == 'IDLE':
            self.end('failed: lane_path_node 가 멈춤 (IDLE)', warn=True)
            return
        stale = t - self.path_t > self.path_timeout
        empty = self.path is None or not self.path.poses
        if st == 'STOP' or stale or empty:
            self.cancel_goal()
            self.hold_since = self.hold_since or t
            # 상태는 이유만 (lane_path_node 의 '| len ..' 수치는 매번 바뀌어 상태가 계속 갱신됨)
            why = re.sub(r'\s*\(.*?\)', '', self.lane_text.split('|')[0]).strip() if st == 'STOP' \
                else ('경로가 안 옴' if stale else '빈 경로')
            if t - self.hold_since > self.hold_timeout:
                self.end(f'failed: {self.hold_timeout:.0f}초 넘게 멈춤 ({why})', warn=True)
            else:
                self.status(f'stopped: {why}'[:120])
            return
        if self.hold_since is not None and self.block_since is not None:
            self.block_since += t - self.hold_since     # lane STOP 으로 서 있던 시간은 막힘에 안 셈
        self.hold_since = None
        # 다시 보낸 뒤 clear_time 동안 중단이 없으면 막힘 풀림 (기다리는 시간은 세지 않음: 예전엔 훑기 대기
        # 4.5 초가 clear_time 3 초보다 길어 매번 풀려서, 훑기 횟수 / 실패 시간이 계속 처음부터였음).
        # 시간만 보면 제자리에 낀 채 중단이 조금 늦게 와도 풀림 (12-23 bag: 0.3 cm 움직이고 두 번 풀려
        # RPP 로 넘기는 게 약 57 초 늦음) -> 실제로 움직였는지도 봄
        resumed = max(self.last_abort, self.retry_at)
        if self.block_since is not None and t - resumed > self.clear_time \
                and self.moved_since_block():
            self.block_since, self.aborts, self.rescans = None, 0, 0
        if t < self.retry_at:
            return
        if t - self.last_send >= 1.0 / self.send_rate:
            self.send_goal()
        self.status('finishing' if st == 'FINISH' else 'running')

    def reset_lane(self):
        """격자 초기화 (lane_path_node 정지는 end 가 함). 서비스가 없으면 경고만."""
        if self.grid_reset.service_is_ready():
            self.grid_reset.call_async(Trigger.Request())
            self.get_logger().info('완주: 차선 격자 / 경로 초기화')
        else:
            self.get_logger().warn(f'완주했지만 {self.grid_reset.srv_name} 없음: 격자 초기화 못 함')

    # ---------------- 팬 / 팔 ----------------
    def tick_prepare(self, t):
        if self.step == 'activate':
            if self.lc.done():
                if not self.follow.server_is_ready():
                    self.end(f'failed: 없음: {self.action_name}', warn=True, stop_path=False)
                    return
                self.prepare_next('activate')
            elif t - self.step_t > self.lc_timeout:
                self.end(f'failed: 노드 활성화 안 됨 ({self.lc.describe()})', warn=True,
                         stop_path=False)
        elif self.step == 'arm':
            if self.step_fut.done():
                r = self.step_fut.result()
                if r is None or not r.success:
                    self.end(f'failed: 팔 포트 해제 실패 ({getattr(r, "message", "응답 없음")})',
                             warn=True, stop_path=False)
                    return
                self.arm_released = True
                self.prepare_next('arm')
            elif t - self.step_t > self.arm_timeout:
                self.end('failed: 팔 포트 해제 응답 없음', warn=True, stop_path=False)
        elif self.step == 'pan':
            if self.pan_proc.poll() is not None:
                self.pan_proc = None
                self.end('failed: pan_node 가 바로 꺼짐 (U2D2 를 다른 프로그램이 쓰는지 확인)',
                         warn=True, stop_path=False)
            elif self.pan_node_name in [n for n, _ in self.get_node_names_and_namespaces()]:
                self.prepare_next('pan')
            elif t - self.step_t > self.pan_start_timeout:
                self.end(f'failed: pan_node 가 {self.pan_start_timeout:.0f}초 안에 안 뜸',
                         warn=True, stop_path=False)
        elif self.step == 'grid':                   # 초기화 응답 -> 새 격자 기다림
            if self.step_fut.done():
                self.get_logger().info('출발: 차선 격자 초기화')
                self.set_step('grid_wait')
            elif t - self.step_t > self.grid_wait:
                self.get_logger().warn('격자 초기화 응답 없음: 그대로 출발')
                self.prepare_next('grid')
        elif self.step == 'grid_wait':
            if self.grid_t > self.step_t + 0.05:    # 초기화 뒤 처리된 프레임의 격자
                self.prepare_next('grid')
            elif t - self.step_t > self.grid_wait:
                self.get_logger().warn(f'초기화 뒤 {self.grid_wait:.0f}초 동안 새 격자가 없음 '
                                       '(카메라 확인): 그대로 출발')
                self.prepare_next('grid')

    def spawn_pan(self):
        self.get_logger().info('pan_node 실행: ' + ' '.join(self.pan_cmd))
        self.pan_proc = subprocess.Popen(self.pan_cmd, start_new_session=True)
        self.set_step('pan')

    def stop_pan(self, sig=signal.SIGINT):
        if self.pan_proc is not None and self.pan_proc.poll() is None:
            try:
                os.killpg(self.pan_proc.pid, sig)
            except ProcessLookupError:
                pass

    def tick_cleanup(self, t):
        if self.step == 'center':               # lane_path_node 가 멈추면 팬 목표 0 → 가운데로
            if t - self.step_t > self.pan_center_time:
                self.stop_pan()
                self.set_step('pan_exit')
        elif self.step == 'pan_exit':
            if self.pan_proc is not None and self.pan_proc.poll() is None:
                if t - self.step_t > 5.0:
                    self.stop_pan(signal.SIGKILL)
                return
            self.pan_proc = None
            if self.arm_released and self.arm_acquire is not None:
                self.set_step('arm', self.arm_acquire.call_async(Trigger.Request()))
            else:
                self.arm_released = False
                self.finish_cleanup()
        elif self.step == 'arm':
            ok = None
            if self.step_fut.done():
                r = self.step_fut.result()
                ok = r is not None and r.success
            elif t - self.step_t > self.arm_timeout:
                ok = False
            if ok is None:
                return
            self.arm_released = False
            if not ok:
                self.final = ('failed: 팔 포트 다시 잡기 실패 (팔 확인)', True)
            self.finish_cleanup()

    def finish_cleanup(self):
        text, warn = self.final or ('failed: 정리', True)
        self.final = None
        self.go_idle(text, warn)

    def publish_fixed_pan(self):
        """pan_node 가 없는 동안 camera_pan_joint = 0 (카메라 TF 가 끊기지 않게, LucoPanFixed 대신).

        다른 프로그램이 켠 pan_node (camera_calib_tf 의 보정 버튼 등) 가 떠 있어도 내지 않음 (1초마다 확인).
        """
        if self.pan_proc is not None:
            return
        t = self.now()
        if t - self.pan_seen_t > 1.0:
            self.pan_seen_t = t
            self.pan_other = self.pan_node_name in [
                n for n, _ in self.get_node_names_and_namespaces()]
        if self.pan_other:
            return
        m = JointState()
        m.header.stamp = self.get_clock().now().to_msg()
        m.name, m.position = [self.pan_joint], [0.0]
        self.js_pub.publish(m)

    # ---------------- 제어기 ----------------
    def send_goal(self):
        g = FollowPath.Goal()
        g.path = flip_path(self.path) if self.flip else self.path
        g.controller_id = self.controller_id
        g.goal_checker_id = self.goal_checker_id
        self.goal_seq += 1
        seq = self.goal_seq
        self.last_send = self.now()
        fut = self.follow.send_goal_async(g)
        fut.add_done_callback(lambda f: self.on_goal_response(f, seq))

    def on_goal_response(self, fut, seq):
        handle = fut.result()
        if seq <= self.cancel_seq:          # 수락되기 전에 취소함 → 수락됐으면 바로 취소
            if handle.accepted:
                handle.cancel_goal_async()
            return
        if seq != self.goal_seq:            # 그 사이 새 목표를 보냄 (제어기가 새 경로로 교체)
            return
        if not handle.accepted:
            self.on_abort('제어기가 목표를 거부')
            return
        self.goal = handle
        handle.get_result_async().add_done_callback(lambda f: self.on_result(f, seq))

    def on_result(self, fut, seq):
        if seq != self.goal_seq or seq <= self.cancel_seq or self.mode != RUNNING:
            return
        r = fut.result()
        self.goal = None
        if r.status == GoalStatus.STATUS_SUCCEEDED:
            self.aborts = 0                 # 경로 끝 도착: 새 경로가 오면 다시 보냄
        elif r.status == GoalStatus.STATUS_ABORTED:
            res = r.result
            code = getattr(res, 'error_code', None)
            msg = getattr(res, 'error_msg', '') or f'error_code {code if code is not None else "?"}'
            self.on_abort(f'제어기 중단: {msg}', code)

    def moved_since_block(self):
        """막힌 자리에서 clear_dist / clear_yaw 넘게 움직였는지. odom 이 없으면 True (시간만 봄)."""
        if self.odom_pose is None or self.block_pose is None:
            return True
        (x, y, a), (x0, y0, a0) = self.odom_pose, self.block_pose
        turned = abs(math.atan2(math.sin(a - a0), math.cos(a - a0)))
        return math.hypot(x - x0, y - y0) > self.clear_dist or turned > self.clear_yaw

    def on_abort(self, why, code=None):
        self.goal = None
        t = self.now()
        self.aborts += 1
        self.last_abort = t
        if self.block_since is None:
            self.block_since, self.block_pose = t, self.odom_pose
        blocked = t - self.block_since
        self.get_logger().warn(f'{why} ({self.aborts}번째, {blocked:.0f}초째 막힘)')
        stuck = code in self.rescan_codes
        limit = self.rescan_hold if stuck else self.hold_timeout
        if blocked >= self.assist_after and stuck and self.assist is None \
                and self.run_mode != 'rpp' and 'rpp' in self.ctrl and self.assists < self.assist_max:
            self.start_assist(t, why)
        elif blocked > limit:
            self.end(f'failed: {limit:.0f}초 넘게 막힘 ({why})', warn=True)
        elif stuck:
            what = []
            wait = self.retry_delay                 # 훑는 동안에도 제어기는 계속 시도
            if t >= self.scan_until and self.rescans < self.rescan_max:
                n = self.start_backup()             # 후진(기본 끔)은 바퀴를 직접 움직이므로 끝날 때까지 기다림
                if n:
                    what.append(f'중심선 따라 {n * 100:.0f} cm 후진')
                    wait = max(wait, self.backup_timeout)
                if self.path_scan.service_is_ready():
                    self.path_scan.call_async(Trigger.Request())
                    self.scan_until = t + self.rescan_wait
                    what.append('카메라로 다시 보기')
                if what:
                    self.rescans += 1
                    self.get_logger().info(f'끼임 복구 ({self.rescans}/{self.rescan_max}): '
                                           f'{", ".join(what)}, {wait:.1f}초 뒤 다시 시도')
            elif t < self.scan_until:
                what.append('카메라로 다시 보는 중')
            self.retry_at = t + wait
            self.status(f'stopped: {why} -> {" + ".join(what) or "다시 시도"}'[:120])
        else:
            self.retry_at = self.now() + self.retry_delay
            self.status(f'stopped: {why}'[:120])

    # ---------------- 끼임 복구: RPP 로 잠깐 ----------------
    def start_assist(self, t, why):
        """MPPI 가 오래 막힘: RPP 제어기도 켜고, 켜지면 rpp_assist_time 동안 RPP 로 경로를 따라감."""
        self.cancel_goal()
        self.assists += 1
        self.assist, self.assist_t = 'activating', t
        self.retry_at = t + 1e6             # 목표는 tick_assist 가 RPP 가 켜진 뒤에 보냄
        self.lc.set_target('active', only=self.common + [self.ctrl[self.run_mode][0],
                                                         self.ctrl['rpp'][0]])
        self.get_logger().warn(f'{t - self.block_since:.0f}초째 막힘 -> RPP 로 {self.assist_time:.1f}초 '
                               f'({self.assists}/{self.assist_max})')
        self.status(f'stopped: {why} -> RPP 로 잠깐 ({self.assists}/{self.assist_max})'[:120])

    def tick_assist(self, t):
        """RPP 켜기 기다림 (True = 이번 tick 은 여기서 끝) / RPP 시간이 끝나면 MPPI 로 돌아옴."""
        if self.assist == 'activating':
            if self.lc.done() and self.ctrl['rpp'][1].server_is_ready():
                self.assist, self.assist_t = 'driving', t
                self.retry_at, self.last_send = 0.0, -1e9     # 바로 RPP 로 목표
                self.get_logger().info('RPP 로 주행')
            elif t - self.assist_t > self.lc_timeout:
                self.end(f'failed: RPP 제어기 활성화 안 됨 ({self.lc.describe()})', warn=True)
            return True
        if self.assist == 'driving' and t - self.assist_t > self.assist_time:
            self.cancel_goal()
            self.assist = None
            self.block_since, self.aborts, self.rescans = None, 0, 0    # MPPI 로 막힘 시간 처음부터
            self.retry_at = t + 0.2
            self.lc.set_target('active', only=self.common + [self.ctrl[self.run_mode][0]])
            self.get_logger().info(f'RPP {self.assist_time:.1f}초 끝 -> {self.run_mode} 로 돌아옴')
        return False

    # ---------------- 끼임 복구: 지나온 중심선을 따라 후진 ----------------
    def add_crumb(self, msg):
        """경로에서 crumb_ahead 앞 점 (차로 가운데로 들어간 점) 을 모음. 자세 = base_footprint 방향."""
        if not msg.poses:
            return
        s, prev, pick = 0.0, msg.poses[0].pose.position, msg.poses[-1].pose
        for ps in msg.poses[1:]:
            q = ps.pose.position
            s += math.hypot(q.x - prev.x, q.y - prev.y)
            prev = q
            if s >= self.crumb_ahead:
                pick = ps.pose
                break
        if s < self.crumb_ahead:
            return                          # 경로가 짧음 (로봇 근처 점은 로봇 자리라 안 씀)
        o = pick.orientation
        yaw = math.atan2(2.0 * (o.w * o.z + o.x * o.y), 1.0 - 2.0 * (o.y * o.y + o.z * o.z))
        if self.flip:
            yaw += math.pi                  # 경로 자세 = 카메라 쪽 -> base_footprint 쪽
        x, y = pick.position.x, pick.position.y
        last = self.crumbs[-1] if self.crumbs else None
        if last and math.hypot(x - last[0], y - last[1]) < self.crumb_step:
            return
        self.crumbs.append((x, y, yaw))
        self.crumbs = self.crumbs[-int(self.crumb_keep / self.crumb_step):]

    def start_backup(self):
        """로봇 뒤쪽 중심선 점을 골라 후진 시작 (tick_backup 이 따라감). 따라갈 길이 (m), 못 하면 0."""
        if self.backup_dist <= 0.0 or self.odom_pose is None:
            return 0.0
        rx, ry, ryaw = self.odom_pose
        hx, hy = math.cos(ryaw), math.sin(ryaw)     # base_footprint +x = 진행 반대쪽 (뒤)
        pts = []
        for x, y, yaw in reversed(self.crumbs):     # 최근 점부터 = 로봇에서 가까운 뒤쪽부터
            if (x - rx) * hx + (y - ry) * hy <= -0.05:
                continue                            # 로봇 앞쪽 (진행 방향) 점
            pts.append((x, y, yaw))
            if math.hypot(x - rx, y - ry) >= self.backup_dist:
                break
        if not pts or math.hypot(pts[-1][0] - rx, pts[-1][1] - ry) < 0.5 * self.backup_dist:
            return 0.0
        self.backup = ((rx, ry), self.now(), pts)
        return min(self.backup_dist, math.hypot(pts[-1][0] - rx, pts[-1][1] - ry))

    def tick_backup(self, t):
        """후진 중: 뒤쪽 중심선을 따라 base_footprint +x 로, backup_dist 가면 멈춤.

        크게 돌지 않게 (직사각형 외형의 모서리가 선 쪽으로 쓸려 나감, 시뮬 2026-12-21: 0.6 rad/s 면 9 cm 넘어감):
        각속도 = 차로 방향과의 차이 x backup_k_yaw + 중심선까지 옆 거리 x backup_k_lat, ±backup_max_w 로 자름.
        """
        if self.backup is None or self.odom_pose is None:
            return
        (sx, sy), t0, pts = self.backup
        rx, ry, ryaw = self.odom_pose
        moved = math.hypot(rx - sx, ry - sy)
        if moved >= self.backup_dist or t - t0 > self.backup_timeout:
            self.get_logger().info(f'후진 끝: {moved * 100:.1f} cm ({t - t0:.1f}초)')
            self.stop_backup()
            return
        # 가장 가까운 중심선 점: 그 점의 차로 방향(yaw) 과 옆 거리
        x, y, yaw = min(pts, key=lambda p: math.hypot(p[0] - rx, p[1] - ry))
        c, s = math.cos(ryaw), math.sin(ryaw)
        lat = -(x - rx) * s + (y - ry) * c                 # 왼쪽 + (base_footprint)
        dyaw = math.atan2(math.sin(yaw - ryaw), math.cos(yaw - ryaw))
        w = self.backup_k_yaw * dyaw + self.backup_k_lat * lat
        w = max(-self.backup_max_w, min(self.backup_max_w, w))
        self.publish_backup(self.backup_speed, w)

    def stop_backup(self):
        if self.backup is not None:
            self.backup = None
            self.publish_backup(0.0, 0.0)
            self.block_pose = self.odom_pose    # 후진한 거리는 풀린 것으로 안 봄

    def publish_backup(self, vx, wz):
        m = TwistStamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = 'base_footprint'
        m.twist.linear.x, m.twist.angular.z = float(vx), float(wz)
        self.backup_pub.publish(m)

    def cancel_goal(self):
        self.cancel_seq = self.goal_seq     # 지금까지 보낸 목표는 모두 취소 대상
        self.last_send = -1e9               # 다시 달릴 때 바로 보냄
        if self.goal is not None:
            self.goal.cancel_goal_async()
            self.goal = None


def main():
    rclpy.init()
    node = LaneDrive()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.cancel_goal()
        if node.pan_proc is not None:          # 같이 끈다 (가운데 + 포트 닫음)
            node.stop_pan()
            try:
                node.pan_proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                node.stop_pan(signal.SIGKILL)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
