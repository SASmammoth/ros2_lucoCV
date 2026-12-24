"""
카메라 팬(요) 모터 제어 + 각도 발행 (pan_state_node 의 읽기 + 목표 각도 쓰기).

- 목표: target_topic (std_msgs/Float64, rad, URDF camera_pan_joint 기준: 위에서 볼 때 반시계 방향 +)
  (2026-12-18 팔 담당이 URDF 축을 0 0 -1 → 0 0 1 로 바꿈: 모터와 같은 부호. 그래서 direction 기본 +1)
- 기계 제한 ±55° (가운데 기준, 2026-12-23 ±45 -> ±55 -> ±70, 12-24 다시 ±55). limit_deg − margin_deg 안으로 자름.
- 목표가 target_timeout 초 동안 안 오면 가운데(0)로 돌아감 (조이스틱으로 돌려 둔 각도가 있으면 그 각도 유지).

조이스틱 (joy_topic, luco_joy 의 joy_node 원시 번호, DualSense). 주행 모드(/teleop_mode 가 arm 이 아님)에서만
  십자키 좌/우 : 누르는 동안 그쪽으로 회전 (joy_speed_deg). 놓으면 그 각도 유지
  △           : 가운데(0)로
  (십자키는 주행에 안 쓰여서 판을 돌려도 로봇이 안 움직임. 축은 joy_axis 로 바꿀 수 있음)
  차선 주행 중(/lane/state 가 RUN / FINISH / STOP 이고 목표가 오는 중)에는 무시.
  자동 목표가 끊겼다가 새로 오기 시작하면(차선 주행, 카메라 보정) 조이스틱 각도를 버리고 자동 목표를 따름.
  joy_topic 을 '' 로 두면 끔.

backend (모터를 어떻게 움직이나)
  dxl        : U2D2 를 직접 열어 모터(ID 0)를 돌리고, 실제 각도를 joint_states 로 발행
               → robot_state_publisher 가 카메라 TF 갱신. 모터에 저장된 위치 한계로도 자름.
               모터가 위치 제어 모드(3)가 아니면 바꾸지 않고 멈춤 (카메라를 받친 뒤 dxl_tilt.py 등으로 바꿀 것).
               U2D2 포트는 한 프로그램만 쓸 수 있음: 팔 드라이버(bringup), pan_state_node, dxl_tilt.py 와
               동시에 실행하지 말 것.
  controller : 팬이 팔 ros2_control(LucoArmSystem)에 들어가 있을 때 (bringup pan_dxl:=true).
               포트를 열지 않고 목표를 command_topic(pan_controller, Float64MultiArray)으로 보냄.
               joint_states 는 joint_state_broadcaster 가 내므로 여기서는 내지 않음.
               속도는 모터 Profile Velocity(xacro)가 정함 (max_speed_deg 는 안 씀).
               와치독: /joint_states 에 camera_pan_joint 가 fallback_timeout 초 넘게 안 오면
               (팔 하드웨어가 꺼지거나 ERROR 가 나서 joint_state_broadcaster 가 팬을 못 낼 때)
               마지막으로 받은 팬 각도를 대신 발행해 카메라 TF 가 끊기지 않게 함.
               broadcaster 가 다시 내기 시작하면 바로 멈춤. 대신 낸 메시지는 frame_id 로 구분.
  mock       : 모터 없이 흉내 (노트북 시험). mock:=true 도 같음.

사용 예:
    ros2 run luco_vision pan_node
    ros2 run luco_vision pan_node --ros-args -p target_topic:=/lane/pan_target
    ros2 run luco_vision pan_node --ros-args -p backend:=controller \
        -p target_topic:=/lane/pan_target
    ros2 run luco_vision pan_node --ros-args -p mock:=true      # 모터 없이 시험 (노트북)
"""
import math
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.signals import SignalHandlerOptions
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState, Joy
from std_msgs.msg import Float64, Float64MultiArray, String


# pan_state_node 와 같은 값 (그 모듈은 dynamixel_sdk 를 바로 import 해서 mock 시험이 안 되므로 따로 둠)
U2D2 = '/dev/mani_luco'  # udev 링크 (99-usb-mani-luco.rules). U2D2 를 교체하면 규칙의 시리얼만 바꿈
ADDR_OPERATING_MODE = 11
ADDR_MAX_POSITION = 48
ADDR_MIN_POSITION = 52
ADDR_TORQUE_ENABLE = 64
ADDR_PROFILE_ACCEL = 108
ADDR_PROFILE_VELOCITY = 112
ADDR_GOAL_POSITION = 116
ADDR_PRESENT_POSITION = 132
RPM_PER_UNIT = 0.229                    # 프로파일 속도 단위
FALLBACK_FRAME_ID = 'pan_node_fallback'  # controller 와치독이 대신 낸 joint_states 표시
TICKS = 4096
LANE_BUSY = ('RUN', 'FINISH', 'STOP')   # lane_path_node 가 팬을 쓰는 상태 (/lane/state 첫 단어)


def tick_to_rad(tick, zero_tick, direction):
    """모터 위치(4096 tick/회전)를 URDF 관절 각도(rad)로 변환 (pan_state_node 와 같음)."""
    return direction * (tick - zero_tick) * 2.0 * math.pi / TICKS


def rad_to_tick(rad, zero_tick, direction):
    """URDF 관절 각도(rad) → 모터 위치(tick). tick_to_rad 의 반대."""
    return int(round(zero_tick + rad * TICKS / (2.0 * math.pi) / direction))


class MockMotor:
    """모터 없이 시험: 목표로 max_speed 로 움직이는 흉내."""

    def __init__(self, zero_tick, speed_tick_s):
        self.pos = float(zero_tick)
        self.goal = float(zero_tick)
        self.speed = speed_tick_s
        self.t = time.monotonic()

    def read(self):
        now = time.monotonic()
        step = self.speed * (now - self.t)
        self.t = now
        d = self.goal - self.pos
        self.pos = self.goal if abs(d) <= step else self.pos + math.copysign(step, d)
        return int(round(self.pos))

    def write(self, tick):
        self.goal = float(tick)


class DxlMotor:
    """Dynamixel Protocol 2.0 위치 제어."""

    def __init__(self, node, port_name, baud, dxl_id):
        from dynamixel_sdk import COMM_SUCCESS, PacketHandler, PortHandler
        self.ok_code = COMM_SUCCESS
        self.node = node
        self.id = dxl_id
        self.port = PortHandler(port_name)
        if not (self.port.openPort() and self.port.setBaudRate(baud)):
            raise SystemExit(f'포트 열기 실패: {port_name}')
        self.packet = PacketHandler(2.0)
        _, result, _ = self.packet.ping(self.port, dxl_id)
        if result != COMM_SUCCESS:
            raise SystemExit(f'모터 응답 없음: id={dxl_id} baud={baud} (전원·ID 확인)')

    def io(self, fn, *args, retries=3):
        """패킷이 가끔 깨질 수 있어 재시도. 실패하면 None."""
        for _ in range(retries):
            out = fn(self.port, self.id, *args)
            if out[-2] == self.ok_code:
                return out[0] if len(out) > 2 else True
            time.sleep(0.005)
        self.node.get_logger().warning(self.packet.getTxRxResult(out[-2]),
                                       throttle_duration_sec=2.0)
        return None

    def read(self):
        tick = self.io(self.packet.read4ByteTxRx, ADDR_PRESENT_POSITION)
        if tick is not None and tick >= 1 << 31:
            tick -= 1 << 32
        return tick

    def write(self, tick):
        self.io(self.packet.write4ByteTxRx, ADDR_GOAL_POSITION, int(tick))

    def close(self):
        self.port.closePort()


class PanNode(Node):
    """팬 모터를 목표 각도로 돌리고, 실제 각도를 joint_states 로 발행."""

    def __init__(self):
        super().__init__('pan_node')
        p = self.declare_parameter
        port_name = p('port', U2D2).value
        baud = p('baud', 1000000).value
        dxl_id = p('id', 0).value
        self.zero_tick = p('zero_tick', 2048).value      # 관절 0도(가운데)일 때 모터 값
        self.direction = p('direction', 1).value          # URDF 와 모터 모두 반시계 + (예전 URDF 는 -1)
        self.joint = p('joint_name', 'camera_pan_joint').value
        rate = p('rate', 30.0).value
        limit = math.radians(p('limit_deg', 55.0).value)   # 기계 제한 (가운데 기준 ±)
        margin = math.radians(p('margin_deg', 0.0).value)   # 한계 안쪽 여유 (예전 2, 12-23 0 으로)
        self.max_speed = p('max_speed_deg', 60.0).value    # deg/s
        self.target_timeout = p('target_timeout', 1.0).value
        self.deadband = math.radians(p('deadband_deg', 0.3).value)   # 이보다 작게 바뀌면 안 씀
        self.backend = p('backend', 'dxl').value       # dxl / controller / mock (위 설명)
        if p('mock', False).value:
            self.backend = 'mock'
        command_topic = p('command_topic', '/pan_controller/commands').value
        self.resend = p('resend_period', 1.0).value      # controller: 같은 목표도 이 주기(초)로 다시 보냄
        target_topic = p('target_topic', '/pan/target').value
        # controller 와치독 (위 설명). 0 이하면 끔
        self.fallback_timeout = p('fallback_timeout', 0.5).value

        self.lo, self.hi = -(limit - margin), limit - margin
        speed_tick_s = self.max_speed / 360.0 * TICKS
        self.motor = None
        self.cmd_pub = None
        if self.backend == 'controller':
            # 컨트롤러가 아직 안 켜졌거나 다시 켜지면 첫 명령을 놓치므로 resend_period 마다 다시 보냄
            self.cmd_pub = self.create_publisher(Float64MultiArray, command_topic, 10)
        elif self.backend == 'mock':
            self.motor = MockMotor(self.zero_tick, speed_tick_s)
            self.get_logger().warn('mock 모드: 모터 없이 흉내만 냄')
        elif self.backend == 'dxl':
            self.motor = DxlMotor(self, port_name, baud, dxl_id)
            self.setup_motor()
        else:
            raise SystemExit(f'backend 는 dxl / controller / mock 중 하나 (지금 {self.backend})')

        self.target = 0.0
        self.target_t = 0.0
        self.sent = None
        self.sent_t = 0.0
        self.pub = None
        if self.motor is not None or self.fallback_timeout > 0:
            self.pub = self.create_publisher(JointState, 'joint_states', 10)
        # controller 와치독 상태
        self.start_t = time.monotonic()
        self.js_t = None                # 마지막으로 broadcaster 의 camera_pan_joint 를 받은 시각
        self.js_angle = 0.0             # 그때 각도 (처음 받기 전에는 0 = 시작할 때 보내는 목표)
        self.fallback_on = False
        if self.cmd_pub is not None and self.fallback_timeout > 0:
            self.create_subscription(JointState, 'joint_states', self.on_joint_states, 10)
        self.create_subscription(Float64, target_topic, self.on_target, 10)
        self.setup_joy()
        self.create_timer(1.0 / rate, self.tick)
        out = command_topic if self.cmd_pub else f'모터 ({self.backend}), 최대 {self.max_speed:.0f}°/s'
        self.get_logger().info(
            f'{self.joint}: 목표 {target_topic} → {out}, 범위 ±{math.degrees(self.hi):.0f}°, '
            f'zero_tick={self.zero_tick}')

    def setup_joy(self):
        """조이스틱 수동 팬 (위 설명)."""
        p = self.declare_parameter
        joy_topic = p('joy_topic', '/joy_orig').value
        self.joy_enable_button = p('joy_enable_button', -1).value   # 같이 눌러야 하는 버튼 (4 = L1), -1 = 없음
        self.joy_center_button = p('joy_center_button', 2).value    # △
        self.joy_axis = p('joy_axis', 6).value                      # 십자키 좌우 (왼쪽 +1 = 반시계 +)
        self.joy_sign = p('joy_sign', 1.0).value                    # 반대로 돌면 -1.0
        self.joy_speed = math.radians(p('joy_speed_deg', 40.0).value)   # 누르는 동안 (deg/s)
        self.joy_deadzone = p('joy_deadzone', 0.15).value
        self.joy_timeout = p('joy_timeout', 0.3).value              # 입력이 이만큼 끊기면 회전 멈춤
        self.manual = None              # 조이스틱으로 정한 각도 (None = 자동 목표를 따름)
        self.joy_rate = 0.0             # 지금 돌리는 속도 (rad/s)
        self.joy_t = 0.0
        self.center_prev = True         # 처음부터 눌려 있던 것은 누른 것으로 안 봄
        self.teleop_mode = 'drive'
        self.lane_state = ''
        self.tick_t = time.monotonic()
        if not joy_topic:
            return
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(
            Joy, joy_topic, self.on_joy,
            QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.create_subscription(
            String, p('mode_topic', '/teleop_mode').value, self.on_mode, latched)
        self.create_subscription(
            String, p('lane_state_topic', '/lane/state').value, self.on_lane_state, latched)

    def auto_fresh(self, now):
        return now - self.target_t < self.target_timeout

    def lane_busy(self, now):
        """차선 주행이 팬을 쓰는 중 (목표도 오고 있을 때만: 노드가 죽어 남은 상태에 막히지 않게)."""
        return self.lane_state in LANE_BUSY and self.auto_fresh(now)

    def on_mode(self, msg):
        self.teleop_mode = msg.data
        self.joy_rate = 0.0

    def on_lane_state(self, msg):
        self.lane_state = msg.data.split(' ', 1)[0]

    def on_joy(self, msg):
        def button(i):
            return 0 <= i < len(msg.buttons) and msg.buttons[i] == 1
        now = time.monotonic()
        center = button(self.joy_center_button)
        pressed, self.center_prev = center and not self.center_prev, center
        self.joy_t, self.joy_rate = now, 0.0
        if self.teleop_mode == 'arm' or self.lane_busy(now):
            return                      # 팔 모드의 △ / 십자키는 팔 텔레옵 것
        if pressed:
            self.manual = 0.0
        enabled = self.joy_enable_button < 0 or button(self.joy_enable_button)
        if enabled and 0 <= self.joy_axis < len(msg.axes):
            a = msg.axes[self.joy_axis]
            if math.isfinite(a) and abs(a) > self.joy_deadzone:
                # 데드존 바로 밖에서 0 부터 시작
                a = math.copysign((abs(a) - self.joy_deadzone) / (1.0 - self.joy_deadzone), a)
                self.joy_rate = self.joy_sign * a * self.joy_speed

    def goal(self, now):
        """이번 주기에 보낼 각도: 차선 주행 > 조이스틱 > 자동 목표 > 가운데."""
        dt = min(now - self.tick_t, 0.1)
        self.tick_t = now
        if self.lane_busy(now):
            self.manual = None
        elif self.joy_rate and now - self.joy_t < self.joy_timeout:
            if self.manual is None:     # 지금 각도에서 시작 (튀지 않게)
                self.manual = self.sent if self.sent is not None else 0.0
            self.manual = min(max(self.manual + self.joy_rate * dt, self.lo), self.hi)
        if self.manual is not None:
            return self.manual
        return self.target if self.auto_fresh(now) else 0.0

    def setup_motor(self):
        m = self.motor
        mode = m.io(m.packet.read1ByteTxRx, ADDR_OPERATING_MODE)
        if mode != 3:
            raise SystemExit(f'위치 제어 모드(3)가 아님 (지금 {mode}). 카메라를 받치고 모드를 바꾼 뒤 실행')
        # 모터에 저장된 위치 한계로도 자름
        t_max = m.io(m.packet.read4ByteTxRx, ADDR_MAX_POSITION)
        t_min = m.io(m.packet.read4ByteTxRx, ADDR_MIN_POSITION)
        if t_max is not None and t_min is not None and t_max > t_min:
            a = tick_to_rad(t_min, self.zero_tick, self.direction)
            b = tick_to_rad(t_max, self.zero_tick, self.direction)
            self.lo, self.hi = max(self.lo, min(a, b)), min(self.hi, max(a, b))
        rpm = self.max_speed / 6.0
        vel = max(1, int(round(rpm / RPM_PER_UNIT)))
        m.io(m.packet.write4ByteTxRx, ADDR_PROFILE_VELOCITY, vel)
        m.io(m.packet.write4ByteTxRx, ADDR_PROFILE_ACCEL, 20)
        home = m.read()
        if home is not None:
            m.write(home)                       # 토크를 켤 때 튀지 않게 목표 = 현재
        m.io(m.packet.write1ByteTxRx, ADDR_TORQUE_ENABLE, 1)

    def on_target(self, msg):
        if math.isfinite(msg.data):
            now = time.monotonic()
            if not self.auto_fresh(now):
                self.manual = None      # 자동 목표가 새로 시작됨 (차선 주행, 카메라 보정)
            self.target = min(max(msg.data, self.lo), self.hi)
            self.target_t = now

    def on_joint_states(self, msg):
        """controller 와치독: broadcaster 가 낸 camera_pan_joint 각도와 시각을 기억 (자기가 낸 것은 무시)."""
        if msg.header.frame_id == FALLBACK_FRAME_ID or self.joint not in msg.name:
            return
        i = msg.name.index(self.joint)
        if i < len(msg.position) and math.isfinite(msg.position[i]):
            self.js_angle = msg.position[i]
            self.js_t = time.monotonic()
            if self.fallback_on:
                self.fallback_on = False
                self.get_logger().info(f'{self.joint}: joint_state_broadcaster 가 다시 냄 → 대신 발행 멈춤')

    def watchdog(self, now):
        """controller 와치독: camera_pan_joint 가 끊겼으면 마지막 각도를 대신 발행."""
        if self.fallback_timeout <= 0:
            return
        last = self.js_t if self.js_t is not None else self.start_t
        if now - last <= self.fallback_timeout:
            return
        if not self.fallback_on:
            self.fallback_on = True
            self.get_logger().warn(
                f'{self.joint}: /joint_states 에 {now - last:.1f}s 동안 없음 (팔 하드웨어 꺼짐 / ERROR?) '
                f'→ 마지막 각도 {math.degrees(self.js_angle):.1f}° 를 대신 발행 (팬 명령은 안 먹을 수 있음)')
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = FALLBACK_FRAME_ID
        msg.name = [self.joint]
        msg.position = [self.js_angle]
        self.pub.publish(msg)

    def tick(self):
        now = time.monotonic()
        goal = self.goal(now)
        if self.cmd_pub is not None:
            # controller: 명령만 보냄. 실제 각도(joint_states)는 joint_state_broadcaster 가 냄
            if (self.sent is None or abs(goal - self.sent) > self.deadband
                    or now - self.sent_t >= self.resend):
                self.cmd_pub.publish(Float64MultiArray(data=[goal]))
                self.sent, self.sent_t = goal, now
            self.watchdog(now)
            return
        if self.sent is None or abs(goal - self.sent) > self.deadband:
            self.motor.write(rad_to_tick(goal, self.zero_tick, self.direction))
            self.sent = goal
        tick = self.motor.read()
        if tick is None:
            return
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = [self.joint]
        msg.position = [tick_to_rad(tick, self.zero_tick, self.direction)]
        self.pub.publish(msg)

    def shutdown(self):
        """끝날 때 가운데로 (토크는 유지: 카메라가 처지지 않게)."""
        if self.cmd_pub is not None:
            # controller: 컨트롤러는 마지막 명령을 계속 유지하므로 가운데(0)를 보내고 끝냄.
            # main 이 rclpy 의 SIGINT 처리를 끄므로 Ctrl-C 뒤에도 ROS 가 살아 있어 보낼 수 있음.
            # SIGKILL 등으로 죽으면 못 보냄 (그때는 마지막 각도에 멈춰 있음)
            try:
                for _ in range(3):
                    self.cmd_pub.publish(Float64MultiArray(data=[0.0]))
                    time.sleep(0.05)
            except Exception:  # noqa: BLE001 (ROS 가 이미 내려갔으면 무시)
                pass
            return
        self.motor.write(rad_to_tick(0.0, self.zero_tick, self.direction))
        if isinstance(self.motor, DxlMotor):
            time.sleep(0.5)
            self.motor.close()


def main(args=None):
    """노드 실행."""
    # rclpy 의 SIGINT 처리를 끔: Ctrl-C 가 KeyboardInterrupt 로 오고 ROS 는 살아 있어서
    # shutdown() 에서 가운데(0) 명령을 보낼 수 있음 (controller backend)
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = None
    try:
        node = PanNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.shutdown()
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
