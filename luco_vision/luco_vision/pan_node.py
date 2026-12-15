"""
카메라 팬(요) 모터 제어 + 각도 발행 (pan_state_node 의 읽기 + 목표 각도 쓰기).

- 목표: target_topic (std_msgs/Float64, rad, URDF camera_pan_joint 기준: 위에서 볼 때 시계 방향 +)
- 발행: joint_states (camera_pan_joint 실제 각도) → robot_state_publisher 가 카메라 TF 갱신
- 기계 제한 ±45° (가운데 기준). limit_deg − margin_deg 안으로 자르고, 모터에 저장된 위치 한계로도 자름.
- 목표가 target_timeout 초 동안 안 오면 가운데(0)로 돌아감.
- 모터가 위치 제어 모드(3)가 아니면 바꾸지 않고 멈춤 (카메라를 받친 뒤 dxl_tilt.py 등으로 바꿀 것).
- U2D2 포트는 한 프로그램만 쓸 수 있음: pan_state_node, dxl_tilt.py 와 동시에 실행하지 말 것.

사용 예:
    ros2 run luco_vision pan_node
    ros2 run luco_vision pan_node --ros-args -p target_topic:=/lane/pan_target
    ros2 run luco_vision pan_node --ros-args -p mock:=true      # 모터 없이 시험 (노트북)
"""
import math
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64


# pan_state_node 와 같은 값 (그 모듈은 dynamixel_sdk 를 바로 import 해서 mock 시험이 안 되므로 따로 둠)
U2D2 = '/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FT2N06S5-if00-port0'
ADDR_OPERATING_MODE = 11
ADDR_MAX_POSITION = 48
ADDR_MIN_POSITION = 52
ADDR_TORQUE_ENABLE = 64
ADDR_PROFILE_ACCEL = 108
ADDR_PROFILE_VELOCITY = 112
ADDR_GOAL_POSITION = 116
ADDR_PRESENT_POSITION = 132
RPM_PER_UNIT = 0.229                    # 프로파일 속도 단위
TICKS = 4096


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
        self.direction = p('direction', -1).value         # URDF 시계 방향 + / 모터 반시계 +
        self.joint = p('joint_name', 'camera_pan_joint').value
        rate = p('rate', 30.0).value
        limit = math.radians(p('limit_deg', 45.0).value)   # 기계 제한 (가운데 기준 ±)
        margin = math.radians(p('margin_deg', 2.0).value)
        self.max_speed = p('max_speed_deg', 60.0).value    # deg/s
        self.target_timeout = p('target_timeout', 1.0).value
        self.deadband = math.radians(p('deadband_deg', 0.3).value)   # 이보다 작게 바뀌면 안 씀
        mock = p('mock', False).value
        target_topic = p('target_topic', '/pan/target').value

        self.lo, self.hi = -(limit - margin), limit - margin
        speed_tick_s = self.max_speed / 360.0 * TICKS
        if mock:
            self.motor = MockMotor(self.zero_tick, speed_tick_s)
            self.get_logger().warn('mock 모드: 모터 없이 흉내만 냄')
        else:
            self.motor = DxlMotor(self, port_name, baud, dxl_id)
            self.setup_motor()

        self.target = 0.0
        self.target_t = 0.0
        self.sent = None
        self.pub = self.create_publisher(JointState, 'joint_states', 10)
        self.create_subscription(Float64, target_topic, self.on_target, 10)
        self.create_timer(1.0 / rate, self.tick)
        self.get_logger().info(
            f'{self.joint}: 목표 {target_topic}, 범위 ±{math.degrees(self.hi):.0f}°, '
            f'최대 {self.max_speed:.0f}°/s, zero_tick={self.zero_tick}')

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
            self.target = min(max(msg.data, self.lo), self.hi)
            self.target_t = time.monotonic()

    def tick(self):
        goal = self.target if time.monotonic() - self.target_t < self.target_timeout else 0.0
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
        self.motor.write(rad_to_tick(0.0, self.zero_tick, self.direction))
        if isinstance(self.motor, DxlMotor):
            time.sleep(0.5)
            self.motor.close()


def main(args=None):
    """노드 실행."""
    rclpy.init(args=args)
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
