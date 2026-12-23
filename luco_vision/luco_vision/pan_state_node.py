"""
카메라 팬(요) 모터 위치를 읽어 /joint_states 로 발행.

robot_state_publisher 가 이 값으로 camera_pan_joint 의 TF 를 갱신하므로, 카메라를 돌려도
헤드 카메라 좌표를 base_link 로 변환할 수 있다. 읽기만 하고 모터에는 아무것도 쓰지 않는다.
U2D2 포트는 한 프로그램만 써야 하므로 dxl_tilt.py 등과 동시에 실행하지 말 것.

사용 예:
    ros2 run luco_vision pan_state_node
    ros2 run luco_vision pan_state_node --ros-args -p zero_tick:=2048 -p direction:=1
"""
import math

from dynamixel_sdk import COMM_SUCCESS, PacketHandler, PortHandler
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import JointState

U2D2 = '/dev/mani_luco'  # udev 링크 (99-usb-mani-luco.rules). U2D2 를 교체하면 규칙의 시리얼만 바꿈
ADDR_PRESENT_POSITION = 132  # MX(2.0), 4 byte


def tick_to_rad(tick, zero_tick, direction):
    """모터 위치(4096 tick/회전)를 URDF 관절 각도(rad)로 변환."""
    return direction * (tick - zero_tick) * 2.0 * math.pi / 4096


class PanStateNode(Node):
    """팬 모터 각도를 주기적으로 발행하는 노드."""

    def __init__(self):
        super().__init__('pan_state_node')
        port_name = self.declare_parameter('port', U2D2).value
        baud = self.declare_parameter('baud', 1000000).value
        self.id = self.declare_parameter('id', 0).value
        # zero_tick: 관절 0도(카메라가 로봇 뒤쪽 정면)일 때의 모터 값
        self.zero_tick = self.declare_parameter('zero_tick', 2048).value
        # direction: URDF 와 모터 모두 위에서 볼 때 반시계가 + 라서 1
        # (2026-12-18 팔 담당이 URDF 축을 0 0 -1 → 0 0 1 로 바꿈. 예전 URDF 는 -1)
        self.direction = self.declare_parameter('direction', 1).value
        self.joint = self.declare_parameter('joint_name', 'camera_pan_joint').value
        rate = self.declare_parameter('rate', 30.0).value

        self.port = PortHandler(port_name)
        if not (self.port.openPort() and self.port.setBaudRate(baud)):
            raise SystemExit(f'포트 열기 실패: {port_name}')
        self.packet = PacketHandler(2.0)
        _, result, _ = self.packet.ping(self.port, self.id)
        if result != COMM_SUCCESS:
            raise SystemExit(f'모터 응답 없음: id={self.id} baud={baud} (전원·ID 확인)')

        self.pub = self.create_publisher(JointState, 'joint_states', 10)
        self.timer = self.create_timer(1.0 / rate, self.publish_state)
        self.get_logger().info(f'id={self.id} → {self.joint} (zero_tick={self.zero_tick})')

    def publish_state(self):
        """현재 위치를 읽어 발행. 읽기에 실패하면 이번 주기는 건너뜀."""
        stamp = self.get_clock().now().to_msg()
        tick, result, _ = self.packet.read4ByteTxRx(self.port, self.id, ADDR_PRESENT_POSITION)
        if result != COMM_SUCCESS:
            self.get_logger().warning(
                self.packet.getTxRxResult(result), throttle_duration_sec=2.0)
            return
        if tick >= 1 << 31:  # 음수 위치
            tick -= 1 << 32
        msg = JointState()
        msg.header.stamp = stamp
        msg.name = [self.joint]
        msg.position = [tick_to_rad(tick, self.zero_tick, self.direction)]
        self.pub.publish(msg)


def main(args=None):
    """노드 실행."""
    rclpy.init(args=args)
    node = None
    try:
        node = PanStateNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.port.closePort()
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
