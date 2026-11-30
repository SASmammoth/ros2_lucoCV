"""
테스트용 카메라 노드: OpenCV로 영상을 읽어 sensor_msgs/Image로 발행.

realsense-ros 없이 웹캠·동영상 파일로 구독 쪽을 시험할 때 사용.
기본 토픽 이름은 realsense-ros 컬러 토픽과 같음.

사용 예:
    ros2 run luco_vision camera_node                              # /dev/video0
    ros2 run luco_vision camera_node --ros-args -p source:=4 -p width:=1280 -p height:=720
    ros2 run luco_vision camera_node --ros-args -p source:=/경로/영상.mp4
"""
import cv2
from cv_bridge import CvBridge
from rcl_interfaces.msg import ParameterDescriptor
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Image


class CameraNode(Node):
    """카메라(또는 동영상 파일) 프레임을 주기적으로 발행하는 노드."""

    def __init__(self):
        super().__init__('camera_node')
        # source는 장치 번호(0)와 파일 경로를 모두 받으므로 타입을 고정하지 않음
        source = str(self.declare_parameter(
            'source', 0, ParameterDescriptor(dynamic_typing=True)).value)
        width = self.declare_parameter('width', 640).value
        height = self.declare_parameter('height', 480).value
        fps = self.declare_parameter('fps', 30).value
        topic = self.declare_parameter('topic', '/camera/camera/color/image_raw').value
        self.frame_id = self.declare_parameter('frame_id', 'camera_color_optical_frame').value

        self.is_device = source.isdigit()
        if self.is_device:
            self.cap = cv2.VideoCapture(int(source), cv2.CAP_V4L2)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_FPS, fps)
        else:
            self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise SystemExit(f'영상을 열 수 없음: source={source}')

        self.bridge = CvBridge()
        self.pub = self.create_publisher(Image, topic, 5)
        self.timer = self.create_timer(1.0 / fps, self.publish_frame)
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.get_logger().info(f'source={source} {w}x{h} → {topic}')

    def publish_frame(self):
        """프레임 한 장을 읽어 발행. 동영상 파일은 끝나면 처음부터 반복."""
        ok, frame = self.cap.read()
        if not ok and not self.is_device:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
        if not ok:
            self.get_logger().warning('프레임을 읽지 못함', throttle_duration_sec=2.0)
            return
        msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.frame_id
        self.pub.publish(msg)


def main(args=None):
    """노드 실행."""
    rclpy.init(args=args)
    node = None
    try:
        node = CameraNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.cap.release()
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
