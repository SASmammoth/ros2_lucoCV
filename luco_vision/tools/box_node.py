"""
헤드 카메라로 상자를 찾아 base_link 기준 위치를 발행하는 ROS 2 노드.

tools/ 안에서 바로 실행 (빌드 불필요). 먼저 켜 둘 것:
    1. realsense2_camera (align_depth.enable:=true)
    2. robot_state_publisher (luco URDF)
    3. pan_state_node (camera_pan_joint)

사용 예:
    python3 box_node.py
    python3 box_node.py --ros-args -p target:=victim_box

발행:
    /box/<target>/position   geometry_msgs/PointStamped  (base_link, m)
    /box/<target>/marker     visualization_msgs/Marker   (RViz 용 정육면체)
    /box/debug/compressed    sensor_msgs/CompressedImage (검출 표시 영상)

주의: realsense-ros 의 frame_id 는 URDF 와 이어져 있지 않아 쓰지 않고,
영상 좌표를 URDF 의 optical_frame 좌표로 간주함.
"""
from box_lib import BoxParams, BoxTracker, draw_det, find_box
import cv2
from geometry_msgs.msg import PointStamped
import message_filters
import numpy as np
from paths import BOX_WEIGHTS, check_model
import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from tf2_geometry_msgs import do_transform_point
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker


def color_to_bgr(msg):
    """rgb8/bgr8 Image → BGR 배열."""
    img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
    img = img[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
    return img[:, :, ::-1].copy() if msg.encoding == 'rgb8' else img.copy()


def depth_to_m(msg):
    """16UC1(mm) / 32FC1(m) Image → m 단위 배열."""
    dtype, scale = (np.float32, 1.0) if msg.encoding == '32FC1' else (np.uint16, 0.001)
    depth = np.frombuffer(msg.data, dtype).reshape(msg.height, msg.step // dtype(0).itemsize)
    return depth[:, :msg.width].astype(np.float32) * scale


class BoxNode(Node):
    """컬러+정렬 depth 를 받아 상자 위치를 발행."""

    def __init__(self):
        super().__init__('box_node')
        param = self.declare_parameter
        self.target = param('target', 'supply_box').value
        self.base_frame = param('base_frame', 'base_link').value
        self.optical_frame = param('optical_frame', 'head_camera_optical_frame').value
        color = param('color_topic', '/camera/camera/color/image_raw').value
        depth = param('depth_topic', '/camera/camera/aligned_depth_to_color/image_raw').value
        info = param('info_topic', '/camera/camera/color/camera_info').value
        weights = param('weights', str(BOX_WEIGHTS)).value
        self.params = BoxParams(conf=param('conf', 0.5).value)
        # 표시용 정육면체 한 변 (m). 위치 계산에는 쓰지 않음
        self.box_size = param('box_size', 0.10).value

        from ultralytics import YOLO  # 무거워서 여기서 import
        self.model = YOLO(check_model(weights), task='segment')
        self.tracker = BoxTracker()
        self.k = None

        self.tf_buffer = Buffer()
        # TF 는 전용 노드+스레드로 받음. self 를 넘기면 rclpy.spin(self) 가 노드를 가져가서
        # lookup_transform 이 기다리는 동안 TF 가 갱신되지 않음
        self.tf_node = rclpy.create_node(f'{self.get_name()}_tf', use_global_arguments=False)
        self.tf_listener = TransformListener(self.tf_buffer, self.tf_node, spin_thread=True)
        self.pos_pub = self.create_publisher(PointStamped, f'box/{self.target}/position', 10)
        self.marker_pub = self.create_publisher(Marker, f'box/{self.target}/marker', 10)
        self.debug_pub = self.create_publisher(CompressedImage, 'box/debug/compressed', 2)

        qos = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(CameraInfo, info, self.on_info, qos)
        subs = [message_filters.Subscriber(self, Image, t, qos_profile=qos)
                for t in (color, depth)]
        self.sync = message_filters.ApproximateTimeSynchronizer(subs, queue_size=5, slop=0.05)
        self.sync.registerCallback(self.on_images)
        self.get_logger().info(f'{self.target} 찾는 중: {color} → {self.base_frame}')

    def on_info(self, msg):
        """컬러 카메라 내부 파라미터 저장."""
        self.k = (msg.k[0], msg.k[4], msg.k[2], msg.k[5])

    def on_images(self, color_msg, depth_msg):
        """한 프레임 처리."""
        if self.k is None:
            self.get_logger().warning('camera_info 대기 중', throttle_duration_sec=2.0)
            return
        img = color_to_bgr(color_msg)
        depth = depth_to_m(depth_msg)
        if depth.shape != img.shape[:2]:
            self.get_logger().error('depth 크기가 컬러와 다름: align_depth 확인',
                                    throttle_duration_sec=2.0)
            return
        det = find_box(self.model, img, depth, self.k, self.target, self.params)
        stamp = color_msg.header.stamp
        lines = [f'no {self.target}']
        if det is not None and det.xyz is None:
            lines = ['no depth (too close/far?)']
        elif det is not None:
            lines = ['camera  x {:+.3f} y {:+.3f} z {:+.3f}'.format(*det.xyz)]
            lines.append(self.publish_position(det.xyz, stamp))
        self.publish_debug(draw_det(img, det, lines), stamp)

    def publish_position(self, xyz, stamp):
        """카메라 좌표를 base_link 로 바꿔 발행하고, 표시할 글자를 반환."""
        point = PointStamped()
        point.header.stamp = stamp
        point.header.frame_id = self.optical_frame
        point.point.x, point.point.y, point.point.z = (float(v) for v in xyz)
        try:
            tf = self.tf_buffer.lookup_transform(
                self.base_frame, self.optical_frame, Time.from_msg(stamp),
                timeout=Duration(seconds=0.2))
        except TransformException as e:
            self.get_logger().warning(f'TF 없음: {e}', throttle_duration_sec=2.0)
            return 'no TF'
        p = do_transform_point(point, tf).point
        seconds = stamp.sec + stamp.nanosec * 1e-9
        median = self.tracker.update(np.array([p.x, p.y, p.z]), seconds)
        if median is None:
            return 'collecting...'
        out = PointStamped()
        out.header.stamp = stamp
        out.header.frame_id = self.base_frame
        out.point.x, out.point.y, out.point.z = (float(v) for v in median)
        self.pos_pub.publish(out)
        cam = tf.transform.translation
        self.publish_marker(median, np.array([cam.x, cam.y, cam.z]), stamp)
        text = 'base    x {:+.3f} y {:+.3f} z {:+.3f}'.format(*median)
        self.get_logger().info(text, throttle_duration_sec=1.0)
        return text

    def publish_marker(self, surface, camera, stamp):
        """표시용 정육면체를 발행. 보이는 면에서 시선 방향으로 반 변만큼 안쪽을 중심으로 근사."""
        ray = surface - camera
        center = surface + ray / np.linalg.norm(ray) * self.box_size / 2
        marker = Marker(ns=self.target, type=Marker.CUBE, action=Marker.ADD)
        marker.header.stamp = stamp
        marker.header.frame_id = self.base_frame
        pos = marker.pose.position
        pos.x, pos.y, pos.z = (float(v) for v in center)
        marker.pose.orientation.w = 1.0  # 상자가 돌아간 각도는 추정하지 않음
        marker.scale.x = marker.scale.y = marker.scale.z = float(self.box_size)
        marker.color.r, marker.color.g, marker.color.b = 0.2, 0.7, 1.0
        marker.color.a = 0.8
        marker.lifetime = Duration(seconds=1.0).to_msg()  # 놓치면 사라짐
        self.marker_pub.publish(marker)

    def publish_debug(self, img, stamp):
        """표시 영상을 jpg 로 발행 (구독자가 있을 때만)."""
        if self.debug_pub.get_subscription_count() == 0:
            return
        msg = CompressedImage(format='jpeg')
        msg.header.stamp = stamp
        msg.data = cv2.imencode('.jpg', img)[1].tobytes()
        self.debug_pub.publish(msg)


def main(args=None):
    """노드 실행."""
    rclpy.init(args=args)
    node = None
    try:
        node = BoxNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.tf_listener.executor.shutdown()
            node.tf_node.destroy_node()
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
