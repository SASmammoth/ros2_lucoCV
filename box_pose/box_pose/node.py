"""
상자 자세 추정 ROS 2 노드 (box_pose_node).

~/estimate (std_srvs/Trigger) 를 호출하면 새 프레임 n_frames 장을 모아 추정하고
결과를 응답 message 와 ~/boxes 에 JSON 으로 냄. ~/markers, ~/debug/compressed 는 RViz 용.
auto_period > 0 이면 그 주기로 스스로 추정 (디버그용).

~/get_pose (luco_interfaces/GetBoxPose) 는 태스크 플래너·팔 쪽에서 쓰는 조회 서비스.
가장 최근 추정 결과(refresh=true 면 지금 새로 추정한 결과)를 x, y, th 등 필드로 돌려줌.
"""
import json
import os
import threading
import time

import cv2
from geometry_msgs.msg import Point
import message_filters
import numpy as np
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from luco_interfaces.srv import GetBoxPose
from std_msgs.msg import Header, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from .box_fit import BoxSpec, corners, FitParams
from .cloud import draw_wireframe, EDGES
from .detector import Detector
from .estimator import CloudParams, estimate_frame, merge_frames, select_boxes
from .interface import box_to_msg


def color_to_bgr(msg):
    img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
    img = img[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
    return img[:, :, ::-1].copy() if msg.encoding == 'rgb8' else img.copy()


def depth_to_array(msg):
    """16UC1(mm) Image → uint16 배열 (cv_bridge 는 numpy 2 와 안 맞을 수 있어 직접 변환)."""
    if msg.encoding not in ('16UC1', 'mono16'):
        raise ValueError(f'16UC1 깊이가 필요함: {msg.encoding}')
    a = np.frombuffer(msg.data, np.uint16).reshape(msg.height, msg.step // 2)
    return a[:, :msg.width]


def tf_to_matrix(tf):
    q, t = tf.transform.rotation, tf.transform.translation
    x, y, z, w = q.x, q.y, q.z, q.w
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    T[:3, 3] = [t.x, t.y, t.z]
    return T


class BoxPoseNode(Node):
    def __init__(self):
        super().__init__('box_pose_node')

        def p(name, default):
            return self.declare_parameter(name, default).value

        model_dir = p('model_dir', os.path.join(
            os.environ.get('LUCO_MODEL_DIR', '~/luco_ws/model'), 'box_openvino_model'))
        device = p('device', 'AUTO')
        self.conf = p('conf', 0.5)
        color = p('color_topic', '/camera/camera/color/image_raw')
        depth = p('depth_topic', '/camera/camera/aligned_depth_to_color/image_raw')
        info = p('info_topic', '/camera/camera/color/camera_info')
        self.base_frame = p('base_frame', 'base_link')
        # realsense 의 frame_id 는 luco URDF 와 이어져 있지 않아 URDF 프레임 이름을 지정
        self.optical_frame = p('optical_frame', 'head_camera_optical_frame')
        # optical_frame 원점에서 D435 컬러 렌즈까지 (optical 좌표: 오른쪽, 아래, 앞, m).
        # URDF head_camera_link 는 본체 앞면 가운데라 렌즈는 왼쪽 32.5mm, 앞면에서 4.3mm 뒤
        self.camera_offset = np.array(p('camera_offset', [-0.0325, 0.0, -0.0023]), float)
        reliable = p('qos_reliable', True)

        self.cloud_params = CloudParams(
            depth_scale=p('depth_scale', 0.001), max_range=p('max_range', 2.0),
            mask_erode_px=p('mask_erode_px', 4), z_floor=p('z_floor', 0.015),
            max_points=p('max_points', 2000))
        self.fit_params = FitParams(
            floor_z=p('floor_z', -0.0613), huber_k=p('huber_k', 0.01),
            max_iter=p('max_iter', 30), lambda0=p('lambda0', 0.01),
            sym90_tol=p('sym90_tol', 0.10), min_points=p('min_points', 150),
            max_rms=p('max_rms', 0.012), inlier_dist=p('inlier_dist', 0.02),
            min_inlier_ratio=p('min_inlier_ratio', 0.6),
            open_box_drop_inner=p('open_box_drop_inner', True))
        self.n_frames = p('n_frames', 5)
        self.publish_markers = p('publish_markers', True)
        auto_period = p('auto_period', 0.0)

        self.specs = {}
        for i, (name, is_open) in enumerate((('00_supply_box', False), ('01_victim_box', True))):
            name = p(f'box{i}_name', name)
            size = list(p(f'box{i}_size', [0.0, 0.0, 0.0]))     # TODO(경민): L, W, H (m)
            is_open = p(f'box{i}_open', is_open)
            wall = p(f'box{i}_wall_t', 0.005)
            floor = p(f'box{i}_floor_t', 0.005)
            if len(size) == 3 and min(size) > 0:
                self.specs[i] = BoxSpec(name, *map(float, size), is_open, wall, floor)
            else:
                self.get_logger().warning(f'{name}: box{i}_size 가 없어 이 상자는 추정하지 않음')
        if not self.specs:
            raise SystemExit('상자 치수가 하나도 없음: config/box_pose.yaml 의 box0_size 를 채우기')

        self.detector = Detector(model_dir, device)
        self.k = None
        self.frames = []
        self.collecting = False
        self.lock = threading.Lock()
        self.enough = threading.Event()
        self.run_lock = threading.Lock()    # ~/get_pose(refresh) 와 타이머가 동시에 추정하지 않게
        self.last = None                    # 최근 추정 (stamp, boxes, n_frames). 없으면 None

        self.tf_buffer = Buffer()
        # TF 는 전용 노드+스레드로 받음 (추정 중에도 계속 갱신되도록)
        self.tf_node = rclpy.create_node('box_pose_tf', use_global_arguments=False)
        self.tf_listener = TransformListener(self.tf_buffer, self.tf_node, spin_thread=True)

        self.result_pub = self.create_publisher(String, '~/boxes', 1)
        self.marker_pub = self.create_publisher(MarkerArray, '~/markers', 1)
        self.debug_pub = self.create_publisher(CompressedImage, '~/debug/compressed', 1)

        sensor_group = MutuallyExclusiveCallbackGroup()
        work_group = MutuallyExclusiveCallbackGroup()
        query_group = MutuallyExclusiveCallbackGroup()  # 추정 중에도 최근 결과는 바로 응답
        qos = (QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE)
               if reliable else qos_profile_sensor_data)
        self.create_subscription(CameraInfo, info, self.on_info, qos,
                                 callback_group=sensor_group)
        subs = [message_filters.Subscriber(self, Image, t, qos_profile=qos,
                                           callback_group=sensor_group)
                for t in (color, depth)]
        self.sync = message_filters.ApproximateTimeSynchronizer(subs, queue_size=5, slop=0.03)
        self.sync.registerCallback(self.on_images)
        self.create_service(Trigger, '~/estimate', self.on_estimate, callback_group=work_group)
        self.create_service(GetBoxPose, '~/get_pose', self.on_get_pose,
                            callback_group=query_group)
        if auto_period > 0:
            self.create_timer(auto_period, self.run, callback_group=work_group)
        self.get_logger().info(
            f'준비됨: {[s.name for s in self.specs.values()]}, 서비스 ~/estimate, ~/get_pose')

    def on_info(self, msg):
        self.k = (msg.k[0], msg.k[4], msg.k[2], msg.k[5])

    def on_images(self, color_msg, depth_msg):
        with self.lock:
            if not self.collecting:
                return
            self.frames.append((color_msg, depth_msg))
            if len(self.frames) >= self.n_frames:
                self.collecting = False
                self.enough.set()

    def on_estimate(self, request, response):
        response.success, response.message = self.run()
        return response

    def on_get_pose(self, request, response):
        """최근(refresh 면 새로 추정한) 결과에서 class_name 상자를 골라 응답."""
        response.header.frame_id = self.base_frame
        if request.refresh:
            before = self.last
            ok, text = self.run()
            if self.last is before:         # 추정 자체가 안 됨 (영상·TF 없음 등)
                response.success, response.message = False, text
                return response
        last = self.last
        if last is None:
            response.success = False
            response.message = '아직 추정 결과 없음: refresh=true 로 호출하거나 auto_period 설정'
            return response
        stamp, boxes, n_frames = last
        age = (self.get_clock().now() - Time.from_msg(stamp)).nanoseconds * 1e-9
        response.header = Header(frame_id=self.base_frame, stamp=stamp)
        response.age, response.n_frames = max(0.0, age), n_frames
        floor_z, tol = self.fit_params.floor_z, self.fit_params.sym90_tol
        picked = select_boxes(boxes, request.class_name)
        response.boxes = [box_to_msg(b, floor_z, tol) for b in picked]
        if picked:
            response.box = response.boxes[0]
        if request.max_age > 0 and age > request.max_age:
            response.success = False
            response.message = f'결과가 오래됨: {age:.1f}s > max_age {request.max_age:.1f}s'
        elif not picked:
            response.success = False
            response.message = f'{request.class_name or "상자"} 검출 없음'
        else:
            b = response.box
            response.success = b.ok
            response.message = (f'{b.class_name} x={b.x:+.3f} y={b.y:+.3f} '
                                f'th={np.rad2deg(b.th):+.1f}deg'
                                + ('' if b.ok else f' NG: {b.reason}'))
        return response

    def collect(self, timeout=5.0):
        """요청 이후에 들어온 프레임 n_frames 장."""
        with self.lock:
            self.frames, self.collecting = [], True
            self.enough.clear()
        self.enough.wait(timeout)
        with self.lock:
            self.collecting = False
            return list(self.frames)

    def lookup(self, stamp):
        tf = self.tf_buffer.lookup_transform(
            self.base_frame, self.optical_frame, Time.from_msg(stamp),
            timeout=Duration(seconds=0.2))
        T = tf_to_matrix(tf)
        T[:3, 3] += T[:3, :3] @ self.camera_offset
        return T

    def run(self):
        """한 번 추정. (성공 여부, JSON 또는 실패 이유). 결과가 나오면 self.last 갱신."""
        with self.run_lock:
            return self._run()

    def _run(self):
        start = time.monotonic()
        frames = self.collect()
        if not frames or self.k is None:
            return self.fail('영상 또는 camera_info 가 안 들어옴')
        results, errors = [], []
        for color_msg, depth_msg in frames:
            try:
                T = self.lookup(color_msg.header.stamp)
                depth = depth_to_array(depth_msg)
            except (TransformException, ValueError) as e:
                errors.append(str(e))
                continue
            img = color_to_bgr(color_msg)
            if depth.shape != img.shape[:2]:
                errors.append('depth 크기가 컬러와 다름: align_depth 확인')
                continue
            dets = self.detector(img, self.conf)
            results.append(estimate_frame(dets, depth, self.k, T, self.specs, self.cloud_params,
                                          self.fit_params, self.get_logger().info))
        if not results:
            return self.fail(errors[-1])
        boxes = merge_frames(results, self.fit_params)
        for box in boxes:
            if not box.ok:
                self.get_logger().warning(f'{box.spec.name}: {box.reason}')
        header = frames[-1][0].header
        self.last = (header.stamp, boxes, len(results))
        data = {
            'frame_id': self.base_frame,
            'stamp': header.stamp.sec + header.stamp.nanosec * 1e-9,
            'n_frames': len(results),
            'boxes': [b.to_dict(self.fit_params.floor_z, self.fit_params.sym90_tol)
                      for b in boxes],
        }
        text = json.dumps(data)
        self.result_pub.publish(String(data=text))
        if self.publish_markers:
            self.marker_pub.publish(self.markers(boxes, header.stamp))
        self.publish_debug(boxes, frames[-1], T)
        summary = ', '.join(
            f'{b.spec.name} x={b.beta[0]:+.3f} y={b.beta[1]:+.3f} '
            f'th={np.rad2deg(b.beta[2]):+.1f} {"ok" if b.ok else "NG"}' for b in boxes)
        self.get_logger().info(f'{summary or "상자 없음"} ({time.monotonic() - start:.1f}s)')
        return bool(boxes) and all(b.ok for b in boxes), text

    def fail(self, reason):
        self.get_logger().warning(reason)
        return False, reason

    def markers(self, boxes, stamp):
        """와이어프레임, 꼭짓점, 사용한 점, 이름."""
        array = MarkerArray(markers=[Marker(action=Marker.DELETEALL)])

        def marker(kind, i, ns, scale, color, points=()):
            m = Marker(ns=ns, id=i, type=kind, action=Marker.ADD)
            m.header.frame_id, m.header.stamp = self.base_frame, stamp
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = scale
            m.color.r, m.color.g, m.color.b = color
            m.color.a = 1.0
            m.points = [Point(x=float(a), y=float(b), z=float(c)) for a, b, c in points]
            array.markers.append(m)
            return m

        for i, box in enumerate(boxes):
            color = (0.2, 0.9, 0.2) if box.ok else (1.0, 0.2, 0.2)
            c = corners(box.beta, box.spec, self.fit_params.floor_z)
            marker(Marker.LINE_LIST, i, 'wire', 0.004, color,
                   [c[j] for edge in EDGES for j in edge])
            marker(Marker.SPHERE_LIST, i, 'corners', 0.012, color, c)
            marker(Marker.POINTS, i, 'points', 0.003, (1.0, 1.0, 0.0), box.points[::4])
            label = marker(Marker.TEXT_VIEW_FACING, i, 'label', 0.03, color)
            label.text = box.spec.name
            label.pose.position.x, label.pose.position.y = map(float, box.beta[:2])
            label.pose.position.z = float(c[:, 2].max() + 0.04)
        return array

    def publish_debug(self, boxes, frame, T):
        if self.debug_pub.get_subscription_count() == 0:
            return
        img = color_to_bgr(frame[0])
        for box in boxes:
            draw_wireframe(img, corners(box.beta, box.spec, self.fit_params.floor_z), T, self.k,
                           (0, 255, 0) if box.ok else (0, 0, 255))
        msg = CompressedImage(header=frame[0].header, format='jpeg')
        msg.data = cv2.imencode('.jpg', img)[1].tobytes()
        self.debug_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = None
    executor = MultiThreadedExecutor(num_threads=4)
    try:
        node = BoxPoseNode()
        executor.add_node(node)
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.enough.set()           # 영상을 기다리던 작업 스레드를 바로 깨움
        executor.shutdown(timeout_sec=1.0)
        if node is not None:
            node.tf_listener.executor.shutdown()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
