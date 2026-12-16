"""
상자 자세 추정 ROS 2 노드 (box_pose_node).

~/estimate (std_srvs/Trigger) 를 호출하면 새 프레임 n_frames 장을 모아 추정하고
결과를 응답 message 와 ~/boxes 에 JSON 으로 냄. ~/markers, ~/debug/compressed 는 RViz 용.
auto_period > 0 이면 그 주기로 스스로 추정 (디버그용).

~/get_pose (luco_interfaces/GetBoxPose) 는 태스크 플래너·팔 쪽에서 쓰는 조회 서비스.
가장 최근 추정 결과(refresh=true 면 지금 새로 추정한 결과)를 x, y, th 등 필드로 돌려줌.

라이프사이클 노드: active 일 때만 카메라를 구독하고 추정함 (BoxPoseNode 독스트링).
autostart=true(기본)면 뜨자마자 active, false 면 unconfigured 로 대기 (bringup 이 이렇게 띄움).
"""
import json
import os
import threading
import time

import cv2
from geometry_msgs.msg import Point
from luco_interfaces.srv import GetBoxPose
import message_filters
import numpy as np
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.lifecycle import Node, State, TransitionCallbackReturn
from rclpy.qos import DurabilityPolicy, qos_profile_sensor_data, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import Header, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from .box_fit import BoxSpec, corners, FitParams
from .camera_calib import APPLIED_TOPIC, CameraCalib, no_correction, parse_applied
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
    """
    라이프사이클 노드. 상태별로 하는 일:

      unconfigured : 파라미터만 선언. 서비스는 있지만 success=false 로 응답
      inactive     : 모델(OpenVINO) 로드, 발행자 준비. 카메라·TF 는 구독 안 함 (CPU 쉼)
      active       : 카메라·TF 구독, auto_period 타이머. ~/estimate, ~/get_pose 동작
    """

    def __init__(self):
        super().__init__('box_pose_node')
        self.read_params()                  # 선언 (값은 on_configure 에서 다시 읽음)
        autostart = self.declare_parameter('autostart', True).value

        self.specs = {}
        self.detector = None
        self.calib = None
        self.R_base_mount = None
        # lane_nav camera_calib_tf 가 보정을 TF 에 넣었으면 자체 보정은 안 함 (이중 보정 방지)
        self.tf_calib = False
        if APPLIED_TOPIC:
            self.create_subscription(
                String, APPLIED_TOPIC, self.on_calib_applied,
                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.k = None
        self.frames = []
        self.collecting = False
        self.active = False
        self.lc_state = 'unconfigured'      # 응답 메시지용 (unconfigured / inactive / active)
        self.lock = threading.Lock()
        self.enough = threading.Event()
        self.run_lock = threading.Lock()    # ~/get_pose(refresh) 와 타이머가 동시에 추정하지 않게
        self.last = None                    # 최근 추정 (stamp, boxes, n_frames). 없으면 None
        self.tf_buffer = None
        self.tf_node = None
        self.tf_listener = None
        self.pubs = []                      # configure 에서 만들고 cleanup 에서 없앰
        self.io = []                        # 활성일 때만 있는 구독·타이머
        self._subs = []                     # message_filters 구독

        self.sensor_group = MutuallyExclusiveCallbackGroup()
        self.work_group = MutuallyExclusiveCallbackGroup()
        query_group = MutuallyExclusiveCallbackGroup()  # 추정 중에도 최근 결과는 바로 응답
        # 서비스는 상태와 상관없이 항상 있음 (부르는 쪽이 기다리다 멈추지 않게, 비활성이면 실패 응답)
        self.create_service(Trigger, '~/estimate', self.on_estimate,
                            callback_group=self.work_group)
        self.create_service(GetBoxPose, '~/get_pose', self.on_get_pose,
                            callback_group=query_group)

        if autostart:
            if self.trigger_configure() == TransitionCallbackReturn.SUCCESS:
                self.trigger_activate()
        else:
            self.get_logger().info('unconfigured 로 대기 (configure → activate 하면 추정 시작)')

    def read_params(self):
        """파라미터를 읽음. 처음 부르면 기본값으로 선언 (cleanup → configure 로 다시 읽을 수 있음)."""
        def p(name, default):
            if self.has_parameter(name):
                return self.get_parameter(name).value
            return self.declare_parameter(name, default).value

        self.model_dir = p('model_dir', os.path.join(
            os.environ.get('LUCO_MODEL_DIR', '~/luco_ws/model'), 'box_openvino_model'))
        self.device = p('device', 'AUTO')
        self.conf = p('conf', 0.5)
        self.color_topic = p('color_topic', '/camera/camera/color/image_raw')
        self.depth_topic = p('depth_topic', '/camera/camera/aligned_depth_to_color/image_raw')
        self.info_topic = p('info_topic', '/camera/camera/color/camera_info')
        self.base_frame = p('base_frame', 'base_link')
        # realsense 의 frame_id 는 luco URDF 와 이어져 있지 않아 URDF 프레임 이름을 지정
        self.optical_frame = p('optical_frame', 'head_camera_optical_frame')
        # optical_frame 원점에서 D435 컬러 렌즈까지 (optical 좌표: 오른쪽, 아래, 앞, m).
        # URDF head_camera_link 는 본체 앞면 가운데라 렌즈는 왼쪽 32.5mm, 앞면에서 4.3mm 뒤
        self.camera_offset = np.array(p('camera_offset', [-0.0325, 0.0, -0.0023]), float)
        self.qos = (QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE)
                    if p('qos_reliable', True) else qos_profile_sensor_data)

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
        self.auto_period = p('auto_period', 0.0)
        # 카메라 장착 보정: lane_nav check_camera_pose 가 저장한 파일 (camera_calib.py)
        self.use_calib = p('camera_calib', True)
        self.calib_file = p('calib_file', os.environ.get(
            'LANE_NAV_CALIB', '~/.ros/lane_nav/camera_calib.yaml'))
        self.calib_frame = p('calib_frame', 'base_front')  # mount 보정의 기준 프레임 (lane_nav)

        self.box_params = []
        for i, (name, is_open) in enumerate((('00_supply_box', False), ('01_victim_box', True))):
            self.box_params.append((
                p(f'box{i}_name', name),
                list(p(f'box{i}_size', [0.0, 0.0, 0.0])),         # TODO(경민): L, W, H (m)
                p(f'box{i}_open', is_open), p(f'box{i}_wall_t', 0.005),
                p(f'box{i}_floor_t', 0.005)))

    # ---------------- 라이프사이클 ----------------
    def on_configure(self, state: State) -> TransitionCallbackReturn:
        """unconfigured → inactive: 파라미터 읽기, 상자 치수, 모델 로드, 발행자."""
        self.read_params()
        self.specs = {}
        for i, (name, size, is_open, wall, floor) in enumerate(self.box_params):
            if len(size) == 3 and min(size) > 0:
                self.specs[i] = BoxSpec(name, *map(float, size), is_open, wall, floor)
            else:
                self.get_logger().warning(f'{name}: box{i}_size 가 없어 이 상자는 추정하지 않음')
        if not self.specs:
            self.get_logger().error('상자 치수가 하나도 없음: config/box_pose.yaml 의 box0_size')
            return TransitionCallbackReturn.FAILURE
        try:
            self.detector = Detector(self.model_dir, self.device)
        except (SystemExit, Exception) as e:     # 모델 폴더 없음, openvino 없음 등
            self.get_logger().error(f'모델 로드 실패: {e}')
            return TransitionCallbackReturn.FAILURE
        self.pubs = [self.create_publisher(String, '~/boxes', 1),
                     self.create_publisher(MarkerArray, '~/markers', 1),
                     self.create_publisher(CompressedImage, '~/debug/compressed', 1)]
        self.result_pub, self.marker_pub, self.debug_pub = self.pubs
        self.calib = self.make_calib()
        self.lc_state = 'inactive'
        self.get_logger().info(f'configure: {[s.name for s in self.specs.values()]}, 모델 로드됨')
        return TransitionCallbackReturn.SUCCESS

    def on_activate(self, state: State) -> TransitionCallbackReturn:
        """inactive → active: 카메라·TF 구독 시작. 이전 결과는 버림."""
        self.last = None
        self.open_io()
        self.active, self.lc_state = True, 'active'
        self.get_logger().info(
            f'활성: 구독 {self.color_topic} + depth, 서비스 ~/estimate, ~/get_pose'
            + (f', {self.auto_period}s 마다 자동 추정' if self.auto_period > 0 else ''))
        return TransitionCallbackReturn.SUCCESS

    def on_deactivate(self, state: State) -> TransitionCallbackReturn:
        """active → inactive: 구독을 끊어 CPU 를 쉼. 진행 중인 추정은 실패로 끝남."""
        self.active = False
        self.enough.set()                   # 영상을 기다리던 추정 스레드를 깨움
        self.close_io()
        self.lc_state = 'inactive'
        self.get_logger().info('비활성: 카메라·TF 구독 끊음')
        return TransitionCallbackReturn.SUCCESS

    def on_cleanup(self, state: State) -> TransitionCallbackReturn:
        """inactive → unconfigured: 모델과 발행자 해제."""
        self.release()
        self.lc_state = 'unconfigured'
        return TransitionCallbackReturn.SUCCESS

    def on_shutdown(self, state: State) -> TransitionCallbackReturn:
        self.active = False
        self.enough.set()
        self.close_io()
        self.release()
        self.lc_state = 'finalized'
        return TransitionCallbackReturn.SUCCESS

    def on_calib_applied(self, msg):
        a = parse_applied(msg.data)
        tf_calib = bool(a and a['enabled'])
        if tf_calib != self.tf_calib:
            self.get_logger().info(
                f'카메라 장착 보정이 TF 에 들어감 ({a["camera_correction_deg"]}, '
                f'{a["mount_correction_deg"]}) → 자체 보정 안 함' if tf_calib else
                '카메라 장착 보정: TF 에 없음 → 보정 파일로 자체 보정')
        self.tf_calib = tf_calib

    def make_calib(self):
        """카메라 장착 보정 (없거나 끄면 None → URDF + camera_offset 만)."""
        if not self.use_calib:
            self.get_logger().info('카메라 장착 보정 안 씀 (camera_calib:=false)')
            return None
        try:
            from ament_index_python.packages import get_package_share_directory
            params_yaml = os.path.join(get_package_share_directory('lane_nav'), 'config',
                                       'lane_nav.yaml')
        except Exception:                   # lane_nav 가 설치 안 됨
            params_yaml = ''
        calib = CameraCalib(self.calib_file, params_yaml)
        if not calib.available:
            self.get_logger().warning('lane_nav 가 없어 카메라 장착 보정을 못 씀')
            return None
        calib.refresh()
        self.get_logger().info(f'카메라 장착 보정: {calib.describe()}')
        return calib

    def open_io(self):
        if self.io:
            return
        self.k = None
        self.R_base_mount = None            # base_frame ← calib_frame 회전 (처음 쓸 때 TF 로)
        self.tf_buffer = Buffer()
        # TF 는 전용 노드+스레드로 받음 (추정 중에도 계속 갱신되도록)
        self.tf_node = rclpy.create_node('box_pose_tf', use_global_arguments=False)
        self.tf_listener = TransformListener(self.tf_buffer, self.tf_node, spin_thread=True)
        self.io = [self.create_subscription(CameraInfo, self.info_topic, self.on_info, self.qos,
                                            callback_group=self.sensor_group)]
        if self.auto_period > 0:
            self.io.append(self.create_timer(self.auto_period, self.run,
                                             callback_group=self.work_group))
        self._subs = [message_filters.Subscriber(self, Image, t, qos_profile=self.qos,
                                                 callback_group=self.sensor_group)
                      for t in (self.color_topic, self.depth_topic)]
        self.sync = message_filters.ApproximateTimeSynchronizer(self._subs, queue_size=5,
                                                                slop=0.03)
        self.sync.registerCallback(self.on_images)

    def close_io(self):
        for x in self.io:
            if hasattr(x, 'cancel'):            # 타이머
                self.destroy_timer(x)
            else:
                self.destroy_subscription(x)
        for s in self._subs:
            self.destroy_subscription(s.sub)
        self.io, self._subs = [], []
        if self.tf_listener is not None:
            self.tf_listener.executor.shutdown()
            self.tf_node.destroy_node()
            self.tf_listener = self.tf_node = None

    def release(self):
        with self.run_lock:                 # 진행 중인 추정이 끝난 뒤 모델을 놓음
            self.detector = None
        for pub in self.pubs:
            self.destroy_publisher(pub)
        self.pubs = []
        self.last = None

    def inactive_message(self):
        need = 'configure → activate' if self.lc_state == 'unconfigured' else 'activate'
        return f'비활성 ({self.lc_state}): {need} 한 뒤 호출'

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
        if not self.active:
            response.success = False
            response.message = self.inactive_message()
            return response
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
        """base ← 컬러 렌즈 4x4 (URDF TF + camera_offset + 장착 보정)."""
        tf = self.tf_buffer.lookup_transform(
            self.base_frame, self.optical_frame, Time.from_msg(stamp),
            timeout=Duration(seconds=0.2))
        T = tf_to_matrix(tf)
        if self.calib is None or self.tf_calib:
            return no_correction(T, self.camera_offset)
        if self.R_base_mount is None:       # 고정 관계 (base_link ← base_front 는 yaw 180°)
            mount = self.tf_buffer.lookup_transform(
                self.base_frame, self.calib_frame, Time(), timeout=Duration(seconds=0.2))
            self.R_base_mount = tf_to_matrix(mount)[:3, :3]
        return self.calib.apply(T, self.camera_offset, self.R_base_mount)

    def run(self):
        """한 번 추정. (성공 여부, JSON 또는 실패 이유). 결과가 나오면 self.last 갱신."""
        with self.run_lock:
            if not self.active or self.detector is None:
                return False, self.inactive_message()
            return self._run()

    def _run(self):
        start = time.monotonic()
        if self.calib is not None and self.calib.refresh():   # check_camera_pose 가 새로 저장
            self.get_logger().info(f'카메라 장착 보정 다시 읽음: {self.calib.describe()}')
        frames = self.collect()
        if not self.active:
            return self.fail('추정 중에 비활성으로 바뀜')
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
            node.active = False
            node.enough.set()           # 영상을 기다리던 작업 스레드를 바로 깨움
        executor.shutdown(timeout_sec=1.0)
        if node is not None and node.tf_listener is not None:
            node.tf_listener.executor.shutdown()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
