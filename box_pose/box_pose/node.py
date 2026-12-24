"""
상자 자세 추정 ROS 2 노드 (box_pose_node).

~/estimate (std_srvs/Trigger) 를 호출하면 새 프레임 n_frames 장을 모아 추정하고
결과를 응답 message 와 ~/boxes 에 JSON 으로 냄. RViz / 모니터(luco_monitor BOX 화면) 용:
  ~/markers           상자 와이어프레임, 꼭짓점, 쓴 점, 이름 (MarkerArray)
  ~/cloud             마지막 추정 프레임의 컬러 점군, 카메라 전부 합침
                      (PointCloud2 xyz+rgb, base_frame, 구독자가 있을 때만)
  ~/debug/compressed  헤드 영상 + 검출 박스(마스크 윤곽, 이름, 점수) + 상자 와이어프레임.
                      active 이고 구독자가 있으면 debug_period 마다 최신 영상으로도 냄 (추정 중엔 쉼)
  ~/wrist/debug/compressed  손목 카메라(/camera/camera/...)의 같은 영상
                            (헤드 말고 다른 카메라는 ~/<이름>/debug/...)

깊이 카메라 여러 대 (cameras 파라미터, 기본 head + wrist): 카메라마다 n_frames 장으로 따로 추정한 뒤
상자 종류마다 하나만 남김. cameras 순서가 우선순위: 헤드가 ok 로 찾으면 헤드 결과, 헤드에 없거나 ok 가
아닐 때만 손목 결과
(헤드에서 옆이 잘려 크기를 모르면 크기를 확인한 손목이 먼저, size_check.py). 앞 카메라(헤드)가 찾은 자세는 다음 카메라의 추가
시작점으로 씀 (손목이 윗부분만 볼 때 앞 / 뒤 벽을 헷갈리지 않게). 영상이 안 들어오는 카메라는 건너뜀.
헤드는 lane_nav 장착 보정을 쓰고, 손목은 top_cut(헤진 윗부분 버림)과 바닥 보정(floor.py: 프레임마다
깊이의 바닥 면으로 카메라 기울기·높이를 바로잡음, 팔 오차 대응)을 씀.
  ~/state             라이프사이클 상태 (unconfigured / inactive / active, String, transient local)
auto_period > 0 이면 그 주기로 스스로 추정 (디버그용).

~/get_pose (luco_interfaces/GetBoxPose) 는 태스크 플래너·팔 쪽에서 쓰는 조회 서비스.
가장 최근 추정 결과(refresh=true 면 지금 새로 추정한 결과)를 x, y, th 등 필드로 돌려줌.

~/<카메라>/estimate (std_srvs/Trigger): 카메라 하나만으로 ~/estimate 와 같은 일 (응답 JSON 도 같음).
~/estimate_top (std_srvs/Trigger): 손목 카메라로 victim box 를 위에서 내려다볼 때 (top_view.py).
YOLO 없이 깊이 화면 전체로 열린 상자 + 열십자 칸막이를 맞추고, 결과를 base 좌표와 함께
그리퍼 기준(TCP → 상자 윗면 가운데, gripper_base_link 축)으로 응답 message 와 ~/top 에 JSON 으로 냄.
~/top/markers: 그 상자(주황) + TCP → 윗면 가운데 화살표(하늘색) + 오프셋 글자 (transient local).
~/top/debug/compressed: 손목 영상 + 상자 / 칸막이 + 가운데(+) + 접근축이 윗면 높이에 닿는 곳(○) → 화살표
                        + 옮길 양 글자. 추정할 때마다 한 장 (luco_monitor CAM_ARM 칸에 잠깐 뜸).
팔 관절 TF 는 오차가 있지만 그리퍼 ← 카메라는 고정이라 그리퍼 기준 값으로 팔을 옮기는 게 더 정확함.

YOLO 검출은 box_detector_node(detector_node.py)가 함: 이 노드는 모델을 읽지 않고
{detector_ns}/<카메라>/detections + mask (detections.py) 를 받아, 같은 stamp 의 컬러·깊이 영상과 짝지어 씀.
그래서 상자 위치 추정을 하려면 box_detector_node 가 active 이고 그 카메라가 켜져 있어야 함
(이 노드가 active 면 검출 결과를 구독하므로 검출 노드가 알아서 그 카메라 검출을 돌림).
~/estimate_top 은 YOLO 를 안 쓰므로 검출 노드 없이도 동작.

라이프사이클 노드: active 일 때만 카메라를 구독하고 추정함 (BoxPoseNode 독스트링).
autostart=true(기본)면 뜨자마자 active, false 면 unconfigured 로 대기 (bringup 이 이렇게 띄움).
"""
from collections import OrderedDict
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
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, PointCloud2, PointField
from std_msgs.msg import Header, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from .box_fit import BoxSpec, corners, FitParams
from .camera_calib import APPLIED_TOPIC, CameraCalib, no_correction, parse_applied
from .cloud import draw_wireframe, EDGES, transform
from .detections import decode, names_of, stamp_key
from .floor import floor_correction, FloorParams
from .estimator import (Box, CloudParams, drop_rejected, estimate_frame, merge_cameras,
                        merge_frames, rejected_spots, seeds_from, select_boxes)
from .interface import box_to_msg
from .images import color_to_bgr, depth_to_array, draw_dets, mono8_to_array, to_jpeg_msg
from .lifecycle_guard import guard_change_state
from .size_check import SizeParams
from .top_view import approach_hit, draw_top, estimate_top, gripper_offset, top_spec, TopParams


KEEP = 30          # 카메라마다 기억하는 최근 영상 / 검출 결과 수 (15 fps 로 2 초)


def trim(od, n=KEEP):
    while len(od) > n:
        od.popitem(last=False)


def tf_to_matrix(tf):
    q, t = tf.transform.rotation, tf.transform.translation
    x, y, z, w = q.x, q.y, q.z, q.w
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    T[:3, 3] = [t.x, t.y, t.z]
    return T


class Camera:
    """깊이 카메라 하나의 설정과 수집 상태 (토픽, TF 프레임, 최근 영상, 모으는 프레임)."""

    def __init__(self, name, color_topic, depth_topic, info_topic, optical_frame='',
                 camera_offset=(0.0, 0.0, 0.0), use_calib=False, top_cut=False,
                 floor_correct=False):
        self.name = name
        self.color_topic, self.depth_topic, self.info_topic = color_topic, depth_topic, info_topic
        self.optical_frame = optical_frame          # 비우면 영상 header.frame_id
        self.camera_offset = np.array(camera_offset, float)
        self.use_calib = use_calib                  # lane_nav 장착 보정 (헤드 카메라만)
        self.top_cut = top_cut                      # box{i}_top_cut 적용 (위에서 보는 손목 카메라)
        self.floor_correct = floor_correct          # 바닥 면으로 기울기·높이 보정 (팔 끝 손목 카메라)
        self.k = None
        self.frames = []
        self.collecting = None                      # None / 'raw' (컬러, 깊이) / 'det' (+ 검출)
        self.enough = threading.Event()
        self.last_rx = -1e9                         # 마지막 영상을 받은 시각 (monotonic)
        self.last_det_rx = -1e9                     # 마지막 검출 결과(영상과 짝지은)를 받은 시각
        self.recent = OrderedDict()                 # 컬러 stamp → (컬러, 깊이), 최근 KEEP 개
        self.metas = OrderedDict()                  # stamp → 검출 JSON (마스크 기다림)
        self.masks = OrderedDict()                  # stamp → 라벨 영상 (JSON 기다림)
        self.pending = OrderedDict()                # stamp → (검출, JSON) (컬러·깊이 기다림)
        self.latest_det = None                      # 가장 최근 ((컬러, 깊이), 검출, 이름) 디버그용
        self.subs = []                              # message_filters 구독
        self.sync = None
        self.det_subs = []                          # 검출 노드 결과 구독
        self.debug_pub = None

    def clear(self):
        self.recent.clear()
        self.metas.clear()
        self.masks.clear()
        self.pending.clear()
        self.latest_det = None

    def debug_topic(self):
        return '~/debug/compressed' if self.name == 'head' else f'~/{self.name}/debug/compressed'


class BoxPoseNode(Node):
    """
    라이프사이클 노드. 상태별로 하는 일:

      unconfigured : 파라미터만 선언. 서비스는 있지만 success=false 로 응답
      inactive     : 상자 치수 읽기, 발행자 준비. 카메라·TF·검출 결과는 구독 안 함 (CPU 쉼)
      active       : 카메라·TF·검출 결과(box_detector_node) 구독, auto_period 타이머.
                     ~/estimate, ~/get_pose, ~/estimate_top 동작
    """

    def __init__(self):
        super().__init__('box_pose_node')
        guard_change_state(self)            # 잘못된 전환 요청에 죽지 않게
        self.read_params()                  # 선언 (값은 on_configure 에서 다시 읽음)
        autostart = self.declare_parameter('autostart', True).value

        self.specs = {}
        self.class_names = {}               # 검출 노드가 알려 준 class_id → 이름 (그림용)
        self.calib = None
        self.R_base_mount = None
        # lane_nav camera_calib_tf 가 보정을 TF 에 넣었으면 자체 보정은 안 함 (이중 보정 방지)
        self.tf_calib = False
        if APPLIED_TOPIC:
            self.create_subscription(
                String, APPLIED_TOPIC, self.on_calib_applied,
                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.cameras = {}                   # 이름 → Camera (configure 에서 만듦)
        self.active = False
        self.lc_state = 'unconfigured'      # 응답 메시지용 (unconfigured / inactive / active)
        # 상태 알림 (모니터가 상자 단계 화면으로 바꿈). configure 와 상관없이 항상 있음
        self.state_pub = self.create_publisher(
            String, '~/state', QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.set_lc('unconfigured')
        self.lock = threading.Lock()
        self.run_lock = threading.Lock()    # ~/get_pose(refresh) 와 타이머가 동시에 추정하지 않게
        self.last_rejected = {}             # 최근 추정에서 크기가 안 맞아 뺀 것 {상자 이름: 설명}
        self.last = None                    # 최근 추정 (stamp, boxes, n_frames). 없으면 None
        self.tf_buffer = None
        self.tf_node = None
        self.tf_listener = None
        self.pubs = []                      # configure 에서 만들고 cleanup 에서 없앰
        self.io = []                        # 활성일 때만 있는 구독·타이머

        self.sensor_group = MutuallyExclusiveCallbackGroup()
        self.work_group = MutuallyExclusiveCallbackGroup()
        self.debug_group = MutuallyExclusiveCallbackGroup()
        query_group = MutuallyExclusiveCallbackGroup()  # 추정 중에도 최근 결과는 바로 응답
        # 추정 서비스는 자동 추정 타이머(work_group)와 다른 그룹: rclpy 실행기는 준비된 타이머를 서비스보다
        # 먼저 돌리므로, 같은 그룹이면 추정이 auto_period 보다 오래 걸릴 때 서비스가 계속 밀림.
        # 동시에 추정하지 않는 건 run_lock 이, 요청이 기다리는 동안 타이머가 끼어들지 않는 건 requests 가 맡음
        service_group = MutuallyExclusiveCallbackGroup()
        self.requests = 0                   # 기다리거나 처리 중인 추정 서비스 요청 수
        # 서비스는 상태와 상관없이 항상 있음 (부르는 쪽이 기다리다 멈추지 않게, 비활성이면 실패 응답)
        self.create_service(Trigger, '~/estimate', self.on_estimate,
                            callback_group=service_group)
        for name in self.camera_names:      # 카메라 하나만으로 추정 (미션: 손목으로 찾기, 헤드로 확인)
            self.create_service(
                Trigger, f'~/{name}/estimate',
                lambda req, res, name=name: self.on_estimate(req, res, [name]),
                callback_group=service_group)
        self.create_service(GetBoxPose, '~/get_pose', self.on_get_pose,
                            callback_group=query_group)
        self.create_service(Trigger, '~/estimate_top', self.on_estimate_top,
                            callback_group=service_group)
        self.last_top = None                # 최근 ~/estimate_top 결과 (dict)
        # 결과 영상은 한 번만 내면 와이파이(모니터 best effort)에서 잘 사라져서 몇 번 더 냄 [메시지, 남은 횟수]
        self.top_repeat = [None, 0]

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

        # YOLO 검출 노드 (box_detector_node): {detector_ns}/<카메라 이름>/detections, mask
        self.detector_ns = p('detector_ns', '/box_detector_node').rstrip('/')
        self.base_frame = p('base_frame', 'base_link')
        self.map_frame = p('map_frame', 'map')      # 결과에 xy_map 도 적음 (미션 노드용)
        self.camera_names = [str(c) for c in p('cameras', ['head', 'wrist'])]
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
        # 실시간 디버그 영상 주기 (초). 0 이면 추정할 때만. 구독자가 있을 때만 검출을 돌림
        self.debug_period = p('debug_period', 0.5)
        self.cloud_stride = max(1, int(p('cloud_stride', 4)))   # ~/cloud: 이 픽셀 간격으로
        self.auto_period = p('auto_period', 0.0)
        # 카메라 장착 보정: lane_nav check_camera_pose 가 저장한 파일 (camera_calib.py)
        self.use_calib = p('camera_calib', True)
        self.calib_file = p('calib_file', os.environ.get(
            'LANE_NAV_CALIB', '~/.ros/lane_nav/camera_calib.yaml'))
        self.calib_frame = p('calib_frame', 'base_front')  # mount 보정의 기준 프레임 (lane_nav)

        # 카메라별 설정. 헤드는 접두어 없이(예전 이름 그대로), 그 밖은 '<이름>_' 접두어.
        #   optical_frame: 비우면 영상 header.frame_id (드라이버 컬러 optical,
        #     예 head_d435_color_optical_frame). 드라이버 TF 는 luco_vision/camera_frames.py 의
        #     정적 TF 로 URDF *_camera_link 에 붙어 있음
        #   camera_offset: optical_frame 원점에서 컬러 렌즈까지 (optical 좌표: 오른쪽, 아래, 앞, m).
        #     드라이버 프레임을 쓰면 0. URDF head_camera_optical_frame 을 쓸 때만 [-0.0325, 0.0, -0.0023]
        #   top_cut: box{i}_top_cut 적용 (위에서 내려다보는 손목 카메라만 기본 true)
        self.camera_params = {}
        for name in self.camera_names:
            pre = '' if name == 'head' else f'{name}_'
            ns = '/camera/camera' if name == 'wrist' else f'/{name}/camera'   # 손목: 팀 설정 토픽
            self.camera_params[name] = dict(
                color_topic=p(f'{pre}color_topic', f'{ns}/color/image_raw'),
                depth_topic=p(f'{pre}depth_topic', f'{ns}/aligned_depth_to_color/image_raw'),
                info_topic=p(f'{pre}info_topic', f'{ns}/color/camera_info'),
                optical_frame=p(f'{pre}optical_frame', ''),
                camera_offset=list(p(f'{pre}camera_offset', [0.0, 0.0, 0.0])),
                use_calib=name == 'head',
                top_cut=bool(p(f'{pre}top_cut', name != 'head')),
                floor_correct=bool(p(f'{pre}floor_correct', name != 'head')))
        # 바닥 보정 (floor.py): 프레임마다 깊이에서 바닥 면을 찾아 카메라 기울기·높이를 바로잡음
        self.floor_params = FloorParams(
            band=p('floor_band', 0.08), max_tilt_deg=p('floor_max_tilt_deg', 10.0),
            max_shift=p('floor_max_shift', 0.08), min_points=p('floor_min_points', 400))

        # 크기 검사 (size_check.py): 마스크 + 깊이로 잰 크기가 상자 치수와 다른 검출(합판 등)을 뺌
        self.size_params = SizeParams(
            tol=p('size_tol', 0.4), margin=p('size_margin', 0.02),
            top_margin=p('size_top_margin', 0.10), min_ratio=p('size_min_ratio', 0.85),
            min_height_ratio=p('size_min_height_ratio', 0.85))
        self.size_checked = {i: self.size_params for i in range(2)
                             if p(f'box{i}_size_check', i == 1)}

        self.box_params = []
        for i, (name, is_open) in enumerate((('00_supply_box', False), ('01_victim_box', True))):
            self.box_params.append((
                p(f'box{i}_name', name),
                list(p(f'box{i}_size', [0.0, 0.0, 0.0])),         # TODO(경민): L, W, H (m)
                p(f'box{i}_open', is_open), p(f'box{i}_wall_t', 0.005),
                p(f'box{i}_floor_t', 0.005), p(f'box{i}_top_cut', 0.0),
                p(f'box{i}_divider_h', 0.0), p(f'box{i}_divider_t', 0.005)))

        # 위에서 내려다보는 victim box (~/estimate_top, top_view.py)
        self.top_camera = p('top_camera', 'wrist')
        self.top_box = int(p('top_box', 1))                     # box{i} 번호 (1 = victim box)
        self.top_gripper_frame = p('top_gripper_frame', 'gripper_base_link')
        # gripper_base_link → 손가락 사이 지점 (luco_arm_teleop joy_teleop.yaml tcp_offset)
        self.top_tcp_offset = [float(v) for v in p('top_tcp_offset', [-0.1047, 0.0189, 0.031])]
        self.top_params = TopParams(
            divider_h=p('top_divider_h', 0.15), divider_t=p('top_divider_t', 0.005),
            top_cut=p('top_top_cut', 0.0), stride=max(1, int(p('top_stride', 2))),
            max_range=p('top_max_range', 1.2))
        self.top_params.floor.min_ratio = p('top_floor_min_ratio', 0.3)

    # ---------------- 라이프사이클 ----------------
    def on_configure(self, state: State) -> TransitionCallbackReturn:
        """unconfigured → inactive: 파라미터 읽기, 상자 치수, 발행자."""
        self.read_params()
        self.specs = {}
        for i, (name, size, is_open, wall, floor, top_cut, div_h, div_t) in enumerate(
                self.box_params):
            if len(size) == 3 and min(size) > 0:
                self.specs[i] = BoxSpec(name, *map(float, size), is_open, wall, floor,
                                        float(top_cut), float(div_h), float(div_t))
            else:
                self.get_logger().warning(f'{name}: box{i}_size 가 없어 이 상자는 추정하지 않음')
        if not self.specs:
            self.get_logger().error('상자 치수가 하나도 없음: config/box_pose.yaml 의 box0_size')
            return TransitionCallbackReturn.FAILURE
        if not self.camera_params:
            self.get_logger().error('카메라가 없음: cameras 파라미터')
            return TransitionCallbackReturn.FAILURE
        self.cameras = {name: Camera(name, **kw) for name, kw in self.camera_params.items()}
        self.pubs = [self.create_publisher(String, '~/boxes', 1),
                     self.create_publisher(MarkerArray, '~/markers', 1),
                     self.create_publisher(PointCloud2, '~/cloud', 1),
                     self.create_publisher(String, '~/top', 1),
                     self.create_publisher(MarkerArray, '~/top/markers', QoSProfile(
                         depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)),
                     self.create_publisher(CompressedImage, '~/top/debug/compressed', 1)]
        (self.result_pub, self.marker_pub, self.cloud_pub, self.top_pub,
         self.top_marker_pub, self.top_debug_pub) = self.pubs
        for cam in self.cameras.values():
            cam.debug_pub = self.create_publisher(CompressedImage, cam.debug_topic(), 1)
            self.pubs.append(cam.debug_pub)
        self.calib = self.make_calib()
        self.set_lc('inactive')
        self.get_logger().info(f'configure: {[s.name for s in self.specs.values()]}, '
                               f'검출은 {self.detector_ns}')
        return TransitionCallbackReturn.SUCCESS

    def on_activate(self, state: State) -> TransitionCallbackReturn:
        """inactive → active: 카메라·TF 구독 시작. 이전 결과는 버림."""
        self.last = None
        self.open_io()
        self.active = True
        self.set_lc('active')
        cams = ', '.join(
            f'{c.name}({c.color_topic} + depth, TF {c.optical_frame or "영상 frame_id"}'
            + (', top_cut' if c.top_cut else '') + ')' for c in self.cameras.values())
        self.get_logger().info(
            f'활성: 카메라 {cams}, 서비스 ~/estimate, ~/get_pose, ~/estimate_top'
            + (f', {self.auto_period}s 마다 자동 추정' if self.auto_period > 0 else ''))
        return TransitionCallbackReturn.SUCCESS

    def on_deactivate(self, state: State) -> TransitionCallbackReturn:
        """active → inactive: 구독을 끊어 CPU 를 쉼. 진행 중인 추정은 실패로 끝남."""
        self.active = False
        self.wake()                         # 영상을 기다리던 추정 스레드를 깨움
        self.close_io()
        self.set_lc('inactive')
        self.get_logger().info('비활성: 카메라·TF 구독 끊음')
        return TransitionCallbackReturn.SUCCESS

    def on_cleanup(self, state: State) -> TransitionCallbackReturn:
        """inactive → unconfigured: 모델과 발행자 해제."""
        self.release()
        self.set_lc('unconfigured')
        return TransitionCallbackReturn.SUCCESS

    def on_shutdown(self, state: State) -> TransitionCallbackReturn:
        self.active = False
        self.wake()
        self.close_io()
        self.release()
        self.set_lc('finalized')
        return TransitionCallbackReturn.SUCCESS

    def wake(self):
        """영상을 기다리는 추정 스레드를 깨움."""
        for cam in self.cameras.values():
            cam.enough.set()

    def set_lc(self, state):
        self.lc_state = state
        self.state_pub.publish(String(data=state))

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
        self.R_base_mount = None            # base_frame ← calib_frame 회전 (처음 쓸 때 TF 로)
        self.tf_buffer = Buffer()
        # TF 는 전용 노드+스레드로 받음 (추정 중에도 계속 갱신되도록)
        self.tf_node = rclpy.create_node('box_pose_tf', use_global_arguments=False)
        self.tf_listener = TransformListener(self.tf_buffer, self.tf_node, spin_thread=True)
        self.io = []
        det_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE)
        for cam in self.cameras.values():
            cam.k, cam.last_rx, cam.last_det_rx = None, -1e9, -1e9
            cam.clear()
            self.io.append(self.create_subscription(
                CameraInfo, cam.info_topic, lambda msg, c=cam: self.on_info(c, msg), self.qos,
                callback_group=self.sensor_group))
            # 검출 노드 결과 (구독하면 검출 노드가 이 카메라 검출을 돌림)
            base = f'{self.detector_ns}/{cam.name}'
            self.io.append(self.create_subscription(
                String, f'{base}/detections', lambda msg, c=cam: self.on_det_json(c, msg),
                det_qos, callback_group=self.sensor_group))
            self.io.append(self.create_subscription(
                Image, f'{base}/mask', lambda msg, c=cam: self.on_det_mask(c, msg), det_qos,
                callback_group=self.sensor_group))
            cam.subs = [message_filters.Subscriber(self, Image, t, qos_profile=self.qos,
                                                   callback_group=self.sensor_group)
                        for t in (cam.color_topic, cam.depth_topic)]
            cam.sync = message_filters.ApproximateTimeSynchronizer(cam.subs, queue_size=5,
                                                                   slop=0.03)
            cam.sync.registerCallback(lambda c, d, cam=cam: self.on_images(cam, c, d))
        if self.auto_period > 0:
            self.io.append(self.create_timer(self.auto_period, self.auto_run,
                                             callback_group=self.work_group))
        self.io.append(self.create_timer(0.5, self.repeat_top, callback_group=self.debug_group))
        if self.debug_period > 0:
            self.io.append(self.create_timer(self.debug_period, self.live_debug,
                                             callback_group=self.debug_group))

    def close_io(self):
        for x in self.io:
            if hasattr(x, 'cancel'):            # 타이머
                self.destroy_timer(x)
            else:
                self.destroy_subscription(x)
        for cam in self.cameras.values():
            for s in cam.subs:
                self.destroy_subscription(s.sub)
            cam.subs, cam.sync = [], None
            cam.clear()
        self.io = []
        if self.tf_listener is not None:
            self.tf_listener.executor.shutdown()
            self.tf_node.destroy_node()
            self.tf_listener = self.tf_node = None

    def release(self):
        for pub in self.pubs:
            self.destroy_publisher(pub)
        self.pubs = []
        for cam in self.cameras.values():
            cam.debug_pub = None
        self.last = None

    def inactive_message(self):
        need = 'configure → activate' if self.lc_state == 'unconfigured' else 'activate'
        return f'비활성 ({self.lc_state}): {need} 한 뒤 호출'

    def on_info(self, cam, msg):
        cam.k = (msg.k[0], msg.k[4], msg.k[2], msg.k[5])

    def on_images(self, cam, color_msg, depth_msg):
        key = stamp_key(color_msg.header.stamp.sec, color_msg.header.stamp.nanosec)
        with self.lock:
            cam.last_rx = time.monotonic()
            cam.recent[key] = (color_msg, depth_msg)
            trim(cam.recent)
            if cam.collecting == 'raw':
                self.add_frame(cam, (color_msg, depth_msg))
            found = cam.pending.pop(key, None)      # 검출 결과가 영상보다 먼저 온 경우
            if found is not None:
                self.deliver(cam, (color_msg, depth_msg), *found)

    def on_det_json(self, cam, msg):
        """검출 노드 JSON. 검출이 없으면 바로, 있으면 같은 stamp 의 마스크와 짝지음."""
        try:
            meta = json.loads(msg.data)
            key = stamp_key(meta['sec'], meta['nanosec'])
        except (ValueError, KeyError) as e:
            self.get_logger().warning(f'{cam.name}: 검출 결과를 읽을 수 없음: {e}',
                                      throttle_duration_sec=10.0)
            return
        with self.lock:
            if not meta.get('mask'):
                self.complete(cam, key, meta, None)
            elif key in cam.masks:
                self.complete(cam, key, meta, cam.masks.pop(key))
            else:
                cam.metas[key] = meta
                trim(cam.metas)

    def on_det_mask(self, cam, msg):
        key = stamp_key(msg.header.stamp.sec, msg.header.stamp.nanosec)
        label = mono8_to_array(msg).copy()
        with self.lock:
            meta = cam.metas.pop(key, None)
            if meta is not None:
                self.complete(cam, key, meta, label)
            else:
                cam.masks[key] = label
                trim(cam.masks)

    def complete(self, cam, key, meta, label):
        """검출 결과 한 장이 다 옴 → 같은 stamp 의 컬러·깊이와 짝지음 (self.lock 안에서)."""
        try:
            dets = decode(meta, label)
        except ValueError as e:
            self.get_logger().warning(f'{cam.name}: {e}', throttle_duration_sec=10.0)
            return
        self.class_names.update(names_of(meta))
        frame = cam.recent.get(key)
        if frame is None:                           # 컬러·깊이가 아직 (또는 깊이가 꺼져 있음)
            cam.pending[key] = (dets, meta)
            trim(cam.pending)
            return
        self.deliver(cam, frame, dets, meta)

    def deliver(self, cam, frame, dets, meta):
        cam.last_det_rx = time.monotonic()
        cam.latest_det = (frame, dets)
        if cam.collecting == 'det':
            self.add_frame(cam, (frame, dets))

    def add_frame(self, cam, item):
        cam.frames.append(item)
        if len(cam.frames) >= self.n_frames:
            cam.collecting = None
            cam.enough.set()

    def on_estimate(self, request, response, names=None):
        with self.request():
            response.success, response.message = self.run(names)
        return response

    def request(self):
        """추정 서비스 요청 표시 (with). 표시된 동안 자동 추정 타이머는 쉼."""
        node = self

        class _Pending:
            def __enter__(self):
                with node.lock:
                    node.requests += 1

            def __exit__(self, *exc):
                with node.lock:
                    node.requests -= 1
        return _Pending()

    def auto_run(self):
        """auto_period 타이머: 서비스 요청이 기다리고 있으면 건너뜀 (요청이 먼저)."""
        if self.requests:
            return
        self.run()

    def repeat_top(self):
        msg, left = self.top_repeat
        if msg is None or left <= 0 or not self.pubs:
            return
        self.top_repeat[1] = left - 1
        self.top_debug_pub.publish(msg)

    def on_get_pose(self, request, response):
        """최근(refresh 면 새로 추정한) 결과에서 class_name 상자를 골라 응답."""
        response.header.frame_id = self.base_frame
        if not self.active:
            response.success = False
            response.message = self.inactive_message()
            return response
        if request.refresh:
            before = self.last
            with self.request():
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
            why = [t for n, t in self.last_rejected.items() if request.class_name in ('', n)]
            if why:
                response.message += f' (크기가 안 맞아 뺌: {"; ".join(why)})'
        else:
            b = response.box
            response.success = b.ok
            response.message = (f'{b.class_name} x={b.x:+.3f} y={b.y:+.3f} '
                                f'th={np.rad2deg(b.th):+.1f}deg [{picked[0].camera}]'
                                + ('' if b.ok else f' NG: {b.reason}')
                                + ('' if picked[0].size_known else ' (잘려 보여 크기 확인 못 함)'))
        return response

    def collect(self, timeout=5.0, alive=2.0, names=None, mode='det'):
        """
        요청 이후에 들어온 프레임 n_frames 장, 카메라별 {이름: [...]}.

        mode='det': [((컬러, 깊이), 검출), ...] 검출 노드 결과와 짝지은 프레임 (상자 추정).
        mode='raw': [(컬러, 깊이), ...] 영상만 (estimate_top, YOLO 안 씀).
        최근 alive 초 안에 그런 프레임이 들어온 카메라만 기다림 (꺼진 카메라 때문에 timeout 만큼 늦지 않게).
        그런 카메라가 하나도 없으면 전부 기다림 (막 켜진 경우). names: 이 카메라들만 (None = 전부).
        """
        now = time.monotonic()
        pool = [c for c in self.cameras.values() if names is None or c.name in names]

        def seen(c):
            return c.last_det_rx if mode == 'det' else c.last_rx
        cams = [c for c in pool if now - seen(c) < alive]
        if cams:
            for c in pool:
                if c in cams:
                    continue
                if now - c.last_rx >= alive:
                    why = (f'영상 없음 ({c.color_topic} + {c.depth_topic}, '
                           f'깊이가 켜졌는지 확인)')
                else:
                    why = (f'검출 결과 없음 ({self.detector_ns}/{c.name}/detections: '
                           f'box_detector_node 가 active 이고 {c.name} 이 켜졌는지 확인)')
                self.get_logger().warning(f'{c.name}: {alive:.0f}s 동안 {why} → 건너뜀',
                                          throttle_duration_sec=30.0)
        cams = cams or pool
        with self.lock:
            for cam in cams:
                cam.frames, cam.collecting = [], mode
                cam.enough.clear()
        deadline = now + timeout
        for cam in cams:
            cam.enough.wait(max(0.0, deadline - time.monotonic()))
        with self.lock:
            out = {}
            for cam in cams:
                cam.collecting = None
                out[cam.name] = list(cam.frames)
            return out

    def lookup(self, cam, header):
        """
        base ← 컬러 렌즈 4x4 (영상 frame_id 또는 optical_frame 의 TF + camera_offset + 장착 보정).

        장착 보정(lane_nav)은 헤드 카메라만. 손목 카메라는 팔 관절 TF(/joint_states)가 있어야 함.
        """
        tf = self.tf_buffer.lookup_transform(
            self.base_frame, cam.optical_frame or header.frame_id, Time.from_msg(header.stamp),
            timeout=Duration(seconds=0.2))
        T = tf_to_matrix(tf)
        if not cam.use_calib or self.calib is None or self.tf_calib:
            return no_correction(T, cam.camera_offset)
        if self.R_base_mount is None:       # 고정 관계 (base_link ← base_front 는 yaw 180°)
            mount = self.tf_buffer.lookup_transform(
                self.base_frame, self.calib_frame, Time(), timeout=Duration(seconds=0.2))
            self.R_base_mount = tf_to_matrix(mount)[:3, :3]
        return self.calib.apply(T, cam.camera_offset, self.R_base_mount)

    def lookup_map(self, stamp):
        """map ← base 4x4. 위치추정이 없으면 None."""
        for t in (Time.from_msg(stamp), Time()):    # 영상 시각의 TF 가 아직이면 최신 값
            try:
                return tf_to_matrix(self.tf_buffer.lookup_transform(
                    self.map_frame, self.base_frame, t))
            except TransformException:
                continue
        return None

    def run(self, names=None):
        """
        한 번 추정. (성공 여부, JSON 또는 실패 이유). 결과가 나오면 self.last 갱신.

        names: 이 카메라들만 (None = 전부).
        """
        with self.run_lock:
            if not self.active:
                return False, self.inactive_message()
            return self._run(names)

    def _run(self, names=None):
        start = time.monotonic()
        if self.calib is not None and self.calib.refresh():   # check_camera_pose 가 새로 저장
            self.get_logger().info(f'카메라 장착 보정 다시 읽음: {self.calib.describe()}')
        collected = self.collect(names=names)
        if not self.active:
            return self.fail('추정 중에 비활성으로 바뀜')
        found, errors, shown = [], [], []   # shown: 카메라별 마지막 (프레임, T, k, 검출)
        n_used, stamp = 0, None
        used = {}                           # 카메라별 추정에 쓴 프레임 수
        seeds = {}                          # 앞 카메라(헤드)의 ok 결과 → 다음 카메라의 추가 시작점
        rejected = []                       # 크기가 안 맞아 뺀 검출 (카메라, class_id, 점수, SizeResult)
        floor_log = {}                      # 카메라별 마지막 프레임의 바닥 보정 (FloorFix)
        for name, frames in collected.items():
            cam = self.cameras[name]
            if not frames or cam.k is None:
                errors.append(f'{name}: 영상·검출 결과 또는 camera_info 가 안 들어옴 '
                              f'(box_detector_node active 인지)')
                continue
            results, bad = [], []
            for (color_msg, depth_msg), dets in frames:
                try:
                    T = self.lookup(cam, color_msg.header)
                    depth = depth_to_array(depth_msg)
                except (TransformException, ValueError) as e:
                    errors.append(f'{name}: {e}')
                    continue
                if depth.shape != (color_msg.height, color_msg.width):
                    errors.append(f'{name}: depth 크기가 컬러와 다름: align_depth 확인')
                    continue
                if any(m.shape != depth.shape for _, _, m in dets):
                    errors.append(f'{name}: 검출 마스크 크기가 깊이와 다름')
                    continue
                if cam.floor_correct:
                    T, fix = floor_correction(
                        depth, cam.k, T, self.fit_params.floor_z, [m for _, _, m in dets],
                        self.floor_params, self.cloud_params.depth_scale,
                        self.cloud_params.max_range)
                    floor_log[name] = fix
                results.append(estimate_frame(dets, depth, cam.k, T, self.specs,
                                              self.cloud_params, self.fit_params,
                                              self.get_logger().info, cam.top_cut, name,
                                              seeds, self.size_checked, bad))
                last = ((color_msg, depth_msg), T, cam.k, dets)
            rejected += [(name, *r) for r in bad]
            if not results:
                continue
            merged = merge_frames(results, self.fit_params)
            found += merged
            for class_id, betas in seeds_from(merged).items():
                seeds.setdefault(class_id, []).extend(betas)
            n_used += len(results)
            used[name] = len(results)
            shown.append((cam, *last))
            t = last[0][0].header.stamp
            if stamp is None or (t.sec, t.nanosec) > (stamp.sec, stamp.nanosec):
                stamp = t
        if not shown:
            return self.fail('; '.join(errors) or '영상·검출 결과 또는 camera_info 가 안 들어옴')
        for e in errors:
            self.get_logger().warning(e)
        for name, fix in floor_log.items():
            self.get_logger().info(f'{name}: {fix.describe()}')
        reject_text = self.describe_rejected(rejected)
        if reject_text:
            self.get_logger().warning(f'크기가 안 맞아 뺀 검출: {reject_text}')
        found, dropped = drop_rejected(found, rejected, used)
        for box, by, why in dropped:
            self.get_logger().warning(f'{box.spec.name} ({box.camera}): 잘려 보여 크기를 모르는데 '
                                      f'{by} 가 같은 자리를 크기로 거름 ({why}) → 버림')
        boxes = merge_cameras(found, self.camera_names)    # cameras 순서 = 우선순위
        for box in boxes:
            if not box.ok:
                self.get_logger().warning(f'{box.spec.name} ({box.camera}): {box.reason}')
            elif not box.size_known:
                self.get_logger().warning(f'{box.spec.name} ({box.camera}): 화면 끝에서 잘려 크기 확인 못 함')
        self.last = (stamp, boxes, n_used)
        self.last_rejected = {self.specs[c].name: self.describe_rejected(
            [r for r in rejected if r[1] == c]) for c in {r[1] for r in rejected}}
        spots = rejected_spots(rejected, used)
        T_map = self.lookup_map(stamp)

        def on_map(xy):
            if T_map is None:
                return None
            p = transform(np.array([[xy[0], xy[1], self.fit_params.floor_z]]), T_map)[0]
            return [round(float(p[0]), 4), round(float(p[1]), 4)]
        data = {
            'frame_id': self.base_frame,
            'stamp': stamp.sec + stamp.nanosec * 1e-9,
            'n_frames': n_used,
            'cameras': [cam.name for cam, *_ in shown],
            'floor': {name: {'ok': fix.ok, 'tilt_deg': round(fix.tilt_deg, 2),
                             'dz': round(fix.dz, 4), 'reason': fix.reason}
                      for name, fix in floor_log.items()},
            'rejected': [{'camera': name, 'class_name': self.specs[class_id].name,
                          'score': round(float(score), 3), 'width': round(s.width, 3),
                          'height': round(s.height, 3), 'reason': s.reason}
                         for name, class_id, score, s in rejected],
            # 프레임 절반 이상에서 크기가 다르다고 거른 자리 (미션이 이 자리의 물체를 후보에서 뺌)
            'rejected_spots': [{'camera': s['camera'], 'class_name': self.specs[s['class_id']].name,
                                'xy': [round(float(v), 4) for v in s['xy']],
                                'xy_map': on_map(s['xy']), 'count': s['count'],
                                'width': round(s['width'], 3), 'top': round(s['top'], 3),
                                'reason': s['reason']} for s in spots],
            'boxes': [{**b.to_dict(self.fit_params.floor_z, self.fit_params.sym90_tol),
                       'xy_map': on_map(b.beta[:2])} for b in boxes],
        }
        text = json.dumps(data)
        self.result_pub.publish(String(data=text))
        if self.publish_markers:
            self.marker_pub.publish(self.markers(boxes, stamp))
        for cam, frame, T, k, dets in shown:
            self.publish_debug(cam, boxes, frame, T, dets)
        self.publish_cloud([(frame, T, k) for _, frame, T, k, _ in shown], stamp)
        summary = ', '.join(
            f'{b.spec.name}[{b.camera}] x={b.beta[0]:+.3f} y={b.beta[1]:+.3f} '
            f'th={np.rad2deg(b.beta[2]):+.1f} {"ok" if b.ok else "NG"}' for b in boxes)
        self.get_logger().info(f'{summary or "상자 없음"} ({time.monotonic() - start:.1f}s)')
        return bool(boxes) and all(b.ok for b in boxes), text

    def on_estimate_top(self, request, response):
        with self.request():
            response.success, response.message = self.run_top()
        return response

    def run_top(self):
        """위에서 내려다본 victim box 한 번 추정. (성공 여부, JSON 또는 실패 이유)."""
        with self.run_lock:
            if not self.active:
                return False, self.inactive_message()
            return self._run_top()

    def _run_top(self):
        start = time.monotonic()
        cam = self.cameras.get(self.top_camera)
        if cam is None:
            return self.fail(f'top_camera {self.top_camera} 가 cameras 에 없음')
        spec = self.specs.get(self.top_box)
        if spec is None:
            return self.fail(f'box{self.top_box}_size 가 없음 (top_box)')
        frames = self.collect(names=[cam.name], mode='raw').get(cam.name, [])
        if not self.active:
            return self.fail('추정 중에 비활성으로 바뀜')
        if not frames or cam.k is None:
            return self.fail(f'{cam.name}: 영상 또는 camera_info 가 안 들어옴 '
                             f'({cam.color_topic} + depth)')
        results, errors, last = [], [], None
        cp = self.cloud_params
        for color_msg, depth_msg in frames:
            try:
                T = self.lookup(cam, color_msg.header)
                depth = depth_to_array(depth_msg)
            except (TransformException, ValueError) as e:
                errors.append(str(e))
                continue
            res = estimate_top(depth, cam.k, T, spec, self.fit_params, self.top_params,
                               cp.depth_scale, cp.z_floor, cp.max_points)
            if res is None:
                errors.append('상자 점이 모자람 (너무 멀거나 깊이 없음)')
                continue
            results.append(res)
            last = (color_msg, depth_msg)
        if not results:
            return self.fail(f'top: {"; ".join(errors) or "결과 없음"}')
        tspec = top_spec(spec, self.top_params)
        merged = merge_frames([[Box(self.top_box, tspec, 1.0, r.beta, r.rms, r.n_points, r.ok,
                                    r.reason, r.points, f'{cam.name} top')] for r in results],
                              self.fit_params)
        box = max(merged, key=lambda b: (b.ok, b.n_points))
        r = results[-1]
        floor_z = self.fit_params.floor_z
        tcp_base = aim = None
        try:            # 그리퍼 ← 카메라: URDF 고정 관계 (팔 관절 오차와 상관없음)
            tf = self.tf_buffer.lookup_transform(
                self.top_gripper_frame, cam.optical_frame or last[0].header.frame_id, Time(),
                timeout=Duration(seconds=0.2))
            T_grip_cam = no_correction(tf_to_matrix(tf), cam.camera_offset)
            off, yaw = gripper_offset(box.beta, tspec, floor_z, r.T, T_grip_cam,
                                      self.top_tcp_offset)
            # TCP 를 base 로 (바닥 보정한 카메라를 거쳐서: 마커의 화살표가 실제 보이는 관계와 같게)
            tcp_base = transform(np.array([self.top_tcp_offset]),
                                 r.T @ np.linalg.inv(T_grip_cam))[0]
            aim = approach_hit(r.T, T_grip_cam, self.top_tcp_offset, floor_z + tspec.H)
            grip = {'frame': self.top_gripper_frame, 'tcp_offset': self.top_tcp_offset,
                    'dx': round(float(off[0]), 4), 'dy': round(float(off[1]), 4),
                    'dz': round(float(off[2]), 4), 'yaw': round(yaw, 4)}
        except TransformException as e:
            grip = None
            errors.append(f'그리퍼 TF 없음: {e}')
        for e in errors:
            self.get_logger().warning(f'top: {e}')
        stamp = last[0].header.stamp
        data = {
            'frame_id': self.base_frame,
            'stamp': stamp.sec + stamp.nanosec * 1e-9,
            'n_frames': len(results), 'camera': cam.name,
            'ok': bool(box.ok), 'reason': box.reason,
            'x': float(box.beta[0]), 'y': float(box.beta[1]), 'z': floor_z + tspec.H / 2,
            'theta': float(box.beta[2]),
            'corners': corners(box.beta, tspec, floor_z).round(4).tolist(),
            'rms': float(box.rms), 'n_points': int(box.n_points),
            'height_above_top': round(float(r.T[2, 3] - floor_z - tspec.H), 4),
            'gripper': grip,
            'floor': {'ok': r.fix.ok, 'tilt_deg': round(r.fix.tilt_deg, 2),
                      'dz': round(r.fix.dz, 4), 'reason': r.fix.reason},
        }
        self.last_top = data
        text = json.dumps(data)
        self.top_pub.publish(String(data=text))
        if self.publish_markers:
            self.top_marker_pub.publish(self.top_markers(box, stamp, tcp_base, grip))
        self.publish_debug(cam, [box], last, r.T)
        top_img = self.top_debug_image(last[0], box, r.T, cam.k, aim, grip)
        self.top_debug_pub.publish(top_img)
        self.top_repeat = [top_img, 4]                  # 0.5 초 간격으로 4 번 더
        self.publish_cloud([(last, r.T, cam.k)], stamp)
        g = (f'그리퍼 기준 dx={grip["dx"]:+.3f} dy={grip["dy"]:+.3f} dz={grip["dz"]:+.3f} '
             f'yaw={np.rad2deg(grip["yaw"]):+.1f}deg' if grip else '그리퍼 기준 없음')
        self.get_logger().info(
            f'top: x={box.beta[0]:+.3f} y={box.beta[1]:+.3f} th={np.rad2deg(box.beta[2]):+.1f}, '
            f'{g}, {"ok" if box.ok else "NG " + box.reason}, {r.fix.describe()} '
            f'({time.monotonic() - start:.1f}s)')
        return bool(box.ok) and grip is not None, text

    def describe_rejected(self, rejected):
        """뺀 검출 요약: 카메라·상자별 개수와 마지막 이유."""
        groups = {}
        for name, class_id, _, size in rejected:
            groups.setdefault((name, class_id), []).append(size.reason)
        return ', '.join(f'{self.specs[c].name}[{name}] {len(r)}개 ({r[-1]})'
                         for (name, c), r in groups.items())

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
            label.text = f'{box.spec.name} ({box.camera})' if box.camera else box.spec.name
            label.pose.position.x, label.pose.position.y = map(float, box.beta[:2])
            label.pose.position.z = float(c[:, 2].max() + 0.04)
        return array

    def top_markers(self, box, stamp, tcp_base, grip):
        """~/estimate_top 결과: 상자(markers 와 같은 모양, 주황) + TCP → 윗면 가운데 화살표 + 오프셋 글자."""
        array = self.markers([box], stamp)
        for m in array.markers:
            if m.action == Marker.ADD and m.ns in ('wire', 'corners'):
                m.color.r, m.color.g, m.color.b = (1.0, 0.6, 0.0) if box.ok else (1.0, 0.2, 0.2)
        if tcp_base is None:
            return array
        top = np.array([box.beta[0], box.beta[1], self.fit_params.floor_z + box.spec.H])
        for i, (kind, ns, scale, color, pts) in enumerate((
                (Marker.ARROW, 'tcp_to_box', 0.006, (0.2, 0.8, 1.0), (tcp_base, top)),
                (Marker.SPHERE_LIST, 'tcp', 0.02, (0.2, 0.8, 1.0), (tcp_base,)))):
            m = Marker(ns=ns, id=0, type=kind, action=Marker.ADD)
            m.header.frame_id, m.header.stamp = self.base_frame, stamp
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = scale
            if kind == Marker.ARROW:
                m.scale.y, m.scale.z = 0.012, 0.02     # 몸통 지름, 머리 지름 / 길이
            m.color.r, m.color.g, m.color.b = color
            m.color.a = 1.0
            m.points = [Point(x=float(a), y=float(b), z=float(c)) for a, b, c in pts]
            array.markers.append(m)
        text = Marker(ns='offset', id=0, type=Marker.TEXT_VIEW_FACING, action=Marker.ADD)
        text.header.frame_id, text.header.stamp = self.base_frame, stamp
        text.pose.orientation.w = 1.0
        text.pose.position.x, text.pose.position.y = float(tcp_base[0]), float(tcp_base[1])
        text.pose.position.z = float(tcp_base[2] + 0.06)
        text.scale.z = 0.03
        text.color.r = text.color.g = text.color.b = text.color.a = 1.0
        text.text = (f'TCP dx={grip["dx"] * 100:+.1f} dy={grip["dy"] * 100:+.1f} '
                     f'dz={grip["dz"] * 100:+.1f} cm yaw={np.rad2deg(grip["yaw"]):+.1f}')
        array.markers.append(text)
        return array

    def top_debug_image(self, color_msg, box, T, k, aim, grip):
        """~/top/debug/compressed: 손목 영상 + 상자 + 가운데 + 접근축이 닿는 곳 + 옮길 양 (모니터 CAM_ARM)."""
        lines = [f'TOP {"OK" if box.ok else "NG " + box.reason}']
        if grip is not None:
            lines.append(f'dy {grip["dy"] * 100:+.1f}  dz {grip["dz"] * 100:+.1f} cm  '
                         f'yaw {np.rad2deg(grip["yaw"]):+.1f}')
            lines.append(f'dx {grip["dx"] * 100:+.1f} cm (approach)')
        img = draw_top(color_to_bgr(color_msg), box.beta, box.spec, self.fit_params.floor_z, T,
                       k, aim, lines, box.ok)
        msg = CompressedImage(header=color_msg.header, format='jpeg')
        msg.data = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        return msg

    def draw_dets(self, img, dets):
        """검출 그림. 추정하는 상자 종류는 초록, 그 밖은 주황."""
        return draw_dets(img, dets, self.class_names, set(self.specs))

    def debug_image(self, cam, color_msg, boxes, T, dets):
        img = self.draw_dets(color_to_bgr(color_msg), dets)
        if T is not None and cam.k is not None:
            for box in boxes:
                draw_wireframe(img, corners(box.beta, box.spec, self.fit_params.floor_z), T,
                               cam.k, (0, 255, 0) if box.ok else (0, 0, 255))
        return to_jpeg_msg(CompressedImage, color_msg.header, img)

    def publish_debug(self, cam, boxes, frame, T, dets=()):
        if cam.debug_pub.get_subscription_count() == 0:
            return
        cam.debug_pub.publish(self.debug_image(cam, frame[0], boxes, T, dets))

    def live_debug(self):
        """
        active 이고 디버그 영상 구독자가 있는 카메라마다 최신 검출 결과(검출 노드)를 그려 냄 (추정 중엔 쉼).

        검출 결과가 안 오면(검출 노드가 꺼짐) 영상만 + 최근 상자 와이어프레임.
        """
        if not self.active or not self.pubs:
            return
        cams = [c for c in self.cameras.values()
                if c.debug_pub is not None and c.debug_pub.get_subscription_count() > 0]
        if not cams:
            return
        if not self.run_lock.acquire(blocking=False):     # 추정 중 (그쪽이 디버그 영상을 냄)
            return
        try:
            for cam in cams:
                with self.lock:
                    latest, cam.latest_det = cam.latest_det, None
                    if latest is None and cam.recent and time.monotonic() - cam.last_det_rx > 2:
                        latest = (next(reversed(cam.recent.values())), [])
                if latest is None:
                    continue
                (color_msg, _), dets = latest
                boxes = self.last[1] if self.last is not None else []
                T = None
                if boxes:
                    try:
                        T = self.lookup(cam, color_msg.header)
                    except TransformException:
                        pass
                cam.debug_pub.publish(self.debug_image(cam, color_msg, boxes, T, dets))
        finally:
            self.run_lock.release()

    def cloud_points(self, frame, T, k):
        """프레임 하나의 컬러 점 (base 좌표 N×3, rgb uint32). cloud_stride 픽셀 간격, max_range 안."""
        color_msg, depth_msg = frame
        depth = depth_to_array(depth_msg)
        img = color_to_bgr(color_msg)
        st = self.cloud_stride
        v, u = np.mgrid[0:depth.shape[0]:st, 0:depth.shape[1]:st]
        z = depth[v, u].astype(np.float64) * self.cloud_params.depth_scale
        ok = (z > 0) & (z <= self.cloud_params.max_range)
        u, v, z = u[ok], v[ok], z[ok]
        fx, fy, cx, cy = k
        cam = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], axis=1)
        bgr = img[v, u].astype(np.uint32)
        return cam @ T[:3, :3].T + T[:3, 3], (bgr[:, 2] << 16) | (bgr[:, 1] << 8) | bgr[:, 0]

    def publish_cloud(self, parts, stamp):
        """추정에 쓴 카메라별 마지막 프레임의 컬러 점군을 합쳐 냄 (base_frame). parts: [(프레임, T, k)]."""
        if self.cloud_pub.get_subscription_count() == 0:
            return
        pts, rgb = [], []
        for frame, T, k in parts:
            try:
                p, c = self.cloud_points(frame, T, k)
            except ValueError:
                continue
            pts.append(p)
            rgb.append(c)
        if not pts:
            return
        pts, rgb = np.concatenate(pts), np.concatenate(rgb)
        data = np.empty(len(pts), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                                         ('rgb', '<u4')])
        data['x'], data['y'], data['z'] = pts[:, 0], pts[:, 1], pts[:, 2]
        data['rgb'] = rgb
        msg = PointCloud2(header=Header(frame_id=self.base_frame, stamp=stamp),
                          height=1, width=len(data), is_bigendian=False, point_step=16,
                          row_step=16 * len(data), is_dense=True)
        msg.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                      for i, n in enumerate('xyz')]
        msg.fields.append(PointField(name='rgb', offset=12, datatype=PointField.FLOAT32, count=1))
        msg.data = data.tobytes()
        self.cloud_pub.publish(msg)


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
            node.wake()                 # 영상을 기다리던 작업 스레드를 바로 깨움
        executor.shutdown(timeout_sec=1.0)
        if node is not None and node.tf_listener is not None:
            node.tf_listener.executor.shutdown()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
