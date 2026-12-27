"""lane_grid_node: D435 영상 → 흰 차선 벽 격자 /lane_grid (명세 3장 ①~③, 4장).

  컬러 + 정렬 깊이 (+ camera_info, TF)
    → ① 흰색 / 노란색 마스크 (core.detect)
    → ② 바닥 투영 (core.ground, 식 1~3) → 모양 필터 → odom 좌표 점
    → ③ 관측 점수 / 이동 거리 삭제 / 틈 잇기 (core.lane_grid, 식 4~5)
    → /lane_grid (벽 100, 나머지 0), /lane/known, /lane/finish (노란 선 확정 뒤)

노란 선 너머 가상 벽 (finish_walls): 노란 선이 확정되면 선 양끝에서 진행 방향으로 finish_wall_len 만큼
  벽을 /lane_grid 에 겹쳐 발행한다 (흰 선 연장). 정지 위치가 선 너머라 선 너머가 넓은 바닥이면
  lane_path_node 가 새는 것(leak)으로 멈추거나 목표가 옆으로 빠지기 때문. 격자 점수에는 넣지 않고
  매 프레임 지금 선 추정으로 다시 그린다 (선 추정이 다듬어져도 옛 벽이 남지 않게).

카메라 자세: realsense 의 frame_id 는 luco URDF 와 이어져 있지 않다 (box_pose 와 같은 상황).
  → URDF 의 optical_frame(head_camera_optical_frame) TF 를 쓰고, 거기서 컬러 렌즈까지 camera_offset 을 더한다.
  TF 는 영상 stamp 시각으로 조회한다 (최신 TF 를 쓰면 회전 중에 벽이 밀림).

서비스
  ~/reset        (std_srvs/Trigger) 격자 비우기
  ~/start_walls  (std_srvs/Trigger) 지금 자세에서 출발 가상 벽(ㄷ자, 명세 7.4) 그리기

실시간 파라미터: 검출 값(DETECT_LIVE: HSV, top-hat, 면적 / 굵기 필터)은 실행 중에 바꾸면 다음 프레임부터 적용.
  ros2 param set /lane_grid_node white_v_min 200   (또는 rqt_reconfigure). yaml 에는 저장되지 않음.

라이프사이클 노드: 활성(active)일 때만 영상 / TF 를 구독하고 처리한다 (비활성이면 CPU 거의 0).
  autostart (기본 true) : 켜자마자 configure + activate (혼자 띄우거나 bag 재생할 때).
  lane_stack.launch.py 는 false 로 띄우고 lane_drive 가 출발할 때 활성, 끝나면 비활성으로 바꾼다.
"""
from collections import deque
import dataclasses
import math
import time

import cv2
from geometry_msgs.msg import PoseStamped
import message_filters
from nav_msgs.msg import OccupancyGrid, Path
import numpy as np
from rcl_interfaces.msg import SetParametersResult
import rclpy
from rclpy.duration import Duration
from rclpy.lifecycle import Node, State, TransitionCallbackReturn
from rclpy.qos import DurabilityPolicy, qos_profile_sensor_data, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener

from .calib_urdf import APPLIED_TOPIC, parse_applied
from .core import detect, finish, ground
from .core.lane_grid import GridParams, LaneGrid
from .ros_util import (corrected_camera, image_to_numpy, planar_pose, transform_to_matrix,
                       yaw_to_quat)


# 실행 중에 바꿀 수 있는 검출 파라미터 (이름 = DetectParams 필드 이름)
DETECT_LIVE = ('roi_top_ratio', 'white_s_max', 'white_v_min', 'yellow_h', 'yellow_s_min',
               'yellow_v_min', 'local_contrast', 'local_win', 'tophat_win', 'tophat_min',
               'tophat_v_min', 'median_px', 'tophat_scale', 'min_px_area', 'max_line_width',
               'min_blob_area', 'floor_ratio', 'floor_ratio_long', 'short_len')


class LaneGridNode(Node):
    def __init__(self):
        super().__init__('lane_grid_node')
        p = self.declare_parameter
        # 토픽 / 프레임
        self.color_topic = p('color_topic', '/head/camera/color/image_raw').value
        self.depth_topic = p('depth_topic',
                             '/head/camera/aligned_depth_to_color/image_raw').value
        self.info_topic = p('info_topic', '/head/camera/color/camera_info').value
        self.odom_frame = p('odom_frame', 'odom').value
        self.base_frame = p('base_frame', 'base_front').value          # x = 카메라 쪽(진행 방향)
        self.optical_frame = p('optical_frame', 'head_camera_optical_frame').value
        # optical_frame → 컬러 렌즈 [오른쪽, 아래, 앞] (m). box_pose 와 같은 값 (CAD + realsense2_description)
        self.camera_offset = np.array(p('camera_offset', [-0.0325, 0.0, -0.0023]).value, float)
        # URDF 카메라 각도 보정 [pitch, roll] (deg). check_camera_pose 가 계산해 준 값
        self.camera_correction = list(p('camera_correction_deg', [0.0, 0.0]).value)
        # pan 축(마운트) 기울기 보정 [base x, base y] (deg). pan 각도에 따라 바뀌는 오차. check_camera_pose 가 계산
        self.mount_correction = list(p('mount_correction_deg', [0.0, 0.0]).value)
        self.use_depth = p('use_depth', True).value
        self.depth_scale = p('depth_scale', 0.001).value
        self.sync_slop = p('sync_slop', 0.03).value
        self.tf_timeout = p('tf_timeout', 0.05).value
        self.rate = p('rate', 10.0).value
        self.sensor_timeout = p('sensor_timeout', 0.5).value
        # 검출 (명세 5장) — D435 영상으로 다시 잴 것 (hsv_probe)
        self.dp = detect.DetectParams(
            roi_top_ratio=p('roi_top_ratio', 0.0).value,
            white_s_max=p('white_s_max', 60).value,
            white_v_min=p('white_v_min', 220).value,
            yellow_h=tuple(p('yellow_h', [20, 35]).value),
            yellow_s_min=p('yellow_s_min', 80).value,
            yellow_v_min=p('yellow_v_min', 80).value,
            local_contrast=p('local_contrast', 0).value,
            local_win=p('local_win', 31).value,
            tophat_win=p('tophat_win', 0).value,
            tophat_min=p('tophat_min', 30).value,
            tophat_v_min=p('tophat_v_min', 140).value,
            median_px=p('median_px', 5).value,
            tophat_scale=p('tophat_scale', 0.5).value,
            min_px_area=p('min_px_area', 0).value,
            max_line_width=p('max_line_width', 0.05).value,
            min_blob_area=p('min_blob_area', 0.002).value,
            floor_ratio=p('floor_ratio', 0.0).value,
            floor_ratio_long=p('floor_ratio_long', 1.2).value,
            short_len=p('short_len', 0.32).value)
        self.stride = p('pixel_stride', 2).value       # 마스크 픽셀 솎기 (계산량)
        # 투영 (명세 6장)
        self.z_floor = p('z_floor', 0.0).value          # base_front 는 바닥 높이 (base_footprint 기준)
        self.d_min = p('d_min', 0.3).value
        self.d_max = p('d_max', 2.0).value
        self.h_tol0 = p('h_tol0', 0.03).value
        self.h_tol1 = p('h_tol1', 0.01).value
        self.vis_margin = p('vis_margin', 10).value
        self.vis_depth_tol = p('vis_depth_tol', 0.05).value
        self.vis_depth_far = p('vis_depth_far', 0.25).value
        # 격자 (명세 7장)
        self.gp = GridParams(
            size=p('size', 3.0).value, resolution=p('resolution', 0.02).value,
            a_hit=p('a_hit', 2.0).value, a_miss=p('a_miss', 1.0).value,
            s_max=p('s_max', 10.0).value, s_on=p('s_on', 4.0).value, s_off=p('s_off', 1.0).value,
            keep_dist=p('keep_dist', 2.5).value, k_rot=p('k_rot', 0.0).value,
            gap_close=p('gap_close', 0.10).value, known_min=p('known_min', 2).value,
            min_wall_cells=p('min_wall_cells', 0).value)
        # 출발 가상 벽 (7.4)
        self.start_side_y = p('start_side_y', 0.31).value
        self.start_rear = p('start_rear', 0.31).value        # 회전 중심 → 몸체 뒤끝
        self.start_rear_gap = p('start_rear_gap', 0.05).value
        self.start_side_front = p('start_side_front', 0.6).value
        # 노란 선 (9장)
        self.fd = finish.FinishDetector(finish.FinishParams(
            min_len=p('finish_min_len', 0.40).value,
            min_angle_deg=p('finish_min_angle', 60.0).value,
            confirm_frames=p('finish_frames', 5).value))
        # 노란 선 너머 가상 벽 (위 docstring)
        self.finish_walls = p('finish_walls', True).value
        self.finish_wall_len = p('finish_wall_len', 1.0).value        # 선에서 앞으로 (m)
        self.finish_wall_back = p('finish_wall_back', 0.10).value     # 선에서 뒤로 (흰 선 끝과 이어지게)
        self.finish_wall_margin = p('finish_wall_margin', 0.0).value  # 선 끝에서 바깥으로 (음수 = 안쪽)
        self.finish_nv = None           # 노란 선 법선 (로봇 → 선). 처음 정한 부호를 유지
        self.debug_quality = p('debug_jpeg_quality', 70).value
        # 정면 장애물 (4-2): 헤드 깊이에서 바닥보다 높은 점 → /lane/obstacles (PointCloud2, base_frame).
        # 라이다는 카메라 쪽 약 60° 가 팔에 가려 정면을 못 봄. 지역 지도 / collision_monitor 가 씀
        self.obst_enable = p('obstacle_enable', True).value
        self.obst_stride = p('obstacle_stride', 6).value              # 픽셀 솎기
        self.obst_h_min = p('obstacle_h_min', 0.06).value             # 바닥 위 (m), 거리² 비례로 더함
        self.obst_h_k = p('obstacle_h_k', 0.02).value                 # h_min + k·dist² (깊이 오차)
        self.obst_h_max = p('obstacle_h_max', 0.7).value
        self.obst_range = p('obstacle_range', 2.0).value
        # 로봇 몸체 상자 (base_frame, +x 카메라 쪽) 안 점은 버림: 카메라에 자기 몸이 보일 수 있음
        self.obst_body = list(p('obstacle_body_box', [-0.36, 0.42, -0.28, 0.28]).value)

        self.grid = LaneGrid(self.gp)
        self.K = None
        self.D = None
        self.info_size = None
        self.last_pose = None           # (x, y, yaw) odom
        self.last_frame_t = None
        self.last_proc = 0.0
        self.pending = deque(maxlen=30)     # (color, depth) 대기열 (약 2초)
        self.tf_lag = 0.0                   # 최신 영상 시각 − TF 최신 시각 (s)
        self.img_age = 0.0                  # 처리할 때 영상이 얼마나 지났나 (s, 시계 차이 포함)
        self.recv_age = deque(maxlen=50)    # 도착 순간 (지금 − 영상 시각). 음수 = 카메라 시계가 앞섬
        self.tf_age = 0.0                   # 지금 − TF 최신 시각
        self.path_yaw = None
        self.path_t = 0.0
        self.frames = 0
        self.ms = []

        self.tf_buf = Buffer(cache_time=Duration(seconds=10.0))
        self.tf_listener = None
        # realsense 는 reliable 로 발행. best effort 로 받으면 큰 영상이 DDS 에서 잘 안 넘어옴 (box_pose 와 같게)
        self.qos = (QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE)
                    if p('qos_reliable', True).value else qos_profile_sensor_data)
        self.io = []                        # 활성일 때만 있는 구독 / 타이머 (open_io / close_io)
        self._subs = []

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.grid_pub = self.create_publisher(OccupancyGrid, '/lane_grid', latched)
        self.known_pub = self.create_publisher(OccupancyGrid, '/lane/known', latched)
        self.finish_pub = self.create_publisher(PoseStamped, '/lane/finish', 1)
        self.status_pub = self.create_publisher(String, '/lane/grid_status', 1)
        self.debug_pub = self.create_publisher(CompressedImage, '/lane/debug/image/compressed', 1)
        self.obst_pub = self.create_publisher(PointCloud2, '/lane/obstacles', 2) \
            if self.obst_enable else None
        self.create_service(Trigger, '~/reset', self.on_reset)
        self.create_service(Trigger, '~/start_walls', self.on_start_walls)
        # camera_calib_tf 가 보정을 TF 에 넣었으면 자체 보정은 0 (이중 보정 방지)
        self.tf_calib = False
        self.create_subscription(String, APPLIED_TOPIC, self.on_calib_applied, latched)
        # 선언이 끝난 뒤 등록 (선언할 때는 불리지 않게)
        self.add_on_set_parameters_callback(self.on_params)
        if p('autostart', True).value:
            self.trigger_configure()
            self.trigger_activate()
        else:
            self.get_logger().info('비활성으로 대기 (lane_drive 가 출발할 때 활성)')

    def on_params(self, params):
        """검출 파라미터를 실행 중에 바꿈 (DETECT_LIVE). 나머지 이름은 그대로 통과 (재시작해야 적용)."""
        ch = {q.name: q.value for q in params if q.name in DETECT_LIVE}
        if not ch:
            return SetParametersResult(successful=True)
        if 'yellow_h' in ch:
            v = list(ch['yellow_h'])
            if len(v) != 2 or v[0] > v[1]:
                return SetParametersResult(successful=False, reason='yellow_h 는 [lo, hi] (lo ≤ hi)')
            ch['yellow_h'] = (int(v[0]), int(v[1]))
        bad = [k for k, v in ch.items() if k != 'yellow_h' and v < 0]
        if bad:
            return SetParametersResult(successful=False, reason=f'음수 안 됨: {bad}')
        if 'tophat_scale' in ch and not 0.0 < ch['tophat_scale'] <= 1.0:
            return SetParametersResult(successful=False, reason='tophat_scale 은 0 초과 1 이하')
        self.dp = dataclasses.replace(self.dp, **ch)    # 통째로 바꿈 (process 는 프레임 시작 때 한 번 읽음)
        self.get_logger().info('검출 파라미터 바꿈: ' + ', '.join(f'{k}={v}' for k, v in ch.items()))
        return SetParametersResult(successful=True)

    def on_calib_applied(self, msg):
        a = parse_applied(msg.data)
        tf_calib = bool(a and a['enabled'])
        if tf_calib != self.tf_calib:
            self.get_logger().info(
                f'카메라 보정: TF 에 들어감 {a["camera_correction_deg"]} / '
                f'{a["mount_correction_deg"]} → 자체 보정 안 함' if tf_calib else
                f'카메라 보정: 자체 보정 {self.camera_correction} / {self.mount_correction}')
        self.tf_calib = tf_calib

    # ---------------- 라이프사이클 ----------------
    def on_configure(self, state: State) -> TransitionCallbackReturn:
        return TransitionCallbackReturn.SUCCESS

    def on_activate(self, state: State) -> TransitionCallbackReturn:
        self.open_io()
        self.get_logger().info(
            f'활성: 구독 {self.color_topic}' + (f' + {self.depth_topic}' if self.use_depth else '')
            + f', TF {self.odom_frame} ← {self.base_frame} / {self.optical_frame}')
        return TransitionCallbackReturn.SUCCESS

    def on_deactivate(self, state: State) -> TransitionCallbackReturn:
        self.close_io()
        self.get_logger().info('비활성: 영상 / TF 구독 끊음')
        return TransitionCallbackReturn.SUCCESS

    def on_cleanup(self, state: State) -> TransitionCallbackReturn:
        self.close_io()
        self.reset_grid()
        return TransitionCallbackReturn.SUCCESS

    def on_shutdown(self, state: State) -> TransitionCallbackReturn:
        self.close_io()
        return TransitionCallbackReturn.SUCCESS

    def open_io(self):
        if self.io:
            return
        self.tf_buf.clear()
        self.tf_listener = TransformListener(self.tf_buf, self)
        self.pending.clear()
        self.last_frame_t = None
        self.io = [self.create_subscription(CameraInfo, self.info_topic, self.on_info, self.qos),
                   self.create_subscription(Path, '/lane/path', self.on_path, 1),
                   self.create_timer(1.0, self.on_watchdog),
                   self.create_timer(0.02, self.process_pending)]
        subs = [message_filters.Subscriber(self, Image, self.color_topic, qos_profile=self.qos)]
        if self.use_depth:
            subs.append(message_filters.Subscriber(self, Image, self.depth_topic,
                                                   qos_profile=self.qos))
            self.sync = message_filters.ApproximateTimeSynchronizer(subs, 10, self.sync_slop)
            self.sync.registerCallback(self.on_frame)
        else:
            subs[0].registerCallback(lambda c: self.on_frame(c, None))
        self._subs = subs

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
            self.tf_listener.unregister()
            self.tf_listener = None
        self.pending.clear()

    # ---------------- 콜백 ----------------
    def on_info(self, msg):
        self.K = np.array(msg.k, float).reshape(3, 3)
        self.D = np.array(msg.d, float) if len(msg.d) else None
        self.info_size = (msg.width, msg.height)

    def on_path(self, msg):
        if len(msg.poses) > 1:
            a, b = msg.poses[0].pose.position, msg.poses[min(5, len(msg.poses) - 1)].pose.position
            self.path_yaw = math.atan2(b.y - a.y, b.x - a.x)
            self.path_t = time.monotonic()

    def reset_grid(self):
        self.grid = LaneGrid(self.gp)
        self.fd.reset()
        self.finish_nv = None
        self.last_pose = None

    def on_reset(self, req, res):
        self.reset_grid()
        res.success, res.message = True, '격자 비움'
        return res

    def on_start_walls(self, req, res):
        """명세 7.4: 뒤 x = −(rear + gap), |y| ≤ side_y / 양옆 y = ±side_y, x = 뒤 벽 ~ side_front."""
        if self.last_pose is None:
            res.success, res.message = False, '아직 처리한 프레임이 없음 (자세 모름)'
            return res
        xr = -(self.start_rear + self.start_rear_gap)
        sy, sf = self.start_side_y, self.start_side_front
        segs = []
        for x0, y0, x1, y1 in [(xr, -sy, xr, sy), (xr, sy, sf, sy), (xr, -sy, sf, -sy)]:
            a, b = ground.se2_apply(*self.last_pose, [[x0, y0], [x1, y1]])
            segs.append((a[0], a[1], b[0], b[1]))
        self.grid.recenter(*self.last_pose[:2])
        self.grid.add_segments(segs)
        res.success, res.message = True, '출발 가상 벽을 그림'
        return res

    def on_watchdog(self):
        if self.last_frame_t is None:
            self.get_logger().warn('아직 영상이 없음 (토픽 / depth 동기 / camera_info 확인)',
                                   throttle_duration_sec=5.0)
        elif time.monotonic() - self.last_frame_t > self.sensor_timeout:
            self.get_logger().warn(
                f'영상이 {time.monotonic() - self.last_frame_t:.1f}s 동안 안 옴',
                throttle_duration_sec=2.0)

    # ---------------- 한 프레임 ----------------
    def lookup(self, target, source, stamp):
        return transform_to_matrix(self.tf_buf.lookup_transform(
            target, source, stamp, timeout=Duration(seconds=self.tf_timeout)))

    def on_frame(self, color_msg, depth_msg):
        """영상은 대기열에만 넣는다. 처리는 TF 가 그 시각까지 도착한 뒤 (process_pending)."""
        self.last_frame_t = time.monotonic()
        self.pending.append((color_msg, depth_msg))
        # 도착했을 때 영상 시각이 지금보다 얼마나 지났나. 음수면 카메라 시계가 시스템 시계보다 앞섬
        now = self.get_clock().now()
        self.recv_age.append((now - Time.from_msg(color_msg.header.stamp)).nanoseconds * 1e-9)

    def tf_latest(self):
        """odom ← base, odom ← optical 둘 다 있는 가장 최근 TF 시각 (ns). 없으면 None."""
        try:
            a = self.tf_buf.lookup_transform(self.odom_frame, self.base_frame, Time())
            b = self.tf_buf.lookup_transform(self.odom_frame, self.optical_frame, Time())
        except TransformException as e:
            self.get_logger().warn(f'TF 없음: {e}', throttle_duration_sec=2.0)
            return None
        latest = min(Time.from_msg(a.header.stamp).nanoseconds,
                     Time.from_msg(b.header.stamp).nanoseconds)
        # TF 최신 시각이 지금보다 얼마나 지났나 (크면 odom TF 가 늦게 / 드물게 옴)
        self.tf_age = (self.get_clock().now().nanoseconds - latest) * 1e-9
        return latest

    def process_pending(self):
        """TF 가 영상 시각까지 도착한 영상 중 가장 새 것을 처리 (TF 가 영상보다 늦게 와도 멈추지 않음).

        바퀴 odom TF 가 영상보다 늦게 도착하면 영상 시각으로 바로 찾을 수 없다 (미래 시각).
        기다리며 막지 않고, 대기열에서 TF 로 덮인 가장 새 영상을 고른다.
        """
        if not self.pending or time.monotonic() - self.last_proc < 1.0 / self.rate - 0.005:
            return
        if self.K is None:
            self.get_logger().warn('camera_info 대기', throttle_duration_sec=2.0)
            return
        latest = self.tf_latest()
        if latest is None:
            return
        stamps = [Time.from_msg(c.header.stamp).nanoseconds for c, _ in self.pending]
        ok = [i for i, t in enumerate(stamps) if t <= latest]
        if not ok:
            lag = (stamps[-1] - latest) * 1e-9
            self.tf_lag = lag
            if lag > 1.0:
                self.get_logger().warn(f'TF 가 영상보다 {lag:.2f}s 늦음 (시계 / odom 확인)',
                                       throttle_duration_sec=2.0)
            return
        k = ok[-1]
        color_msg, depth_msg = self.pending[k]
        self.tf_lag = (stamps[-1] - latest) * 1e-9
        for _ in range(k + 1):              # 고른 것과 그보다 오래된 것은 버림
            self.pending.popleft()
        self.process(color_msg, depth_msg)

    def process(self, color_msg, depth_msg):
        t0 = time.perf_counter()
        stamp = Time.from_msg(color_msg.header.stamp)
        try:
            T_ob = self.lookup(self.odom_frame, self.base_frame, stamp)
            T_oc = self.lookup(self.odom_frame, self.optical_frame, stamp)
        except TransformException as e:
            self.get_logger().warn(f'TF 실패 (영상 시각 기준): {e}', throttle_duration_sec=2.0)
            return
        self.last_proc = time.monotonic()
        self.img_age = (self.get_clock().now() - stamp).nanoseconds * 1e-9
        cam, mount = ((0.0, 0.0), (0.0, 0.0)) if self.tf_calib else \
            (self.camera_correction, self.mount_correction)
        T_bc = corrected_camera(np.linalg.inv(T_ob) @ T_oc, self.camera_offset,   # base ← 컬러 렌즈
                                cam, mount)
        R_bc, t_bc = T_bc[:3, :3], T_bc[:3, 3]
        pose = planar_pose(T_ob)

        # 식 (5) 이동 거리
        if self.last_pose is not None:
            dist = math.hypot(pose[0] - self.last_pose[0], pose[1] - self.last_pose[1])
            dth = math.atan2(math.sin(pose[2] - self.last_pose[2]),
                             math.cos(pose[2] - self.last_pose[2]))
            self.grid.advance(dist, dth)
        self.last_pose = pose

        bgr = image_to_numpy(color_msg)
        H, W = bgr.shape[:2]
        if self.info_size and self.info_size != (W, H):
            self.get_logger().warn(f'camera_info 크기 {self.info_size} ≠ 영상 {(W, H)}',
                                   throttle_duration_sec=5.0)
        depth_m = None
        if depth_msg is not None:
            depth_m = image_to_numpy(depth_msg).astype(np.float32) * self.depth_scale
            if depth_m.shape != (H, W):
                self.get_logger().warn('정렬 깊이 크기가 컬러와 다름 → 깊이 안 씀',
                                       throttle_duration_sec=5.0)
                depth_m = None

        if self.obst_pub is not None and depth_m is not None:
            self.publish_obstacles(color_msg.header.stamp, depth_m, R_bc, t_bc)

        dp = self.dp            # 한 프레임 안에서는 같은 값 (실행 중 파라미터 변경)
        white, yellow = detect.color_masks(bgr, dp)
        ratio = detect.floor_ratio_map(bgr) if dp.floor_ratio > 0 else None
        w_odom, w_n, w_drop = self.mask_to_odom(white, depth_m, R_bc, t_bc, pose, dp, ratio)
        y_odom, _, _ = self.mask_to_odom(yellow, depth_m, R_bc, t_bc, pose, dp)

        # 보이는 칸 (7.1)
        self.grid.recenter(pose[0], pose[1])
        cc = self.grid.cell_centers().reshape(-1, 2)
        pb = ground.se2_inverse_apply(*pose, cc)
        pb = np.column_stack([pb, np.full(len(pb), self.z_floor)])
        vis = ground.visible_floor(pb, self.K, R_bc, t_bc, W, H, self.d_min, self.d_max,
                                   margin=self.vis_margin, v_min=dp.roi_top_ratio * H,
                                   depth_img=depth_m, depth_tol=self.vis_depth_tol,
                                   depth_far=self.vis_depth_far)
        self.grid.update(w_odom, vis.reshape(self.grid.n, self.grid.n))

        # 노란 선 (경로가 있으면 경로 방향, 없으면 로봇 방향 기준)
        pyaw = self.path_yaw if time.monotonic() - self.path_t < 1.0 else pose[2]
        if self.fd.update(y_odom, pyaw):
            self.publish_finish(color_msg.header.stamp, pose)

        self.publish_grids(color_msg.header.stamp)
        ms = (time.perf_counter() - t0) * 1000
        self.ms.append(ms)
        self.frames += 1
        if self.debug_pub.get_subscription_count() > 0:
            self.publish_debug(color_msg.header.stamp, bgr, white, yellow, w_n, ms, w_drop)
        if self.frames % 20 == 0:
            m = np.array(self.ms[-20:])
            st = (f'frames {self.frames} hits {w_n} yellow {len(y_odom)} '
                  f'walls {int(self.grid.wall.sum())} known {int(self.grid.known.sum())} '
                  f's {self.grid.s:.2f}m ms avg {m.mean():.0f} max {m.max():.0f} '
                  f'| 시간: 영상 도착 지연 {np.median(self.recv_age) if self.recv_age else 0:.2f}s '
                  f'TF 지연 {self.tf_age:.2f}s 영상-TF {self.tf_lag:.2f}s'
                  + (' FINISH' if self.fd.confirmed else ''))
            self.status_pub.publish(String(data=st))
            self.get_logger().info(st)
            self.ms = self.ms[-20:]

    def mask_to_odom(self, mask, depth_m, R_bc, t_bc, pose, dp, ratio=None):
        """마스크 → (식 1) 바닥 투영 → 거리 범위 → (식 3) 높이 검사 → 모양 / 밝기 필터 → odom xy.

        ratio: 1/2 크기의 V / 바닥 V (흰 선만). 반환: (odom xy, 점 수, 안 쓴 픽셀 (u, v))
        """
        u, v = detect.mask_pixels(mask, self.stride)
        if len(u) == 0:
            return np.zeros((0, 2)), 0, (u, v)
        pb, ok = ground.project_to_floor(u, v, self.K, R_bc, t_bc, self.z_floor, dist=self.D)
        r = np.hypot(pb[:, 0], pb[:, 1])
        ok &= (r >= self.d_min) & (r <= self.d_max)
        if depth_m is not None:
            ok &= ground.height_keep(u, v, depth_m[v, u], self.K, R_bc, t_bc, self.z_floor,
                                     self.h_tol0, self.h_tol1)
        xy = pb[ok, :2]
        if len(xy) == 0:
            return np.zeros((0, 2)), 0, (u, v)
        if ratio is not None:
            h, w = ratio.shape
            ratio = ratio[np.minimum(v[ok] // 2, h - 1), np.minimum(u[ok] // 2, w - 1)]
        keep = detect.width_filter(xy, dp, ratio)
        xy = xy[keep]
        used = np.zeros(len(u), bool)
        used[np.flatnonzero(ok)[keep]] = True
        return (ground.se2_apply(*pose, xy) if len(xy) else xy), len(xy), (u[~used], v[~used])

    # ---------------- 발행 ----------------
    def publish_obstacles(self, stamp, depth_m, R_bc, t_bc):
        pts = ground.obstacle_points(depth_m, self.K, R_bc, t_bc, self.z_floor, self.obst_stride,
                                     self.obst_h_min, self.obst_h_k, self.obst_h_max,
                                     self.obst_range, self.obst_body)
        header = Header(stamp=stamp, frame_id=self.base_frame)
        self.obst_pub.publish(point_cloud2.create_cloud_xyz32(header, pts))

    def grid_msg(self, data, stamp):
        g = self.grid
        m = OccupancyGrid()
        m.header.stamp = stamp
        m.header.frame_id = self.odom_frame
        m.info.map_load_time = stamp
        m.info.resolution = float(g.res)
        m.info.width = g.n
        m.info.height = g.n
        m.info.origin.position.x, m.info.origin.position.y = map(float, g.origin)
        m.info.origin.orientation.w = 1.0
        m.data = data.ravel().tolist()
        return m

    def finish_normal(self, d, mid, pose):
        """노란 선 법선 (로봇 → 선 방향). 처음에는 로봇 위치로 부호를 정하고, 그 뒤로는 그 부호를 유지한다.
        로봇 중심이 선을 넘어도 뒤집히지 않게 (정지 위치가 선 너머라 넘어감)."""
        nv = np.array([-d[1], d[0]])
        if self.finish_nv is None:
            if (mid - np.array(pose[:2])) @ nv < 0:
                nv = -nv
        elif nv @ self.finish_nv < 0:
            nv = -nv
        self.finish_nv = nv
        return nv

    def finish_segments(self):
        """노란 선 너머 가상 벽 2개 [(x0, y0, x1, y1), ...] (odom). 선 미확정 / 끔이면 []."""
        if not (self.finish_walls and self.fd.confirmed) or self.finish_nv is None:
            return []
        ln, ends = self.fd.line(), self.fd.extent()
        if ln is None or ends is None:
            return []
        mid, d = ln
        nv = self.finish_nv
        segs = []
        for e in ends:
            out = d if (e - mid) @ d >= 0 else -d               # 선 끝에서 바깥쪽
            base = e + out * self.finish_wall_margin
            a, b = base - nv * self.finish_wall_back, base + nv * self.finish_wall_len
            segs.append((a[0], a[1], b[0], b[1]))
        return segs

    def publish_grids(self, stamp):
        occ = self.grid.occupancy()
        segs = self.finish_segments()
        if segs:
            occ[self.grid.segments_mask(segs)] = 100
        self.grid_pub.publish(self.grid_msg(occ, stamp))
        self.known_pub.publish(self.grid_msg(self.grid.known_occupancy(), stamp))

    def publish_finish(self, stamp, pose):
        ln = self.fd.line()
        if ln is None:
            return
        mid, d = ln
        nv = self.finish_normal(d, mid, pose)
        m = PoseStamped()
        m.header.stamp = stamp
        m.header.frame_id = self.odom_frame
        m.pose.position.x, m.pose.position.y = float(mid[0]), float(mid[1])
        q = yaw_to_quat(math.atan2(nv[1], nv[0]))          # 방향 = 로봇 → 선 (진행 방향)
        m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = q
        self.finish_pub.publish(m)

    def publish_debug(self, stamp, bgr, white, yellow, n_hits, ms, drop):
        """초록 = 흰 선, 빨강 = 노란 선, 회색 = 찾았지만 안 쓴 곳 (거리 / 높이 / 모양 / 밝기)."""
        img = bgr.copy()
        img[white > 0] = (0.4 * img[white > 0] + (0, 153, 0)).astype(np.uint8)
        img[yellow > 0] = (0.4 * img[yellow > 0] + (0, 0, 153)).astype(np.uint8)
        if len(drop[0]):
            m = np.zeros(white.shape, np.uint8)
            m[drop[1], drop[0]] = 255
            m = cv2.dilate(m, np.ones((self.stride + 1,) * 2, np.uint8))
            img[(m > 0) & (white > 0)] = (128, 128, 128)
        top = int(round(img.shape[0] * self.dp.roi_top_ratio))
        cv2.line(img, (0, top), (img.shape[1] - 1, top), (255, 128, 0), 1)
        txt = f'hits {n_hits}  {ms:.0f} ms' + ('  FINISH' if self.fd.confirmed else '')
        cv2.putText(img, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, self.debug_quality])
        if ok:
            m = CompressedImage()
            m.header.stamp = stamp
            m.format = 'jpeg'
            m.data = buf.tobytes()
            self.debug_pub.publish(m)


def main():
    rclpy.init()
    node = LaneGridNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
