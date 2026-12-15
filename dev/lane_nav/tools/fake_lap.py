# flake8: noqa  (노트북 시험용 스크립트)
"""ROS 폐루프 시험: 합성 트랙 렌더링 + /lane/path 따라가기(RPP 흉내) + pan(/joint_states) 반영.

lane_grid_node, lane_path_node, pan_node(mock) 를 띄운 상태에서 실행 (노트북, 로봇 네트워크와 분리).
3초 뒤 /lane_path_node/start 를 부르고 DONE 이 되거나 시간이 다 될 때까지 달린다.
노트북 기본 Fast DDS 에서는 큰 영상이 자주 끊겨 STOP 이 난다 → 로봇처럼 CycloneDDS 로.

    export ROS_DOMAIN_ID=88 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
    P=src/lane_nav/config/lane_nav.yaml
    ros2 run lane_nav lane_grid_node --ros-args --params-file $P -p camera_offset:="[0.0, 0.0, 0.0]" &
    ros2 run lane_nav lane_path_node --ros-args --params-file $P &
    ros2 run luco_vision pan_node --ros-args -p mock:=true -p target_topic:=/lane/pan_target &
    python3 src/dev/lane_nav/tools/fake_lap.py 150     # 최대 시간 s. 그림: ~/ros2_lucoCV/lane_sim_out/ros_lap.png
"""
import math
import os
import sys
import time

import cv2
import numpy as np
import rclpy
from nav_msgs.msg import Path
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import TransformBroadcaster

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, '..', '..', '..', 'lane_nav')  # 실제 패키지 위치
sys.path.insert(0, PKG)
sys.path.insert(0, os.path.join(PKG, 'test'))
sys.path.insert(0, HERE)
from lane_nav.core import footprint, ground  # noqa
import track_fixture as trk  # noqa
from fake_camera import K, W, H, raster, X0, Y0, RES, tf_msg, rays  # noqa

PAN_XY = (0.268, 0.008)
ARM = 0.305 - 0.268
CAM_Z = 0.28
PITCH = 45.0
FP = footprint.Footprint()          # 바퀴 외형
TRUTH = np.vstack([trk.sample_polyline(pl, 0.004) for pl in trk.white_lines() + [trk.YELLOW]])


def cam_pose(joint):
    yaw = -joint                     # camera_pan_joint 는 시계 방향 + → base_front yaw 는 반대
    x = PAN_XY[0] + ARM * math.cos(yaw)
    y = PAN_XY[1] + ARM * math.sin(yaw)
    return ground.camera_pose(x, y, CAM_Z, PITCH, yaw_deg=math.degrees(yaw))


class Lap(Node):
    def __init__(self, timeout):
        super().__init__('fake_lap')
        self.timeout = timeout
        self.cpub = self.create_publisher(Image, '/head/camera/color/image_raw', 2)
        self.dpub = self.create_publisher(Image, '/head/camera/aligned_depth_to_color/image_raw', 2)
        self.ipub = self.create_publisher(CameraInfo, '/head/camera/color/camera_info', 2)
        self.tfb = TransformBroadcaster(self)
        self.pose = np.array(trk.START, float)
        self.v = self.w = 0.0
        self.joint = 0.0
        self.path = None
        self.state = ''
        self.states = []
        self.trace = []
        self.min_clear, self.min_where = math.inf, None
        self.create_subscription(Path, '/lane/path', self.on_path, 1)
        self.create_subscription(String, '/lane/state', self.on_state, 10)
        self.create_subscription(JointState, '/joint_states', self.on_js, 10)
        self.start_cli = self.create_client(Trigger, '/lane_path_node/start')
        self.t0 = time.monotonic()
        self.last = self.t0
        self.started = False
        from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
        self.create_timer(0.02, self.physics, callback_group=MutuallyExclusiveCallbackGroup())
        self.create_timer(1 / 10, self.render, callback_group=MutuallyExclusiveCallbackGroup())

    def on_path(self, m):
        self.path = np.array([[p.pose.position.x, p.pose.position.y] for p in m.poses]) \
            if m.poses else None

    def on_state(self, m):
        self.last_state = m.data
        s = m.data.split(' ')[0]
        if s != self.state:
            self.states.append((round(time.monotonic() - self.t0, 1), m.data[:90]))
        self.state = s

    def on_js(self, m):
        if 'camera_pan_joint' in m.name:
            self.joint = m.position[m.name.index('camera_pan_joint')]

    def physics(self):
        now = time.monotonic()
        dt, self.last = now - self.last, now
        t = now - self.t0
        if not self.started and t > 3.0 and self.start_cli.service_is_ready():
            self.start_cli.call_async(Trigger.Request())
            self.started = True
        # pure pursuit (RPP 흉내, lookahead 0.35, v 0.2)
        v_cmd = w_cmd = 0.0
        if self.state in ('RUN', 'FINISH') and self.path is not None and len(self.path) > 1:
            x, y, yaw = self.pose
            d = np.hypot(self.path[:, 0] - x, self.path[:, 1] - y)
            k0 = int(np.argmin(d))
            rest = self.path[k0:]
            far = np.nonzero(np.hypot(rest[:, 0] - x, rest[:, 1] - y) >= 0.35)[0]
            c = rest[far[0]] if len(far) else rest[-1]
            dx, dy = c[0] - x, c[1] - y
            xb, yb = math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy
            L2 = xb * xb + yb * yb
            if xb > 0 and L2 > 1e-4:
                v_cmd = 0.2
                if not len(far):                         # 경로 끝 근처: 감속
                    v_cmd = max(0.12, 0.2 * math.sqrt(L2) / 0.35)
                    if self.state == 'FINISH' and math.sqrt(L2) < 0.03:
                        v_cmd = 0.0
                w_cmd = float(np.clip(v_cmd * 2 * yb / L2, -1.2, 1.2))
        step = 1.0 * dt
        self.v = v_cmd if abs(v_cmd - self.v) <= step else self.v + math.copysign(step, v_cmd - self.v)
        self.w = w_cmd if abs(w_cmd - self.w) <= step else self.w + math.copysign(step, w_cmd - self.w)
        self.pose[2] += self.w * dt
        self.pose[0] += self.v * math.cos(self.pose[2]) * dt
        self.pose[1] += self.v * math.sin(self.pose[2]) * dt
        self.k = getattr(self, 'k', 0) + 1
        if self.k % 5 == 0:
            near = TRUTH[np.hypot(TRUTH[:, 0] - self.pose[0], TRUTH[:, 1] - self.pose[1]) < 0.8]
            cl = footprint.clearance([self.pose], near, FP)[0] - trk.TAPE_W / 2
            if cl < self.min_clear:
                self.min_clear, self.min_where = cl, self.pose.copy()
        self.trace.append((t, *self.pose, self.joint, self.v, 0 if self.path is None else len(self.path)))
        if t > self.timeout or self.state in ('DONE',):
            self.done = True

    def render(self):
        stamp = self.get_clock().now().to_msg()
        x, y, yaw = self.pose
        R_bc, t_bc = cam_pose(self.joint)
        self.tfb.sendTransform(tf_msg(stamp, 'odom', 'base_front', x, y, 0.0, ground.rot_z(yaw)))
        self.tfb.sendTransform(tf_msg(stamp, 'base_front', 'head_camera_optical_frame', *t_bc, R_bc))
        self.tfb.sendTransform(tf_msg(stamp, 'base_front', 'camera_pan_link', PAN_XY[0], PAN_XY[1],
                                      0.2, ground.rot_z(-self.joint)))
        d_b = rays @ R_bc.T
        lam = (0 - t_bc[2]) / np.where(d_b[:, 2] < -1e-6, d_b[:, 2], np.nan)
        pb = t_bc + lam[:, None] * d_b
        po = ground.se2_apply(x, y, yaw, pb[:, :2])
        ij = np.round((po - [X0, Y0]) / RES).astype(int)
        ok = np.isfinite(lam) & (ij[:, 0] >= 0) & (ij[:, 0] < raster.shape[1]) & \
            (ij[:, 1] >= 0) & (ij[:, 1] < raster.shape[0])
        col = np.full((W * H, 3), (90, 90, 90), np.uint8)
        col[ok] = raster[ij[ok, 1], ij[ok, 0]]
        img = col.reshape(H, W, 3)
        depth = (np.where(ok, lam, 0) * 1000).clip(0, 65535).astype(np.uint16).reshape(H, W)
        for pub, enc, arr in ((self.cpub, 'bgr8', img), (self.dpub, '16UC1', depth)):
            m = Image()
            m.header.stamp = stamp
            m.header.frame_id = 'head_camera_color_optical_frame'
            m.height, m.width, m.encoding = H, W, enc
            m.step = arr.strides[0]
            m.data = arr.tobytes()
            pub.publish(m)
        ci = CameraInfo()
        ci.header.stamp = stamp
        ci.width, ci.height = W, H
        ci.k = K.ravel().tolist()
        self.ipub.publish(ci)


def main():
    rclpy.init()
    n = Lap(float(sys.argv[1]))
    from rclpy.executors import MultiThreadedExecutor
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(n)
    n.done = False
    while not n.done:
        ex.spin_once(timeout_sec=0.1)
    tr = np.array(n.trace)
    print('마지막 상태:', getattr(n, 'last_state', ''))
    print(f'평균 속도 {tr[:, 5].mean():.3f} m/s, 정지 비율 {(tr[:, 5] < 0.01).mean():.2f}, 경로 점 수 중앙 {np.median(tr[:, 6]):.0f}')
    for q in (10, 30, 60, 100, 140):
        k = np.searchsorted(tr[:, 0], q)
        if k < len(tr):
            print(f'  t={q}s pose {np.round(tr[k, 1:4], 2)} v {tr[k, 5]:.2f} path pts {tr[k, 6]:.0f}')
    print('pose', np.round(n.pose, 3))
    if n.path is not None:
        print('path', np.round(n.path[::3], 3).tolist())
    print('상태 변화:')
    for s in n.states:
        print('  ', s)
    ya, yb = trk.YELLOW
    yd = (yb - ya) / np.linalg.norm(yb - ya)
    yn = np.array([-yd[1], yd[0]])
    tip = ground.se2_apply(*n.pose, [[FP.front, 0.0]])[0]
    print(f'끝 상태 {n.state}, 시간 {tr[-1, 0]:.1f}s, 최소 여유(바퀴) {n.min_clear * 100:.1f} cm @ '
          f'{np.round(n.min_where[:2], 2)}, 바퀴 앞끝 ↔ 노란 선 {abs((tip - ya) @ yn) * 100 - 1.2:.1f} cm, '
          f'pan 범위 {np.degrees(tr[:, 4].min()):.0f}° ~ {np.degrees(tr[:, 4].max()):.0f}°')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    fig, ax = plt.subplots(figsize=(8, 8))
    for pl in trk.white_lines():
        ax.plot(pl[:, 0], pl[:, 1], '-', color='0.3', lw=2.5)
    ax.plot(trk.YELLOW[:, 0], trk.YELLOW[:, 1], '-', color='gold', lw=3)
    ax.plot(tr[:, 1], tr[:, 2], 'g-')
    for k in range(0, len(tr), 25):
        ax.add_patch(Polygon(FP.corners(*tr[k, 1:4]), fill=False, ec='tab:blue', lw=0.5, alpha=0.5))
    if n.min_where is not None:
        ax.add_patch(Polygon(FP.corners(*n.min_where), fill=False, ec='red', lw=2))
    ax.set_aspect('equal')
    ax.set_title(f'ROS lap: {n.state}, min clear {n.min_clear * 100:.1f} cm')
    fig.savefig(os.path.expanduser('~/ros2_lucoCV/lane_sim_out/ros_lap.png'), dpi=100)


if __name__ == '__main__':
    main()
