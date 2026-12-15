# flake8: noqa  (노트북 시험용 스크립트)
"""합성 트랙을 D435 처럼 렌더링해 컬러/정렬깊이/camera_info/TF 를 발행 (lane_grid_node 시험용).

로봇이 START 에서 +x 로 일정 속도로 움직이고, 끝나면 /lane_grid 벽이 실제 테이프에서 얼마나 떨어졌는지 출력.
차로 가운데에 높이 15cm 흰 상자를 두어 높이 검사도 본다. 노트북에서 (로봇 네트워크와 분리):

    export ROS_DOMAIN_ID=88 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
    ros2 run lane_nav lane_grid_node --ros-args --params-file <lane_nav.yaml> -p camera_offset:="[0.0, 0.0, 0.0]"
    python3 dev/lane_nav/tools/fake_camera.py 0.1 12        # 속도 m/s, 시간 s
"""
import math
import os
import sys
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, '..', '..', '..', 'lane_nav')  # 실제 패키지 위치
sys.path.insert(0, PKG)
sys.path.insert(0, os.path.join(PKG, 'test'))
sys.path.insert(0, HERE)
from lane_nav.core import ground  # noqa
import track_fixture as trk  # noqa

W, H = 848, 480
FX = (W / 2) / math.tan(math.radians(34.5))
K = ground.intrinsics(W, H, FX)
R_BC, T_BC = ground.camera_pose(0.305, 0.008, 0.28, 45.0)
RES = 0.004
X0, Y0 = -1.0, -0.5
raster = np.full((int(5.5 / RES), int(5.5 / RES), 3), (150, 150, 150), np.uint8)   # 바닥 회색 V~150


def to_px(pl):
    return np.round((np.asarray(pl) - [X0, Y0]) / RES).astype(np.int32).reshape(-1, 1, 2)


tw = max(1, int(round(trk.TAPE_W / RES)))
for pl in trk.white_lines():
    cv2.polylines(raster, [to_px(pl)], False, (250, 250, 250), tw)
cv2.polylines(raster, [to_px(trk.YELLOW)], False, (0, 210, 240), tw)
# 흰 물체(높이 있는 상자) 하나: 높이 검사 시험용 → 깊이로 표현
BOX = (0.8, 3.25, 0.08)   # 중심 x, y, 반폭 (차로 가운데, 높이 15cm 흰 상자)

uu, vv = np.meshgrid(np.arange(W), np.arange(H))
rays = ground.pixel_rays(uu.ravel(), vv.ravel(), K)


def tf_msg(stamp, parent, child, x, y, z, R):
    from lane_nav.ros_util import quat_to_matrix  # noqa
    t = TransformStamped()
    t.header.stamp = stamp
    t.header.frame_id, t.child_frame_id = parent, child
    t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = x, y, z
    # 회전 행렬 → 쿼터니언
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    if w > 1e-6:
        qx = (R[2, 1] - R[1, 2]) / (4 * w)
        qy = (R[0, 2] - R[2, 0]) / (4 * w)
        qz = (R[1, 0] - R[0, 1]) / (4 * w)
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(max(0.0, 1 + R[i, i] - R[j, j] - R[k, k])) * 2
        q = [0, 0, 0]
        q[i] = s / 4
        q[j] = (R[j, i] + R[i, j]) / s
        q[k] = (R[k, i] + R[i, k]) / s
        w = (R[k, j] - R[j, k]) / s
        qx, qy, qz = q
    t.transform.rotation.x, t.transform.rotation.y = qx, qy
    t.transform.rotation.z, t.transform.rotation.w = qz, w
    return t


class Fake(Node):
    def __init__(self, speed, duration):
        super().__init__('fake_robot')
        self.speed, self.duration = speed, duration
        self.cpub = self.create_publisher(Image, '/head/camera/color/image_raw', 5)
        self.dpub = self.create_publisher(Image, '/head/camera/aligned_depth_to_color/image_raw', 5)
        self.ipub = self.create_publisher(CameraInfo, '/head/camera/color/camera_info', 5)
        self.tfb = TransformBroadcaster(self)
        self.stb = StaticTransformBroadcaster(self)
        self.stb.sendTransform(tf_msg(self.get_clock().now().to_msg(), 'base_front',
                                      'head_camera_optical_frame', *T_BC, R_BC))
        self.t0 = time.monotonic()
        self.grid = None
        self.status = []
        self.create_subscription(OccupancyGrid, '/lane_grid', self.on_grid, 1)
        self.create_subscription(String, '/lane/grid_status', lambda m: self.status.append(m.data), 5)
        self.create_timer(1 / 15, self.tick)

    def on_grid(self, m):
        self.grid = m

    def pose(self, t):
        x0, y0, yaw = trk.START
        return x0 + self.speed * t, y0, yaw

    def tick(self):
        t = time.monotonic() - self.t0
        x, y, yaw = self.pose(t)
        stamp = self.get_clock().now().to_msg()
        Rz = ground.rot_z(yaw)
        self.tfb.sendTransform(tf_msg(stamp, 'odom', 'base_front', x, y, 0.0, Rz))
        d_b = rays @ R_BC.T
        lam = (0 - T_BC[2]) / np.where(d_b[:, 2] < -1e-6, d_b[:, 2], np.nan)
        pb = T_BC + lam[:, None] * d_b
        po = ground.se2_apply(x, y, yaw, pb[:, :2])
        ij = np.round((po - [X0, Y0]) / RES).astype(int)
        ok = np.isfinite(lam) & (ij[:, 0] >= 0) & (ij[:, 0] < raster.shape[1]) & (ij[:, 1] >= 0) \
            & (ij[:, 1] < raster.shape[0])
        col = np.full((W * H, 3), (90, 90, 90), np.uint8)
        col[ok] = raster[ij[ok, 1], ij[ok, 0]]
        zc = np.where(ok, lam, 0.0)                    # 광선 길이(z=1 정규화) = 광축 깊이
        # 흰 상자: 그 영역 바닥 점 대신 높이 0.15 m 윗면 (깊이 짧아짐, 색 흰색)
        lam2 = (0.15 - T_BC[2]) / np.where(d_b[:, 2] < -1e-6, d_b[:, 2], np.nan)
        pb2 = T_BC + lam2[:, None] * d_b
        po2 = ground.se2_apply(x, y, yaw, pb2[:, :2])
        inbox = (np.abs(po2[:, 0] - BOX[0]) < BOX[2]) & (np.abs(po2[:, 1] - BOX[1]) < BOX[2])
        col[inbox] = (245, 245, 245)
        zc[inbox] = lam2[inbox]
        img = col.reshape(H, W, 3)
        depth = (zc * 1000).clip(0, 65535).astype(np.uint16).reshape(H, W)
        depth[(np.arange(H) % 7 == 0)[:, None] & (img[..., 0] > 240) & ~inbox.reshape(H, W)] = 0   # 테이프 반사 구멍 흉내 (바닥 테이프만)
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
        ci.d = [0.0] * 5
        ci.distortion_model = 'plumb_bob'
        self.ipub.publish(ci)
        if t > self.duration:
            raise SystemExit


def main():
    rclpy.init()
    n = Fake(float(sys.argv[1]), float(sys.argv[2]))
    try:
        rclpy.spin(n)
    except SystemExit:
        pass
    g = n.grid
    print('\n'.join(n.status[-3:]))
    if g is None:
        print('NO GRID')
        return
    a = np.array(g.data, np.int8).reshape(g.info.height, g.info.width)
    i, j = np.nonzero(a == 100)
    xs = g.info.origin.position.x + (j + 0.5) * g.info.resolution
    ys = g.info.origin.position.y + (i + 0.5) * g.info.resolution
    truth = np.vstack([trk.sample_polyline(pl, 0.002) for pl in trk.white_lines()])
    pts = np.column_stack([xs, ys])
    d = np.min(np.hypot(pts[:, None, 0] - truth[None, :, 0], pts[:, None, 1] - truth[None, :, 1]), axis=1)
    print(f'walls {len(xs)}: 테이프 중심선까지 거리 cm  중앙 {np.median(d)*100:.1f}  90% {np.percentile(d, 90)*100:.1f}  최대 {d.max()*100:.1f}')
    far = d > 0.04
    print(f'  4cm 넘게 떨어진 벽 {far.sum()} 칸', np.round(pts[far][:8], 2).tolist())
    inbox = (np.abs(xs - BOX[0]) < BOX[2] + 0.05) & (np.abs(ys - BOX[1]) < BOX[2] + 0.05)
    print(f'  흰 상자(높이 15cm) 자리 벽 {inbox.sum()} 칸')


if __name__ == '__main__':
    main()
