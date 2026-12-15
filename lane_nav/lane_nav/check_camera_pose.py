"""카메라 장착 확인: 정렬 깊이로 바닥 평면을 맞춰 카메라 높이 · 피치 · 롤을 재고 URDF(TF) 값과 비교한다.

URDF 의 카메라 자세가 틀리면 /lane_grid 의 벽이 통째로 어긋난다 → 2단계에서 가장 먼저 확인.
로봇을 평평한 바닥에 두고, 화면 아래쪽에 바닥만 보이게(물건·테이프 없어도 됨) 한 뒤 실행.

    ros2 run lane_nav check_camera_pose
    ros2 run lane_nav check_camera_pose --ros-args -p frames:=30
    ros2 run lane_nav check_camera_pose --ros-args -p camera_correction_deg:="[1.2, -0.7]"

차이가 크면 lane_nav.yaml 의 camera_correction_deg 에 넣을 값을 계산해 출력한다 (URDF 를 고치기 전 임시 보정).
요(yaw, 좌우 방향)는 바닥 평면으로는 알 수 없다. 테이프를 로봇과 나란히 붙여 rviz 에서 확인한다.
"""
import math

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformException, TransformListener

from .core import ground
from .ros_util import image_to_numpy, lens_transform, transform_to_matrix


def plane_pose(n_up, height):
    """카메라 좌표의 위쪽 법선 → (높이, 피치°, 롤°). ground.fit_floor_plane 과 같은 정의."""
    pitch = math.degrees(math.asin(np.clip(-n_up[2], -1, 1)))
    roll = math.degrees(math.atan2(n_up[0], -n_up[1]))
    return height, pitch, roll


def robust_plane(pts, iters=3, tol=0.01):
    """평면 맞추기 → 평면에서 tol 넘게 벗어난 점 빼고 다시 (바닥이 아닌 물체 제거)."""
    keep = np.ones(len(pts), bool)
    r = None
    for _ in range(iters):
        r = ground.fit_floor_plane(pts[keep])
        d = np.abs(pts @ r['normal'] + r['height'])
        keep = d < tol
        if keep.sum() < 200:
            break
    return r, keep


class CheckCameraPose(Node):
    def __init__(self):
        super().__init__('check_camera_pose')
        p = self.declare_parameter
        self.depth_topic = p('depth_topic',
                             '/head/camera/aligned_depth_to_color/image_raw').value
        self.info_topic = p('info_topic', '/head/camera/color/camera_info').value
        self.base_frame = p('base_frame', 'base_front').value
        self.optical_frame = p('optical_frame', 'head_camera_optical_frame').value
        self.camera_offset = np.array(p('camera_offset', [-0.0325, 0.0, -0.0023]).value, float)
        self.correction = list(p('camera_correction_deg', [0.0, 0.0]).value)
        self.frames = p('frames', 15).value
        self.roi = p('roi', [0.25, 0.75, 0.55, 0.95]).value      # 가로 / 세로 비율 [u0, u1, v0, v1]
        self.max_range = p('max_range', 2.0).value
        self.K = None
        self.pts = []
        self.tf_buf = Buffer()
        self.tf_listener = TransformListener(self.tf_buf, self)
        self.expected = None
        self.T_raw = None               # base ← optical_frame (URDF TF, 보정 전)
        self.create_subscription(CameraInfo, self.info_topic, self.on_info,
                                 qos_profile_sensor_data)
        self.create_subscription(Image, self.depth_topic, self.on_depth, qos_profile_sensor_data)
        self.get_logger().info(f'{self.depth_topic} 에서 바닥 {self.frames} 프레임 모으는 중...')

    def on_info(self, msg):
        self.K = np.array(msg.k, float).reshape(3, 3)

    def on_depth(self, msg):
        if self.K is None or len(self.pts) >= self.frames:
            return
        z = image_to_numpy(msg).astype(np.float32) * 0.001
        H, W = z.shape
        u0, u1, v0, v1 = self.roi
        sub = z[int(v0 * H):int(v1 * H):2, int(u0 * W):int(u1 * W):2]
        vv, uu = np.mgrid[int(v0 * H):int(v1 * H):2, int(u0 * W):int(u1 * W):2]
        ok = (sub > 0.1) & (sub < self.max_range)
        d = ground.pixel_rays(uu[ok], vv[ok], self.K)
        self.pts.append(d * sub[ok][:, None])
        if self.expected is None:
            try:
                self.T_raw = transform_to_matrix(self.tf_buf.lookup_transform(
                    self.base_frame, self.optical_frame, Time.from_msg(msg.header.stamp),
                    timeout=Duration(seconds=0.2)))
                self.expected = self.pose_with(self.correction)
            except TransformException as e:
                self.get_logger().warn(f'TF {self.base_frame} ← {self.optical_frame} 실패: {e}',
                                       throttle_duration_sec=2.0)
        if len(self.pts) >= self.frames:
            self.report()

    def pose_with(self, correction):
        """URDF TF + 렌즈 오프셋 + 각도 보정 → 기대하는 (높이, 피치, 롤)."""
        T = self.T_raw @ lens_transform(self.camera_offset, correction)
        n_up = T[:3, :3].T @ np.array([0.0, 0.0, 1.0])         # base 위쪽 → 카메라 좌표
        return plane_pose(n_up, T[2, 3])

    def solve_correction(self, pitch, roll):
        """측정 피치·롤과 같아지는 보정값 [pitch, roll] (deg). 2변수 뉴턴법 (수치 미분)."""
        c = np.array(self.correction, float)
        target = np.array([pitch, roll])
        for _ in range(8):
            f0 = np.array(self.pose_with(c)[1:]) - target
            if np.abs(f0).max() < 1e-3:
                break
            J = np.zeros((2, 2))
            for k in range(2):
                d = np.zeros(2)
                d[k] = 0.01
                step = (np.array(self.pose_with(c + d)[1:]) - np.array(self.pose_with(c)[1:]))
                J[:, k] = step / 0.01
            c = c - np.linalg.solve(J, f0)
        return c

    def report(self):
        pts = np.vstack(self.pts)
        r, keep = robust_plane(pts)
        h, pitch, roll = plane_pose(r['normal'], r['height'])
        rms = float(np.sqrt(np.mean((pts[keep] @ r['normal'] + r['height']) ** 2)))
        lines = [
            '=== 카메라 장착 확인 (바닥 평면) ===',
            f'점 {keep.sum()} / {len(pts)} 개 사용, 평면 잔차 {rms * 1000:.1f} mm',
            f'측정: 높이 {h:.3f} m   피치 {pitch:.2f}°   롤 {roll:+.2f}°',
        ]
        if self.expected is not None:
            eh, ep, er = self.expected
            lines += [
                f'URDF: 높이 {eh:.3f} m   피치 {ep:.2f}°   롤 {er:+.2f}°',
                f'차이: 높이 {(h - eh) * 1000:+.0f} mm   피치 {pitch - ep:+.2f}°   롤 {roll - er:+.2f}°',
                '기준(대략): 높이 ±10 mm, 피치 ±0.5°, 롤 ±0.5° 안이면 OK. '
                '피치 0.5° 틀리면 1 m 앞이 약 3 cm 어긋남',
            ]
            if self.correction != [0.0, 0.0]:
                lines.insert(3, f'(URDF 값에 camera_correction_deg {self.correction} 적용)')
            if abs(pitch - ep) > 0.2 or abs(roll - er) > 0.2:
                c = self.solve_correction(pitch, roll)
                lines += [
                    f'→ 보정값: camera_correction_deg: [{c[0]:.2f}, {c[1]:.2f}]   '
                    '(config/lane_nav.yaml 의 lane_grid_node 에 넣기)',
                    f'  확인: ros2 run lane_nav check_camera_pose --ros-args '
                    f'-p camera_correction_deg:="[{c[0]:.2f}, {c[1]:.2f}]"',
                ]
        else:
            lines.append('URDF 값: TF 를 못 받아 비교 못 함 (robot_state_publisher / pan_state_node 확인)')
        for ln in lines:
            self.get_logger().info(ln)
        raise SystemExit


def main():
    rclpy.init()
    node = CheckCameraPose()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
