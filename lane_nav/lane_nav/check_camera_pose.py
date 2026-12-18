"""카메라 장착 확인: 정렬 깊이로 바닥 평면을 맞춰 카메라 높이 · 피치 · 롤을 재고 URDF(TF) 값과 비교한다.

URDF 의 카메라 자세가 틀리면 /lane_grid 의 벽이 통째로 어긋난다 → 2단계에서 가장 먼저 확인.
로봇을 평평한 바닥에 두고, 카메라 앞과 양옆 1 m 를 비운 뒤 실행 (테이프는 있어도 됨).

pan 을 pan_sweep_deg 각도들로 돌려 가며 잰다 (pan_node 가 떠 있어야 함, /lane/pan_target 으로 명령).
pan 에 따라 롤이 바뀌면 pan 축(또는 몸체)이 기운 것 → 두 가지 보정을 함께 맞춰 출력한다.
  camera_correction_deg [pitch, roll]  카메라가 브래킷에 비뚤게 붙은 것 (카메라와 같이 돈다)
  mount_correction_deg  [x, y]         pan 축 / 몸체 기울기 (base 기준, pan 과 상관없이 고정)
기대값은 지금 lane_grid_node 가 쓰는 보정(lane_nav.yaml 위에 보정 파일)을 적용한 값이다.
→ 벗어나면 새 보정값을 보정 파일(calib.py, 기본 ~/.ros/lane_nav/camera_calib.yaml)에 자동 저장.
  lane_nav.launch.py 가 다음 실행부터 읽는다. 한 번 더 실행하면 저장한 값으로 확인 ("지금 설정으로 OK").
  camera_calib_tf 가 떠 있으면 저장하자마자 TF(URDF)에 들어간다. 그때는 그 보정을 되돌린 자세로 잰다.
  저장 조건: pan 을 실제로 돌려 쟀고(두 보정을 가를 수 있음) 남는 오차 ≤ save_max_err. save:=false 면 출력만.
URDF 를 실제 값으로 고치면 보정 파일을 지우고 yaml 값을 0 으로.

    ros2 run lane_nav check_camera_pose                                  # pan −35°, 0°, +35°
    ros2 run lane_nav check_camera_pose --ros-args -p pan_sweep_deg:="[0.0]"     # pan 안 돌림 (저장 안 함)
    ros2 run lane_nav check_camera_pose --ros-args -p save:=false        # 저장하지 않고 출력만
    ros2 run lane_nav check_camera_pose --ros-args -p fit:=camera        # 돌려 재되 카메라 보정만
    ros2 run lane_nav check_camera_pose --ros-args -p fit:=both          # pan 축 + 카메라 보정 둘 다
    ros2 run lane_nav check_camera_pose --ros-args -p camera_correction_deg:="[a, b]" \\
        -p mount_correction_deg:="[c, d]"                                # 이 값을 기대값으로 확인

요(yaw, 좌우 방향)는 바닥 평면으로는 알 수 없다. 테이프를 로봇과 나란히 붙여 rviz 에서 확인한다.
"""
import math
import os
import time

from ament_index_python.packages import get_package_share_directory
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, qos_profile_sensor_data, QoSProfile
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Float64, String
from tf2_ros import Buffer, TransformException, TransformListener

from . import calib
from .calib_urdf import APPLIED_TOPIC, parse_applied, STATUS_TOPIC, undo_correction
from .core import ground
from .ros_util import corrected_camera, image_to_numpy, transform_to_matrix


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


def pan_from_tf(T_raw):
    """TF 로 본 실제 pan 각도 (camera_pan_joint 부호 = 위에서 반시계 +, deg): 광축의 수평 방향이 정면에서 돈 각도.
    2026-12-18 URDF 축이 0 0 -1 → 0 0 1 로 바뀌어 부호를 맞춤 (예전에는 시계 + 라 − 를 붙였음)."""
    z = T_raw[:3, 2]                        # optical z (광축) 의 base 방향
    return math.degrees(math.atan2(z[1], z[0]))


def expected_pose(T_raw, offset, camera_deg, mount_deg):
    """URDF TF + 보정 → 기대하는 (높이, 피치, 롤)."""
    T = corrected_camera(T_raw, offset, camera_deg, mount_deg)
    n_up = T[:3, :3].T @ np.array([0.0, 0.0, 1.0])             # base 위쪽 → 카메라 좌표
    return plane_pose(n_up, T[2, 3])


def fit_corrections(samples, offset, x0, use_mount, keep_mount=False):
    """측정들에 맞는 보정 [cam_pitch, cam_roll, mount_x, mount_y] (deg). 가우스-뉴턴 (수치 미분).

    samples: [(T_raw, 측정 피치, 측정 롤), ...]. use_mount=False 면 카메라 보정 2개만
    (keep_mount=True 면 pan 축 보정은 x0 값 그대로, False 면 0).
    반환: (x, 잔차 최대 deg)
    """
    idx = [0, 1, 2, 3] if use_mount else [0, 1]
    x = np.array(x0, float)
    if not use_mount and not keep_mount:
        x[2:] = 0.0

    def resid(v):
        out = []
        for T_raw, mp, mr in samples:
            _, ep, er = expected_pose(T_raw, offset, v[:2], v[2:])
            out += [ep - mp, er - mr]
        return np.array(out)

    for _ in range(15):
        r0 = resid(x)
        J = np.zeros((len(r0), len(idx)))
        for c, k in enumerate(idx):
            d = np.zeros(4)
            d[k] = 0.01
            J[:, c] = (resid(x + d) - r0) / 0.01
        step = np.linalg.lstsq(J, -r0, rcond=None)[0]
        x[idx] += step
        if np.abs(step).max() < 1e-4:
            break
    return x, float(np.abs(resid(x)).max())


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
        # 기대값 = lane_grid_node 가 지금 쓰는 보정 (lane_nav.yaml 위에 보정 파일). -p 로 주면 그 값
        params_yaml = p('params_file', os.path.join(get_package_share_directory('lane_nav'),
                                                    'config', 'lane_nav.yaml')).value
        self.calib_file = p('calib_file', calib.default_path()).value
        cur = calib.current(params_yaml, self.calib_file)
        self.camera_deg = [float(v) for v in
                           p('camera_correction_deg', cur['camera_correction_deg']).value]
        self.mount_deg = [float(v) for v in
                          p('mount_correction_deg', cur['mount_correction_deg']).value]
        self.save = p('save', True).value
        self.save_max_err = p('save_max_err', 0.3).value      # deg, 이보다 크게 남으면 저장 안 함
        self.frames = p('frames', 15).value
        self.roi = p('roi', [0.25, 0.75, 0.55, 0.95]).value      # 가로 / 세로 비율 [u0, u1, v0, v1]
        self.max_range = p('max_range', 2.0).value
        # ±40° 에서는 한쪽 끝에서 왼쪽 바퀴가 영상에 찍혀서 ±35° (2026-12-17)
        self.sweep = list(p('pan_sweep_deg', [-35.0, 0.0, 35.0]).value)   # camera_pan_joint (반시계 +)
        self.settle = p('settle', 2.5).value
        pan_topic = p('pan_topic', '/lane/pan_target').value
        # pan 을 못 돌렸을 때(pan_node 없음): true 면 pan 축 보정은 그대로 두고 카메라 보정만 저장
        self.camera_only = p('camera_only', False).value
        # 무엇을 맞출지: auto(기본) = pan 을 돌렸으면 pan 축 보정이 도움이 될 때만 같이,
        # camera = pan 을 돌려도 카메라 보정만 (pan 축 보정은 그대로), both = pan 축 + 카메라 (돌려야 함)
        self.fit = p('fit', 'auto').value
        if self.fit not in ('auto', 'camera', 'both'):
            raise SystemExit(f'fit 은 auto / camera / both: {self.fit}')
        self.max_change = p('max_change_deg', 2.0).value       # camera_only: 이보다 크게 바뀌면 저장 안 함
        self.max_plane_rms = p('max_plane_rms_mm', 3.0).value  # camera_only: 바닥 평면 잔차 한계
        self.timeout = p('timeout', 60.0).value                # 이 안에 못 끝나면 실패
        # 진행 / 결과: running → ok / saved / not_saved / failed (GUI 용, camera_calib_tf ~/calibrate)
        self.status_pub = self.create_publisher(
            String, p('status_topic', STATUS_TOPIC).value,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        # camera_calib_tf 가 보정을 TF 에 넣었으면 그 보정을 되돌린(보정 전 URDF) 자세로 잰다
        self.applied = None
        self.calib_wait = p('calib_wait', 3.0).value     # /camera_calib/applied 를 기다리는 시간 (s)
        self.create_subscription(String, APPLIED_TOPIC, self.on_calib_applied,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.K = None
        self.tf_buf = Buffer()
        self.tf_listener = TransformListener(self.tf_buf, self)
        self.pan_pub = self.create_publisher(Float64, pan_topic, 10)
        self.create_subscription(CameraInfo, self.info_topic, self.on_info,
                                 qos_profile_sensor_data)
        self.create_subscription(Image, self.depth_topic, self.on_depth, qos_profile_sensor_data)
        self.step = 0
        self.step_t = time.monotonic()
        self.pts, self.T_raw = [], None
        self.samples = []               # (pan°, T_raw, (높이, 피치, 롤), 잔차 mm)
        self.checked_pan = False
        self.t_start = time.monotonic()
        self.create_timer(0.1, self.on_timer)
        self.get_logger().info(f'pan {self.sweep}° 에서 각각 바닥 {self.frames} 프레임')
        self.status('running')

    def status(self, text):
        self.status_pub.publish(String(data=text))

    def on_info(self, msg):
        self.K = np.array(msg.k, float).reshape(3, 3)

    def on_timer(self):
        if time.monotonic() - self.t_start > self.timeout:
            why = (f'{self.timeout:.0f}초 안에 못 끝남 (깊이 {self.depth_topic}, '
                   f'TF {self.base_frame} ← {self.optical_frame} 확인)')
            self.get_logger().error(why)
            self.status(f'failed: {why}')
            raise SystemExit
        if not self.checked_pan and len(self.sweep) > 1:
            # CycloneDDS 유니캐스트에서는 상대 노드를 찾는 데 몇 초 걸릴 수 있음 → 최대 5초 기다림
            waited = time.monotonic() - self.t_start
            if self.pan_pub.get_subscription_count() > 0:
                self.checked_pan = True
                self.step_t = time.monotonic()      # 이때부터 pan 이동 + settle
            elif waited > 5.0:
                self.checked_pan = True
                self.get_logger().warn(
                    'pan 목표 구독자 없음 (pan_node 확인: ros2 node list | grep pan). '
                    '지금 pan 으로만 잰다')
                self.sweep = [float('nan')]
            else:
                return
        if self.step >= len(self.sweep):
            return
        target = self.sweep[self.step]
        if math.isfinite(target):
            self.pan_pub.publish(Float64(data=math.radians(target)))   # 끊기면 pan_node 가 가운데로

    def on_calib_applied(self, msg):
        a = parse_applied(msg.data)
        if a is None:
            return
        self.applied = a
        if a['enabled']:                    # 기대값 = 지금 TF 에 들어간 보정
            self.camera_deg = list(a['camera_correction_deg'])
            self.mount_deg = list(a['mount_correction_deg'])
            self.get_logger().info(f'TF 에 보정이 들어가 있음 (camera_calib_tf): camera '
                                   f'{self.camera_deg}, mount {self.mount_deg} → 되돌려서 잰다',
                                   once=True)

    def tf_calibrated(self):
        return bool(self.applied and self.applied['enabled'])

    def collecting(self):
        if self.applied is None and time.monotonic() - self.t_start < self.calib_wait:
            return False                    # TF 보정 여부를 아직 모름
        ready = self.checked_pan or len(self.sweep) <= 1
        return ready and self.step < len(self.sweep) and \
            time.monotonic() - self.step_t > self.settle

    def on_depth(self, msg):
        if self.K is None or not self.collecting():
            return
        if self.T_raw is None:
            err = None
            for stamp in (Time.from_msg(msg.header.stamp), Time()):    # 영상 시각, 안 되면 최신
                try:
                    self.T_raw = transform_to_matrix(self.tf_buf.lookup_transform(
                        self.base_frame, self.optical_frame, stamp,
                        timeout=Duration(seconds=0.2)))
                    break
                except TransformException as e:
                    err = e
            if self.T_raw is None:
                self.get_logger().warn(f'TF {self.base_frame} ← {self.optical_frame} 실패: {err}',
                                       throttle_duration_sec=2.0)
                return
            if self.tf_calibrated():        # 보정 전 URDF 자세로 (회전만, 위치 차이 수 mm)
                self.T_raw = undo_correction(self.T_raw, self.applied['camera_correction_deg'],
                                             self.applied['mount_correction_deg'])
        z = image_to_numpy(msg).astype(np.float32) * 0.001
        H, W = z.shape
        u0, u1, v0, v1 = self.roi
        vv, uu = np.mgrid[int(v0 * H):int(v1 * H):2, int(u0 * W):int(u1 * W):2]
        sub = z[vv, uu]
        ok = (sub > 0.1) & (sub < self.max_range)
        self.pts.append(ground.pixel_rays(uu[ok], vv[ok], self.K) * sub[ok][:, None])
        if len(self.pts) >= self.frames:
            self.finish_step()

    def finish_step(self):
        pts = np.vstack(self.pts)
        r, keep = robust_plane(pts)
        rms = float(np.sqrt(np.mean((pts[keep] @ r['normal'] + r['height']) ** 2)))
        meas = plane_pose(r['normal'], r['height'])
        pan = pan_from_tf(self.T_raw)           # 명령값이 아니라 TF 로 본 실제 각도
        self.samples.append((pan, self.T_raw, meas, rms * 1000))
        self.get_logger().info(f'pan {pan:+.1f}° (TF): 높이 {meas[0]:.3f} m  피치 {meas[1]:.2f}°  '
                               f'롤 {meas[2]:+.2f}°  (잔차 {rms * 1000:.1f} mm)')
        self.pts, self.T_raw = [], None
        self.step += 1
        self.step_t = time.monotonic()
        if self.step >= len(self.sweep):
            self.report()

    def report(self):
        off = self.camera_offset
        log = self.get_logger().info
        log('=== 카메라 장착 확인 (바닥 평면) ===')
        where = ('TF 에 들어간 값 (camera_calib_tf)' if self.tf_calibrated() else
                 f'보정 파일 {"있음" if os.path.isfile(self.calib_file) else "없음"}: '
                 f'{self.calib_file}')
        log(f'기대값 = URDF + 지금 보정 camera_correction_deg {self.camera_deg}, '
            f'mount_correction_deg {self.mount_deg} ({where})')
        worst = 0.0
        for pan, T_raw, (h, mp, mr), _ in self.samples:
            eh, ep, er = expected_pose(T_raw, off, self.camera_deg, self.mount_deg)
            worst = max(worst, abs(mp - ep), abs(mr - er))
            log(f'pan {pan:+5.1f}°  측정 높이 {h:.3f} 피치 {mp:6.2f} 롤 {mr:+.2f} | '
                f'기대 {eh:.3f} {ep:6.2f} {er:+.2f} | 차이 {(h - eh) * 1000:+.0f} mm '
                f'{mp - ep:+.2f}° {mr - er:+.2f}°')
        log('기준(대략): 높이 ±10 mm, 피치 · 롤 ±0.5° 안이면 OK (피치 0.5° = 1 m 앞에서 약 3 cm)')
        if worst <= 0.3:
            log('→ 지금 설정으로 OK')
            self.status(f'ok: 지금 설정으로 OK (최대 차이 {worst:.2f}°)')
            raise SystemExit
        samples = [(T, m[1], m[2]) for _, T, m, _ in self.samples]
        x0 = self.camera_deg + self.mount_deg
        pans = [s[0] for s in self.samples]
        rotated = len(pans) >= 3 and max(pans) - min(pans) >= 30.0     # 실제로 돌았을 때만
        use_mount = rotated and self.fit != 'camera'
        # pan 축 보정은 그대로, 카메라 보정만 (pan 을 못 돌렸거나 fit:=camera)
        single = not use_mount and (self.camera_only or self.fit == 'camera')
        x, res = fit_corrections(samples, off, x0, False, keep_mount=single)
        if single:
            why = 'fit:=camera' if self.fit == 'camera' else 'pan 을 돌리지 않아'
            log(f'{why}: 카메라 보정만 다시 맞춤 (pan 축 보정 {self.mount_deg} 는 그대로)')
        if use_mount:
            xm, rm = fit_corrections(samples, off, x0, True)
            log(f'카메라 보정만으로 맞추면 남는 오차 {res:.2f}° / pan 축 보정까지 하면 {rm:.2f}°')
            # fit:=both 면 항상, auto 면 pan 축 보정이 도움이 될 때만 (아니면 단순한 쪽)
            if self.fit == 'both' or res - rm >= 0.2:
                x, res = xm, rm
        log(f'→ 새 보정값 (남는 오차 {res:.2f}°):')
        log(f'    camera_correction_deg: [{x[0]:.2f}, {x[1]:.2f}]')
        log(f'    mount_correction_deg: [{x[2]:.2f}, {x[3]:.2f}]')
        why_not = None
        if not self.save:
            why_not = 'save:=false'
        elif not use_mount and not single:
            why_not = ('pan 을 돌려 재지 않아 카메라 / pan 축 보정을 가를 수 없음 '
                       '(pan_node 와 bringup pan_fixed:=false 로 다시, '
                       '또는 camera_only:=true 로 카메라 보정만)')
        elif single and max(s[3] for s in self.samples) > self.max_plane_rms:
            why_not = (f'바닥 평면 잔차 {max(s[3] for s in self.samples):.1f} mm > '
                       f'{self.max_plane_rms} mm (바닥이 평평하지 않거나 물체가 보임)')
        elif single and np.abs(np.subtract(x[:2], x0[:2])).max() > self.max_change:
            why_not = (f'카메라 보정이 {np.abs(np.subtract(x[:2], x0[:2])).max():.2f}° 바뀜 > '
                       f'max_change_deg {self.max_change}° (측정 확인: 바닥, 시야)')
        elif res > self.save_max_err:
            why_not = f'남는 오차 {res:.2f}° > save_max_err {self.save_max_err}° (측정 확인: 바닥, 시야)'
        if why_not:
            self.get_logger().warn(f'저장 안 함: {why_not}')
            self.status(f'not_saved: {why_not}')
            log('  이 값으로 확인: ros2 run lane_nav check_camera_pose --ros-args '
                f'-p camera_correction_deg:="[{x[0]:.2f}, {x[1]:.2f}]" '
                f'-p mount_correction_deg:="[{x[2]:.2f}, {x[3]:.2f}]"')
        else:
            pans_txt = '/'.join(f'{a:+.0f}' for a in pans)
            note = ' 카메라 보정만' if single else ''
            path = calib.save(self.calib_file, x[:2], x[2:],
                              f'(pan {pans_txt}°, 남는 오차 {res:.2f}°){note}')
            self.status(f'saved: camera_correction_deg [{x[0]:.2f}, {x[1]:.2f}], '
                        f'mount_correction_deg [{x[2]:.2f}, {x[3]:.2f}]{note}')
            log(f'저장함: {path}  -> camera_calib_tf 가 떠 있으면 바로 TF 에 적용 '
                '(아니면 lane_nav.launch.py 를 다시 켜면). 한 번 더 실행하면 이 값으로 확인')
        raise SystemExit


def main():
    rclpy.init()
    node = CheckCameraPose()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit, ExternalShutdownException):
        pass
    finally:
        time.sleep(1.0)                 # 마지막 상태(status)가 전달될 시간
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
