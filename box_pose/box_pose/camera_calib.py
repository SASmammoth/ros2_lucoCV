"""
카메라 장착 보정 (lane_nav check_camera_pose 가 저장한 파일)을 box_pose 에 적용.

check_camera_pose 가 잰 값은 ~/.ros/lane_nav/camera_calib.yaml 에 저장되고 lane_grid_node 가 씀.
같은 값을 상자 자세에도 써서 두 쪽이 같은 카메라 자세를 보게 함. 계산은 lane_nav 함수를 그대로 사용.

  camera_correction_deg [pitch, roll] : 카메라가 브래킷에 비뚤게 붙은 것 (optical 좌표, 렌즈 기준)
  mount_correction_deg  [x, y]        : pan 축 / 몸체 기울기. lane_nav 의 base_front 기준 회전이라
                                        box_pose 의 base_frame(base_link) 로 돌려서 적용

파일이 바뀌면(check_camera_pose 가 새로 저장) 다음 추정 때 다시 읽음 → 노드를 다시 켤 필요 없음.

lane_nav camera_calib_tf 가 보정을 TF 에 넣고 있으면(/camera_calib/applied enabled) node.py 가
여기 보정을 쓰지 않는다 (TF 가 이미 보정됨, 이중 보정 방지).
"""
import os

import numpy as np

try:
    from lane_nav import calib as lane_calib
    from lane_nav.calib_urdf import APPLIED_TOPIC, parse_applied
    from lane_nav.ros_util import lens_transform, mount_rotation
except ImportError:         # lane_nav 가 없으면 보정 없이 (URDF + camera_offset 만)
    lane_calib = None
    APPLIED_TOPIC = ''

    def parse_applied(text):
        return None


def apply_correction(T_base_optical, offset, camera_deg, mount_deg, R_base_mount):
    """
    카메라 TF(base ← 영상 frame_id 또는 optical_frame) → 보정한 base ← 컬러 렌즈 4x4.

    lane_nav.ros_util.corrected_camera 와 같은 식인데 mount 회전을 base 좌표로 옮김:
    M_base = R_bm · M · R_bmᵀ (R_bm: base ← mount 프레임 회전, lane_nav 는 base_front).
    """
    M = R_base_mount @ mount_rotation(mount_deg) @ R_base_mount.T
    T = T_base_optical.copy()
    T[:3, :3] = M @ T[:3, :3]
    return T @ lens_transform(offset, camera_deg)


class CameraCalib:
    """보정 파일을 읽고, 바뀌면 다시 읽음."""

    def __init__(self, path, params_yaml=''):
        self.path = os.path.expanduser(path)
        self.params_yaml = params_yaml      # lane_nav.yaml (보정 파일이 없을 때의 기본값)
        self.camera_deg = [0.0, 0.0]
        self.mount_deg = [0.0, 0.0]
        self.stamp = 'none'                 # 마지막으로 읽은 파일 상태 (mtime), 바뀌었는지 비교

    @property
    def available(self):
        return lane_calib is not None

    def refresh(self):
        """파일이 바뀌었으면 다시 읽음. 다시 읽었으면 True."""
        if lane_calib is None:
            return False
        try:
            stamp = os.stat(self.path).st_mtime_ns
        except OSError:
            stamp = None                    # 파일 없음 → lane_nav.yaml 값
        if stamp == self.stamp:
            return False
        self.stamp = stamp
        cur = lane_calib.current(self.params_yaml, self.path)
        self.camera_deg = cur['camera_correction_deg']
        self.mount_deg = cur['mount_correction_deg']
        return True

    def describe(self):
        src = self.path if self.stamp else f'{self.params_yaml} (보정 파일 없음)'
        return (f'camera_correction_deg {self.camera_deg}, '
                f'mount_correction_deg {self.mount_deg} ({src})')

    def apply(self, T_base_optical, offset, R_base_mount):
        return apply_correction(T_base_optical, offset, self.camera_deg, self.mount_deg,
                                R_base_mount)


def no_correction(T_base_optical, offset):
    """보정 없이 렌즈 위치만 (이전 box_pose 와 같음)."""
    T = T_base_optical.copy()
    T[:3, 3] += T[:3, :3] @ np.asarray(offset, float)
    return T
