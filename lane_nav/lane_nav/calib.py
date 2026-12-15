"""카메라 장착 보정값 파일 (로봇마다 다른 값이라 저장소 밖에 둔다).

check_camera_pose 가 잰 값을 여기에 저장하고, lane_nav.launch.py 가 lane_nav.yaml 다음에 읽어서 덮어쓴다.
파일이 없으면 lane_nav.yaml 의 camera_correction_deg / mount_correction_deg 를 그대로 쓴다.

기본 위치: ~/.ros/lane_nav/camera_calib.yaml (환경 변수 LANE_NAV_CALIB 로 바꿀 수 있음)
"""
import os
import time

import yaml

KEYS = ('camera_correction_deg', 'mount_correction_deg')


def default_path():
    """보정 파일 경로 (LANE_NAV_CALIB 가 있으면 그 값)."""
    return os.path.expanduser(os.environ.get('LANE_NAV_CALIB', '~/.ros/lane_nav/camera_calib.yaml'))


def _grid_params(path):
    """yaml 의 lane_grid_node 파라미터 (없거나 못 읽으면 {})."""
    try:
        with open(path) as f:
            return yaml.safe_load(f)['lane_grid_node']['ros__parameters'] or {}
    except (OSError, KeyError, TypeError, yaml.YAMLError):
        return {}


def load(path):
    """보정값 {'camera_correction_deg': [p, r], 'mount_correction_deg': [x, y]} 중 파일에 있는 것만."""
    p = _grid_params(path)
    return {k: [float(v) for v in p[k]] for k in KEYS if k in p and len(p[k]) == 2}


def current(params_yaml, calib_path):
    """lane_grid_node 가 실제로 쓰는 보정값: lane_nav.yaml 위에 보정 파일을 덮어쓴 결과 (없는 값은 0)."""
    out = {k: [0.0, 0.0] for k in KEYS}
    out.update(load(params_yaml))
    out.update(load(calib_path))
    return out


def save(path, camera_deg, mount_deg, note=''):
    """보정값을 ros2 파라미터 파일 형식으로 저장 (임시 파일에 쓰고 바꿔치기). 저장한 경로를 돌려준다."""
    path = os.path.expanduser(path)
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    lines = [
        '# check_camera_pose 가 자동으로 저장한 카메라 장착 보정값 (lane_nav.launch.py 가 lane_nav.yaml 다음에 읽음)',
        f'# {time.strftime("%Y-%m-%d %H:%M:%S")} {note}'.rstrip(),
        '# 지우면 lane_nav.yaml 의 값으로 돌아간다',
        'lane_grid_node:',
        '  ros__parameters:',
        f'    camera_correction_deg: [{camera_deg[0]:.2f}, {camera_deg[1]:.2f}]',
        f'    mount_correction_deg: [{mount_deg[0]:.2f}, {mount_deg[1]:.2f}]',
        '',
    ]
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        f.write('\n'.join(lines))
    os.replace(tmp, path)
    return path
