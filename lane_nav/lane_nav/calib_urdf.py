"""카메라 장착 보정을 URDF 관절에 넣기 (camera_calib_tf 가 씀). ROS 의존 없음.

보정을 TF 에 넣으면 RViz · 점군 · 모든 노드가 같은 보정된 카메라 자세를 본다.

  mount_correction_deg  → camera_pan_joint 원점 회전 (pan 축 / 몸체 기울기, pan 앞에 곱함)
  camera_correction_deg → head_camera_joint 원점 회전 (카메라가 브래킷에 비뚤게 붙은 것, 렌즈 좌표 기준)

lane_nav 식(ros_util.corrected_camera)과 회전은 같다:  R' = M · R(pan) · C
  M = mount_rotation(mount_deg)  : base_front 기준 → base_link 로 돌려서 (base_front 는 yaw 180°)
  C = lens_transform 의 회전     : optical 좌표 기준 → head_camera_link 좌표로 옮겨서
위치는 회전 중심만 다르다 (렌즈 대신 관절 원점, 차이 수 mm 이하).

보정한 URDF 에는 원래 관절 각도를 주석으로 남겨, 노드가 다시 떠도 원래 URDF 를 되찾는다.
"""
import json
import math
import xml.etree.ElementTree as ET

import numpy as np

from .ros_util import lens_transform, mount_rotation

APPLIED_TOPIC = '/camera_calib/applied'     # std_msgs/String JSON, transient local
STATUS_TOPIC = '/camera_calib/status'       # check_camera_pose 진행 / 결과 (String, transient local)
MARKER = 'camera_calib_tf original '


def rot(axis, a):
    c, s = math.cos(a), math.sin(a)
    if axis == 'x':
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 'y':
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rpy_to_matrix(r, p, y):
    """URDF rpy (고정축 x → y → z) → 3x3."""
    return rot('z', y) @ rot('y', p) @ rot('x', r)


def matrix_to_rpy(R):
    p = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    if abs(math.cos(p)) < 1e-9:             # 짐벌 락: roll 을 0 으로
        return 0.0, p, math.atan2(-R[0, 1], R[1, 1])
    return math.atan2(R[2, 1], R[2, 2]), p, math.atan2(R[1, 0], R[0, 0])


def camera_rotation(camera_deg):
    """optical 좌표 기준 보정 회전 C (lens_transform 과 같음)."""
    return lens_transform([0.0, 0.0, 0.0], camera_deg)[:3, :3]


def parse(xml_text):
    """URDF 문자열 → ElementTree root (주석 유지)."""
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    return ET.fromstring(xml_text, parser=parser)


def joint(root, name):
    j = root.find(f"joint[@name='{name}']")
    if j is None:
        raise KeyError(f'URDF 에 관절 {name} 없음')
    return j


def origin_rpy(j):
    o = j.find('origin')
    if o is None:
        return 0.0, 0.0, 0.0
    return tuple(float(v) for v in o.get('rpy', '0 0 0').split())


def set_origin_rpy(j, rpy):
    o = j.find('origin')
    if o is None:
        o = ET.SubElement(j, 'origin', xyz='0 0 0')
    o.set('rpy', ' '.join(f'{v:.9f}' for v in rpy))


def rotation_from(root, base_link, link):
    """base_link ← link 회전 (고정 관절 원점만 곱함, 움직이는 관절은 0 으로 봄)."""
    by_child = {j.find('child').get('link'): j for j in root.findall('joint')}
    R = np.eye(3)
    while link != base_link:
        j = by_child.get(link)
        if j is None:
            raise KeyError(f'{link} 에서 {base_link} 로 가는 관절 없음')
        R = rpy_to_matrix(*origin_rpy(j)) @ R
        link = j.find('parent').get('link')
    return R


def original_urdf(xml_text):
    """보정된 URDF(주석 표시)면 원래 관절 각도로 되돌린 문자열, 아니면 그대로. (원래 URDF, 보정돼 있었나)."""
    root = parse(xml_text)
    for c in list(root):
        if c.tag is ET.Comment and (c.text or '').strip().startswith(MARKER.strip()):
            saved = json.loads(c.text.strip()[len(MARKER.strip()):])
            for name, rpy in saved.items():            # 원래 문자열 그대로 (정밀도 유지)
                o = joint(root, name).find('origin')
                if o is not None:
                    o.set('rpy', rpy)
            root.remove(c)
            return ET.tostring(root, encoding='unicode'), True
    return xml_text, False


def corrected_urdf(xml_text, camera_deg, mount_deg, mount_joint='camera_pan_joint',
                   camera_joint='head_camera_joint', optical_joint='head_camera_optical_joint',
                   base_link='base_link', mount_frame_yaw_deg=180.0):
    """원래 URDF + 보정 → 보정한 URDF 문자열 (원래 각도를 주석으로)."""
    root = parse(xml_text)
    jm, jc, jo = joint(root, mount_joint), joint(root, camera_joint), joint(root, optical_joint)
    if jm.find('origin') is None or jc.find('origin') is None:
        raise KeyError(f'{mount_joint} / {camera_joint} 에 origin 없음')
    saved = {mount_joint: jm.find('origin').get('rpy', '0 0 0'),
             camera_joint: jc.find('origin').get('rpy', '0 0 0')}

    # mount: R_bO' = M_b · R_bO  (O = pan 관절 원점 프레임)
    yaw = rot('z', math.radians(mount_frame_yaw_deg))      # base_link ← base_front
    M_b = yaw @ mount_rotation(mount_deg) @ yaw.T
    R_bP = rotation_from(root, base_link, jm.find('parent').get('link'))
    R_PO = rpy_to_matrix(*origin_rpy(jm))
    set_origin_rpy(jm, matrix_to_rpy(R_bP.T @ M_b @ R_bP @ R_PO))

    # camera: R_optical' = R_optical · C  →  head_camera_joint 원점에 R_co · C · R_coᵀ
    R_pc = rpy_to_matrix(*origin_rpy(jc))
    R_co = rpy_to_matrix(*origin_rpy(jo))
    set_origin_rpy(jc, matrix_to_rpy(R_pc @ R_co @ camera_rotation(camera_deg) @ R_co.T))

    root.insert(0, ET.Comment(' ' + MARKER + json.dumps(saved) + ' '))
    return ET.tostring(root, encoding='unicode')


def parse_applied(text):
    """/camera_calib/applied 메시지 → dict (enabled, camera_correction_deg, mount_correction_deg)."""
    try:
        d = json.loads(text)
        return {'enabled': bool(d.get('enabled')),
                'camera_correction_deg': [float(v) for v in d['camera_correction_deg']],
                'mount_correction_deg': [float(v) for v in d['mount_correction_deg']]}
    except (ValueError, KeyError, TypeError):
        return None


def undo_correction(T_base_optical, camera_deg, mount_deg):
    """보정된 TF(base_front ← optical) → 보정 전 자세 (회전만 되돌림: R = Mᵀ R' Cᵀ).

    check_camera_pose 가 보정 전 URDF 기준으로 재기 위해 씀. 위치는 그대로 (차이 수 mm 이하).
    """
    T = np.array(T_base_optical, float).copy()
    T[:3, :3] = mount_rotation(mount_deg).T @ T[:3, :3] @ camera_rotation(camera_deg).T
    return T
