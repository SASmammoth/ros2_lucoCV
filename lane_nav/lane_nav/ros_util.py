"""ROS 메시지 ↔ numpy 변환 (cv_bridge 없이). ROS 의존 코드는 노드 쪽에만 둔다."""
import math

import numpy as np


def image_to_numpy(msg):
    """sensor_msgs/Image → numpy. bgr8 / rgb8 → BGR uint8 (H, W, 3), 16UC1 → uint16 (H, W) mm."""
    enc = msg.encoding.lower()
    if enc in ('bgr8', 'rgb8'):
        a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
        a = a.reshape(msg.height, msg.width, 3)
        return a[..., ::-1].copy() if enc == 'rgb8' else a.copy()
    if enc in ('16uc1', 'mono16'):
        dt = np.dtype('>u2') if msg.is_bigendian else np.dtype('<u2')
        a = np.frombuffer(msg.data, dt).reshape(msg.height, msg.step // 2)[:, :msg.width]
        return a.astype(np.uint16)
    if enc == '32fc1':
        a = np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.step // 4)[:, :msg.width]
        return (a * 1000.0).astype(np.uint16)      # m → mm
    raise ValueError(f'지원하지 않는 영상 인코딩: {msg.encoding}')


def quat_to_matrix(x, y, z, w):
    """쿼터니언 → 3x3 회전 행렬."""
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def transform_to_matrix(tf_msg):
    """geometry_msgs/TransformStamped → 4x4 (부모 ← 자식)."""
    t = tf_msg.transform.translation
    q = tf_msg.transform.rotation
    m = np.eye(4)
    m[:3, :3] = quat_to_matrix(q.x, q.y, q.z, q.w)
    m[:3, 3] = [t.x, t.y, t.z]
    return m


def planar_pose(m):
    """4x4 → (x, y, yaw). 바닥 평면 위 자세."""
    return float(m[0, 3]), float(m[1, 3]), math.atan2(m[1, 0], m[0, 0])


def yaw_to_quat(yaw):
    """yaw → (x, y, z, w)."""
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)


def lens_transform(offset, correction_deg=(0.0, 0.0)):
    """optical_frame(URDF) → 컬러 렌즈 4x4: 위치 offset (optical 좌표 m) + 장착 각도 보정.

    correction_deg = [pitch, roll] (deg): optical x 축(오른쪽) 기준 회전, 광축(z) 기준 회전.
    URDF 카메라 각도가 실제와 다를 때 check_camera_pose 가 계산해 준 값을 넣는다.
    """
    p, r = (math.radians(v) for v in correction_deg)
    cp, sp, cr, sr = math.cos(p), math.sin(p), math.cos(r), math.sin(r)
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    m = np.eye(4)
    m[:3, :3] = rx @ rz
    m[:3, 3] = offset
    return m
