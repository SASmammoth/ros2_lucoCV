"""바닥 투영 (명세 6장). ROS 의존 없음, numpy 입출력만.

좌표 약속
  - base: 로봇 기준 프레임. x = 진행 방향(카메라 쪽, luco 의 base_front), y = 왼쪽, z = 위.
    바닥 높이 z_floor (base_front/base_footprint 를 쓰면 0).
  - 카메라: ROS optical 프레임. x = 오른쪽, y = 아래, z = 앞(광축).
  - R_bc, t_bc: 카메라 → base 변환 (p_b = R_bc @ p_c + t_bc). TF 의 base ← camera_optical 과 같다.

깊이 값으로 점 위치를 만들지 않고 "픽셀 광선과 바닥 평면의 교점"을 쓴다.
깊이는 바닥이 맞는지 확인(높이 검사)하는 데만 쓴다. 먼 바닥은 깊이 노이즈가 크기 때문이다.
"""
import math

import cv2
import numpy as np


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


# optical 축을 base 축으로: optical x(오른쪽) = base -y, optical y(아래) = base -z, optical z(앞) = base +x
R_BODY_OPTICAL = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)


def camera_pose(x, y, z, pitch_deg, yaw_deg=0.0, roll_deg=0.0):
    """카메라 장착 값으로 (R_bc, t_bc) 를 만든다. 시뮬레이션·테스트용 (실제 로봇은 TF 를 쓴다).

    pitch_deg: 아래로 숙인 각도(+), yaw_deg: 왼쪽으로 돌린 각도(+), roll_deg: 광축 기준 회전.
    """
    r = (rot_z(math.radians(yaw_deg)) @ rot_y(math.radians(pitch_deg))
         @ rot_x(math.radians(roll_deg)))
    return r @ R_BODY_OPTICAL, np.array([x, y, z], dtype=float)


def intrinsics(width, height, fx, fy=None, cx=None, cy=None):
    """내부 파라미터 행렬 K."""
    fy = fx if fy is None else fy
    cx = (width - 1) / 2.0 if cx is None else cx
    cy = (height - 1) / 2.0 if cy is None else cy
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)


def pixel_rays(u, v, K, dist=None):
    """식 (1) 앞부분: 픽셀 (u, v) → 카메라 좌표 광선 d_c = [(u-cx)/fx, (v-cy)/fy, 1].

    dist(왜곡 계수)가 0 이 아니면 cv2.undistortPoints 로 먼저 편다.
    반환: (N, 3)
    """
    u = np.asarray(u, dtype=float).ravel()
    v = np.asarray(v, dtype=float).ravel()
    if dist is not None and np.any(np.abs(np.asarray(dist)) > 0):
        pts = np.stack([u, v], axis=1).reshape(-1, 1, 2)
        xn = cv2.undistortPoints(pts, K, np.asarray(dist, dtype=float)).reshape(-1, 2)
        return np.column_stack([xn, np.ones(len(u))])
    x = (u - K[0, 2]) / K[0, 0]
    y = (v - K[1, 2]) / K[1, 1]
    return np.column_stack([x, y, np.ones(len(u))])


def project_to_floor(u, v, K, R_bc, t_bc, z_floor=0.0, dist=None):
    """식 (1): 픽셀 광선과 바닥 평면 z = z_floor 의 교점 (base 좌표).

        d_b = R_bc · d_c ,  o_b = t_bc
        λ = (z_floor − o_b.z) / d_b.z      (d_b.z < 0 인 픽셀만: 아래를 향하는 광선)
        p_b = o_b + λ · d_b

    반환: p_b (N, 3), ok (N,) bool — ok 가 False 인 점의 p_b 값은 쓰지 않는다.
    """
    d_c = pixel_rays(u, v, K, dist)
    d_b = d_c @ R_bc.T
    dz = d_b[:, 2]
    ok = dz < -1e-6
    lam = np.zeros_like(dz)
    lam[ok] = (z_floor - t_bc[2]) / dz[ok]
    ok &= lam > 0
    p_b = t_bc[None, :] + lam[:, None] * d_b
    return p_b, ok


def floor_to_pixel(p_b, K, R_bc, t_bc):
    """base 좌표 점 → 픽셀 (u, v). 식 (1) 의 반대 방향. 카메라 앞에 있는 점만 front=True.

    반환: u (N,), v (N,), front (N,) bool, depth (N,) 광축 방향 거리 z_c [m]
    """
    p_b = np.asarray(p_b, dtype=float).reshape(-1, 3)
    p_c = (p_b - t_bc[None, :]) @ R_bc          # R_bc 의 역 = 전치 → (p - t) @ R
    z = p_c[:, 2]
    front = z > 1e-6
    zs = np.where(front, z, 1.0)
    u = K[0, 0] * p_c[:, 0] / zs + K[0, 2]
    v = K[1, 1] * p_c[:, 1] / zs + K[1, 2]
    return u, v, front, z


def height_keep(u, v, depth_m, K, R_bc, t_bc, z_floor=0.0, h_tol0=0.03, h_tol1=0.01):
    """식 (3) 높이 검사: 깊이로 만든 실제 3D 점이 바닥 높이인지.

        p_d = R_bc · (z · d_c) + t_bc ,  h = p_d.z − z_floor
        |h| > h_tol0 + h_tol1 · dist²  이면 버림 (dist = p_d 의 수평 거리)

    깊이가 0(없음)인 픽셀은 버리지 않는다 (테이프 반사로 구멍이 날 수 있음).
    반환: keep (N,) bool
    """
    z = np.asarray(depth_m, dtype=float).ravel()
    d_c = pixel_rays(u, v, K)
    p_d = (z[:, None] * d_c) @ R_bc.T + t_bc[None, :]
    h = p_d[:, 2] - z_floor
    dist2 = p_d[:, 0] ** 2 + p_d[:, 1] ** 2
    bad = (z > 0) & (np.abs(h) > h_tol0 + h_tol1 * dist2)
    return ~bad


def floor_depth(p_b, K, R_bc, t_bc):
    """바닥 점이 카메라에 찍힐 때의 깊이(광축 방향 z_c). 가림 검사에 쓴다."""
    return floor_to_pixel(p_b, K, R_bc, t_bc)[3]


def visible_floor(p_b, K, R_bc, t_bc, width, height, d_min, d_max,
                  margin=10, v_min=0.0, depth_img=None, depth_tol=0.05, depth_far=0.25):
    """바닥 점(base 좌표)이 지금 카메라에 "보이는지" (명세 7.1).

    - 영상 안 (가장자리 margin px, 위쪽 ROI v_min 아래)
    - 수평 거리 d_min ~ d_max
    - depth_img 가 있으면: 그 픽셀 깊이가 바닥보다 depth_tol 넘게 가까우면 물체에 가린 것 = "안 보임".
      멀게 나온 것은 가린 것이 아니므로 depth_far 까지 보인 것으로 침. D435 깊이가 먼 바닥(약 1.1 m)을
      5 ~ 9 cm 멀게 재서, 양쪽을 같게 보면 직각 코너 출구가 "못 본 곳"이 되어 경로가 짧아졌음 (2026-12-27).
      깊이가 0(없음)인 픽셀은 "안 보임". depth_img 가 None 이면 이 검사는 하지 않는다 (시뮬레이션).
    반환: (N,) bool
    """
    p_b = np.asarray(p_b, dtype=float).reshape(-1, 3)
    u, v, front, zc = floor_to_pixel(p_b, K, R_bc, t_bc)
    r = np.hypot(p_b[:, 0], p_b[:, 1])
    vis = (front & (u >= margin) & (u <= width - 1 - margin)
           & (v >= max(margin, v_min)) & (v <= height - 1 - margin)
           & (r >= d_min) & (r <= d_max))
    if depth_img is not None:
        iu = np.clip(np.round(u).astype(int), 0, width - 1)
        iv = np.clip(np.round(v).astype(int), 0, height - 1)
        d = np.asarray(depth_img, dtype=float)[iv, iu]
        vis &= (d > 0) & (d >= zc - depth_tol - 0.02 * zc * zc) & (d <= zc + depth_far)
    return vis


def se2_apply(x, y, yaw, pts):
    """2D 강체 변환 (식 (2) 의 바닥 버전): base xy → odom xy. pts (N, 2)."""
    c, s = math.cos(yaw), math.sin(yaw)
    pts = np.asarray(pts, dtype=float).reshape(-1, 2)
    return np.column_stack([x + c * pts[:, 0] - s * pts[:, 1], y + s * pts[:, 0] + c * pts[:, 1]])


def se2_inverse_apply(x, y, yaw, pts):
    """odom xy → base xy."""
    c, s = math.cos(yaw), math.sin(yaw)
    pts = np.asarray(pts, dtype=float).reshape(-1, 2)
    dx, dy = pts[:, 0] - x, pts[:, 1] - y
    return np.column_stack([c * dx + s * dy, -s * dx + c * dy])


def fit_floor_plane(points_c):
    """카메라 좌표 3D 점(깊이로 만든 바닥 점들)에 평면을 맞춰 카메라 높이·피치·롤을 구한다 (장착 보정용).

    반환: dict(normal, height, pitch_deg, roll_deg). normal 은 카메라 좌표에서 바닥 위쪽 방향.
    pitch_deg 는 카메라 광축이 수평에서 아래로 숙인 각, roll_deg 는 광축 기준 기울기.
    """
    p = np.asarray(points_c, dtype=float).reshape(-1, 3)
    c = p.mean(axis=0)
    _, _, vt = np.linalg.svd(p - c, full_matrices=False)
    n = vt[2]
    if n[1] > 0:            # optical y 는 아래쪽 → 바닥 위쪽 법선은 y 성분이 음수
        n = -n
    height = float(-n @ c)
    # 숙인 카메라에서 위쪽 법선 = (0, -cosθ, -sinθ) (optical 좌표) → θ = asin(−n.z)
    pitch = math.degrees(math.asin(np.clip(-n[2], -1, 1)))
    roll = math.degrees(math.atan2(n[0], -n[1]))
    return {'normal': n, 'height': height, 'pitch_deg': pitch, 'roll_deg': roll}


def obstacle_points(depth_m, K, R_bc, t_bc, z_floor=0.0, stride=6, h_min=0.06, h_k=0.02, h_max=0.7,
                    max_range=2.0, body_box=None):
    """깊이 영상 → base 좌표 3D 점 중 장애물 (N, 3) float32.

    바닥 위 높이 h 가  h_min + h_k·dist² < h < h_max  (dist = 수평 거리, 멀수록 깊이 오차가 커서 기준을 올림),
    수평 거리 < max_range, body_box [x0, x1, y0, y1] (base) 안이 아닌 점. 깊이 0(없음)은 버림.
    """
    z = depth_m[::stride, ::stride]
    vv, uu = np.mgrid[0:depth_m.shape[0]:stride, 0:depth_m.shape[1]:stride]
    ok = (z > 0.15) & (z < max_range * 2.0)
    if not ok.any():
        return np.zeros((0, 3), np.float32)
    pts = (z[ok][:, None] * pixel_rays(uu[ok], vv[ok], K)) @ R_bc.T + t_bc[None, :]
    dist2 = pts[:, 0] ** 2 + pts[:, 1] ** 2
    h = pts[:, 2] - z_floor
    keep = (h > h_min + h_k * dist2) & (h < h_max) & (dist2 < max_range ** 2)
    if body_box is not None:
        x0, x1, y0, y1 = body_box
        keep &= ~((pts[:, 0] > x0) & (pts[:, 0] < x1) & (pts[:, 1] > y0) & (pts[:, 1] < y1))
    return pts[keep].astype(np.float32)
