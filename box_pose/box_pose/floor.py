"""
바닥 면으로 카메라 자세 보정 (ROS 의존 없음). 손목 카메라처럼 팔 끝에 달려 팔 오차가 쌓이는 카메라용.

바닥은 base 좌표에서 z = floor_z 인 수평면이라는 것을 알고 있으므로, 프레임마다 깊이에서 바닥 면을 찾아
카메라의 기울기 2개(앞뒤·좌우)와 높이를 바로잡는다. 좌우 회전(yaw)과 수평 위치(x, y)는 바닥으로 알 수 없어
그대로 둔다. 매 프레임 새로 구하므로 팔이 움직여 오차가 바뀌어도 따라간다 (이전 값은 쓰지 않음).

바닥인지 가리는 조건 (모두 맞아야 보정, 아니면 TF 그대로):
  1. 상자 검출 마스크(조금 넓힌 것) 밖의 픽셀만 씀
  2. 지금 TF 로 옮겼을 때 바닥 높이 ± band 안에 있는 점만 후보 (TF 오차는 몇 도 / 몇 cm 라 바닥은 이 안에 있음)
  3. 후보에서 RANSAC 으로 평면을 찾고, 법선이 수직에서 max_tilt_deg 안이어야 함 (벽·상자 옆면 제외)
  4. 평면 점이 min_points 이상, 후보의 min_ratio 이상 (넓게 퍼진 큰 면 = 바닥)
  5. 보정량이 기울기 max_tilt_deg, 높이 max_shift 안 (그보다 크면 바닥이 아닌 다른 면으로 봄)
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class FloorParams:
    band: float = 0.08              # 바닥 후보: 지금 TF 기준 바닥 높이 ± band (m)
    inlier_dist: float = 0.01       # 평면 inlier 거리 (m)
    max_tilt_deg: float = 10.0      # 이보다 많이 기운 면 / 큰 보정은 바닥으로 안 봄
    max_shift: float = 0.08         # 높이 보정 한도 (m)
    min_points: int = 400           # 평면 점 최소 개수 (stride 로 줄인 뒤)
    min_ratio: float = 0.5          # 후보 중 평면 점 비율 최소
    stride: int = 4                 # 픽셀 간격
    mask_margin_px: int = 15        # 검출 마스크를 이만큼 넓혀 뺌
    iters: int = 150


@dataclass
class FloorFix:
    ok: bool
    reason: str = ''
    tilt_deg: float = 0.0           # 바로잡은 기울기
    dz: float = 0.0                 # 바로잡은 높이 (m, + 면 카메라를 올림)
    n_points: int = 0

    def describe(self):
        if not self.ok:
            return f'바닥 보정 안 함 ({self.reason})'
        return f'바닥 보정 기울기 {self.tilt_deg:.1f}° 높이 {self.dz * 100:+.1f} cm ({self.n_points}점)'


def rotation_between(a, b):
    """단위 벡터 a 를 b 로 돌리는 최소 회전 (3×3)."""
    v = np.cross(a, b)
    s, c = np.linalg.norm(v), float(a @ b)
    if s < 1e-12:
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / s ** 2)


def fit_plane(points, params, rng):
    """RANSAC + 최소제곱. (법선(위쪽 +z 로), 중심, inlier 마스크) 또는 None."""
    cos_max = np.cos(np.deg2rad(params.max_tilt_deg))
    best = None
    for _ in range(params.iters):
        s = points[rng.choice(len(points), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n /= norm
        if abs(n[2]) < cos_max:                 # 수평면이 아님
            continue
        inl = np.abs((points - s[0]) @ n) < params.inlier_dist
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None:
        return None
    q = points[best]
    c = q.mean(axis=0)
    n = np.linalg.svd(q - c, full_matrices=False)[2][2]
    if n[2] < 0:
        n = -n
    return n, c, best


def floor_correction(depth, k, T, floor_z, masks=(), params=FloorParams(), depth_scale=0.001,
                     max_range=2.0, seed=0):
    """
    depth (H×W), k = (fx, fy, cx, cy), T: base ← 카메라 optical (4×4), masks: 상자 검출 마스크들.

    반환 (보정한 T, FloorFix). 바닥을 못 찾으면 T 그대로.
    보정은 카메라 위치를 중심으로 돌리고(기울기) 위아래로 옮김(높이): 카메라 자세 오차를 고치는 것.
    """
    h, w = depth.shape
    keep = np.ones((h, w), bool)
    if len(masks):
        union = np.zeros((h, w), np.uint8)
        for m in masks:
            union |= m.astype(np.uint8)
        if params.mask_margin_px > 0:
            size = 2 * params.mask_margin_px + 1
            union = cv2.dilate(union, np.ones((size, size), np.uint8))
        keep = union == 0
    st = params.stride
    v, u = np.mgrid[0:h:st, 0:w:st]
    z = depth[v, u].astype(np.float64) * depth_scale
    ok = (z > 0) & (z <= max_range) & keep[v, u]
    u, v, z = u[ok], v[ok], z[ok]
    fx, fy, cx, cy = k
    cam = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], axis=1)
    pts = cam @ T[:3, :3].T + T[:3, 3]
    cand = pts[np.abs(pts[:, 2] - floor_z) < params.band]
    if len(cand) < params.min_points:
        return T, FloorFix(False, f'바닥 후보 {len(cand)}점 < {params.min_points}')
    found = fit_plane(cand, params, np.random.default_rng(seed))
    if found is None:
        return T, FloorFix(False, '수평면 없음')
    n, c, inl = found
    n_in = int(inl.sum())
    if n_in < params.min_points or n_in < params.min_ratio * len(cand):
        return T, FloorFix(False, f'바닥 평면 점 {n_in}/{len(cand)} 부족', n_points=n_in)
    tilt = float(np.degrees(np.arccos(np.clip(n[2], -1.0, 1.0))))
    Rc = rotation_between(n, np.array([0.0, 0.0, 1.0]))
    t = T[:3, 3]
    c_new = Rc @ (c - t) + t                    # 카메라 둘레로 돌린 뒤 바닥 중심
    dz = float(floor_z - c_new[2])
    if tilt > params.max_tilt_deg or abs(dz) > params.max_shift:
        return T, FloorFix(False, f'보정량이 큼 (기울기 {tilt:.1f}°, 높이 {dz * 100:+.1f} cm)',
                           tilt, dz, n_in)
    out = T.copy()
    out[:3, :3] = Rc @ T[:3, :3]
    out[2, 3] += dz
    return out, FloorFix(True, '', tilt, dz, n_in)
