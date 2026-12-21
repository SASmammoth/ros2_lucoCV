"""
손목 카메라로 victim box 를 위에서 내려다볼 때의 자세 추정 (ROS 의존 없음). node.py ~/estimate_top 이 사용.

YOLO 검출 없이 깊이 영상 전체를 씀: 일정 높이 아래로 내려오면 화면 대부분이 상자이기 때문.
  1. 바닥 보정(floor.py): 상자 안쪽 바닥 / 주변 바닥 면으로 카메라 기울기·높이를 바로잡음
  2. 화면 전체 점 → base 좌표 → 바닥 점 제거 (cloud.preprocess)
  3. 열린 상자 + 열십자 칸막이 SDF 로 fit_box. 카메라 바로 아래(광축이 상자 윗면 높이와 만나는 점)를
     여러 θ 로 추가 시작점에 넣음 (상자가 화면을 넘쳐 minAreaRect 가 틀리는 경우 대비)
  4. 결과를 그리퍼 기준으로 바꿈: 팔 관절 TF 는 오차가 있지만 그리퍼 ← 카메라는 고정이므로,
     카메라가 본 상자 중심을 그리퍼(TCP) 기준 오프셋으로 주면 팔을 움직이기 더 좋음
"""
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from .box_fit import fit_box, FitParams, wrap
from .cloud import preprocess, transform
from .floor import floor_correction, FloorFix, FloorParams
from .symmetry import normalize


@dataclass
class TopParams:
    divider_h: float = 0.15         # 열십자 칸막이 높이 (위에서 보면 잘 보임)
    divider_t: float = 0.005
    top_cut: float = 0.0            # 헤진 윗부분 버림 (m). 0 = 안 버림
    stride: int = 2                 # 화면 전체에서 이 픽셀 간격으로 점을 씀
    max_range: float = 1.2          # 이보다 먼 점은 버림 (m)
    yaw_seeds_deg: tuple = (-30.0, 0.0, 30.0)   # 카메라 바로 아래 시작점의 θ 들
    floor: FloorParams = field(default_factory=lambda: FloorParams(
        band=0.06, min_ratio=0.3, mask_margin_px=0))


@dataclass
class TopResult:
    beta: np.ndarray                # base 좌표 (x, y, θ)
    rms: float
    n_points: int
    ok: bool
    reason: str
    points: np.ndarray              # 최적화에 쓴 점 (base)
    T: np.ndarray                   # 바닥 보정한 base ← 카메라 optical
    fix: FloorFix


def full_points(depth, k, depth_scale=0.001, max_range=1.2, stride=2):
    """깊이 영상 전체 → 카메라 optical 좌표 점 (stride 픽셀 간격)."""
    h, w = depth.shape
    v, u = np.mgrid[0:h:stride, 0:w:stride]
    z = depth[v, u].astype(np.float64) * depth_scale
    ok = (z > 0) & (z <= max_range)
    u, v, z = u[ok], v[ok], z[ok]
    fx, fy, cx, cy = k
    return np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], axis=1)


def top_spec(spec, params):
    """위에서 볼 때 쓰는 상자 모델: 열린 상자 + 칸막이."""
    return replace(spec, open=True, divider_h=params.divider_h, divider_t=params.divider_t,
                   top_cut=params.top_cut)


def under_camera(T, z):
    """카메라 광축이 높이 z 평면과 만나는 점 (x, y). 광축이 거의 수평이면 카메라 바로 아래."""
    o, d = T[:3, 3], T[:3, 2]
    if d[2] > -0.2:
        return o[:2].copy()
    return (o + d * (z - o[2]) / d[2])[:2]


def estimate_top(depth, k, T, spec, fit_params=FitParams(), params=TopParams(),
                 depth_scale=0.001, z_floor=0.015, max_points=2000):
    """
    depth (H×W), k = (fx, fy, cx, cy), T: base ← 카메라 optical (TF 그대로).

    spec 은 상자 치수(BoxSpec), 칸막이 / top_cut 은 params 값으로 바꿔서 씀. 점이 모자라면 None.
    """
    spec = top_spec(spec, params)
    floor_z = fit_params.floor_z
    # 바닥 면: 상자 안쪽 바닥(floor_z + floor_t)과 주변 바닥(floor_z)이 5 mm 차이라 안쪽 바닥 기준
    T, fix = floor_correction(depth, k, T, floor_z + spec.floor_t, (), params.floor, depth_scale,
                              params.max_range)
    cam = full_points(depth, k, depth_scale, params.max_range, params.stride)
    pts = preprocess(transform(cam, T), spec, floor_z, z_floor, max_points)
    c = under_camera(T, floor_z + spec.H)
    seeds = [np.array([c[0], c[1], np.deg2rad(a)]) for a in params.yaw_seeds_deg]
    res = fit_box(pts, T[:2, 3], spec, fit_params, seeds)
    if res is None:
        return None
    res.beta[2] = normalize(res.beta[2], 4)     # 정사각 + 열십자: 90° 대칭
    return TopResult(res.beta, res.rms, res.n_points, res.ok, res.reason, pts, T, fix)


def gripper_offset(beta, spec, floor_z, T_base_cam, T_grip_cam, tcp=(0.0, 0.0, 0.0)):
    """
    상자 윗면 가운데를 그리퍼 기준으로: (TCP → 윗면 가운데 벡터 (그리퍼 축, m), 상자 yaw (rad)).

    T_base_cam: 바닥 보정한 base ← 카메라, T_grip_cam: 그리퍼 ← 카메라 (URDF 고정).
    yaw: 상자 변 방향을 그리퍼 y-z 면(접근축 −x 에 수직)에서 잰 각도, +y 에서 +z 쪽이 +. ±45° 로.
    """
    x, y, th = beta
    top = np.array([x, y, floor_z + spec.H])
    R_gb = T_grip_cam[:3, :3] @ T_base_cam[:3, :3].T     # 그리퍼 ← base 회전 (카메라를 거쳐)
    p_cam = T_base_cam[:3, :3].T @ (top - T_base_cam[:3, 3])
    p_grip = T_grip_cam[:3, :3] @ p_cam + T_grip_cam[:3, 3]
    edge = R_gb @ np.array([np.cos(th), np.sin(th), 0.0])
    yaw = normalize(wrap(np.arctan2(edge[2], edge[1])), 4)
    return p_grip - np.asarray(tcp, float), float(yaw)


def approach_hit(T_base_cam, T_grip_cam, tcp, z, axis=(-1.0, 0.0, 0.0)):
    """
    그리퍼 접근축(TCP 에서 axis 방향, 그리퍼 좌표)이 높이 z 평면과 만나는 점 (base). 수평에 가까우면 None.

    상자 윗면 높이를 주면 "지금 그대로 내리면 닿는 곳" → 상자 가운데와의 차이가 옆으로 옮길 양.
    """
    T_base_grip = T_base_cam @ np.linalg.inv(T_grip_cam)
    o = T_base_grip[:3, :3] @ np.asarray(tcp, float) + T_base_grip[:3, 3]
    d = T_base_grip[:3, :3] @ np.asarray(axis, float)
    if d[2] > -0.2:
        return None
    return o + d * (z - o[2]) / d[2]


def project(points, T, k):
    """base 점들 → 영상 픽셀 (N×2 int). 카메라 뒤(z < 5 cm) 점이 있으면 None."""
    cam = (np.atleast_2d(points) - T[:3, 3]) @ T[:3, :3]
    if np.any(cam[:, 2] < 0.05):
        return None
    fx, fy, cx, cy = k
    return np.round(np.stack([cam[:, 0] / cam[:, 2] * fx + cx,
                              cam[:, 1] / cam[:, 2] * fy + cy], axis=1)).astype(int)


def draw_top(img, beta, spec, floor_z, T, k, aim=None, lines=(), ok=True):
    """
    위에서 본 결과를 영상에 그림 (모니터 CAM_ARM 칸용).

    상자 와이어(주황 / NG 빨강), 칸막이 윗선, 윗면 가운데(+), aim(접근축이 윗면 높이에 닿는 곳, 하늘색 ○)
    에서 가운데로 화살표, 왼쪽 위에 lines 글자.
    """
    color = (0, 160, 255) if ok else (0, 0, 255)
    x, y, th = beta
    c, s = np.cos(th), np.sin(th)
    R = np.array([[c, -s], [s, c]])

    def to_base(local_xy, z):
        xy = np.atleast_2d(local_xy) @ R.T + [x, y]
        return np.column_stack([xy, np.full(len(xy), z)])

    half = np.array([spec.L, spec.W]) / 2
    sq = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * half
    for z in (floor_z, floor_z + spec.H):
        px = project(to_base(sq, z), T, k)
        if px is not None:
            cv2.polylines(img, [px.reshape(-1, 1, 2)], True, color, 2 if z > floor_z else 1)
    if spec.divider_h > 0:                      # 칸막이 윗선 (열십자)
        zd = floor_z + spec.floor_t + spec.divider_h
        inner = half - spec.wall_t
        for a, b in (([inner[0], 0], [-inner[0], 0]), ([0, inner[1]], [0, -inner[1]])):
            px = project(to_base([a, b], zd), T, k)
            if px is not None:
                cv2.line(img, tuple(px[0]), tuple(px[1]), color, 1, cv2.LINE_AA)
    top = to_base([0.0, 0.0], floor_z + spec.H)
    pc = project(top, T, k)
    if pc is not None:
        cv2.drawMarker(img, tuple(pc[0]), color, cv2.MARKER_CROSS, 30, 2)
    if aim is not None:
        pa = project(aim, T, k)
        if pa is not None:
            cv2.circle(img, tuple(pa[0]), 12, (255, 200, 0), 2, cv2.LINE_AA)
            if pc is not None and np.hypot(*(pc[0] - pa[0])) > 4:
                cv2.arrowedLine(img, tuple(pa[0]), tuple(pc[0]), (255, 200, 0), 2, cv2.LINE_AA,
                                tipLength=0.15)
    scale = img.shape[1] / 640                  # 모니터 칸에서 작아지므로 크게 (640 폭 기준 1.0)
    for i, text in enumerate(lines):
        org = (int(10 * scale), int((36 + 38 * i) * scale))
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), int(5 * scale),
                    cv2.LINE_AA)
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255),
                    max(1, int(2 * scale)), cv2.LINE_AA)
    return img
