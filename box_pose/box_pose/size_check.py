"""
YOLO 검출의 실제 크기 검사 (ROS 의존 없음). 합판 배경, 크기가 다른 통처럼 상자가 아닌 것을 추정 전에 거름.

마스크 안 깊이 점 전체를 base 좌표로 옮겨 가로·세로 길이를 재고 상자 치수와 비교한다.
추정용 전처리(cloud.preprocess)는 중앙에서 먼 점을 버려 큰 합판도 상자만 하게 잘리므로, 자르기 전 점으로 잰다.
피팅은 한 면만 맞아도 ok 가 되므로(작은 통의 앞면이 30 cm 상자 앞면에 붙음) 크기는 여기서만 가려진다.

  크다       : 바닥과 나란한 길이 또는 높이 > 치수 × (1 + tol) + margin
  높이 있다  : 가장 높은 점이 바닥에서 H + top_margin 보다 위 (벽 위쪽)
  바닥이다   : 깊이는 있는데 바닥보다 높은 점이 거의 없음, 또는 윗면 높이나 위아래 길이 < H × low_ratio
  작다       : 바닥과 나란한 길이 < 치수 × min_ratio. 상자는 볼록해서 보이는 면은 한 변이 다 보이므로
               화면 끝에서 그 변이 잘린 경우만 빼고 항상 검사 (잘렸으면 known = False, 통과)
  (작다·낮다는 trust_range 안에서만)
  낮다       : 윗면 높이와 위아래 길이가 모두 < H × min_height_ratio. 폭이 잘려도 윗면이 보이면 검사
               (윗면이 화면 끝에서 잘린 경우만 안 함)

길이는 위에서 본 1 cm 격자에서 이어진 가장 큰 덩어리로 잰다: 마스크 가장자리로 새어 들어온 먼 배경 점은
덩어리가 달라 빠지고, 비스듬해서 점이 적은 면도 길이가 줄지 않는다.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from .cloud import mask_to_points, transform


@dataclass
class SizeParams:
    tol: float = 0.4            # 치수보다 이 비율까지 큰 것은 허용 (움직이는 중에는 30 cm 가 39 cm 로도 재짐)
    margin: float = 0.02        # 더하는 여유 (m, 깊이 잡음)
    top_margin: float = 0.10    # 윗면 높이 여유 (m, 카메라 기울기·높이 오차)
    min_ratio: float = 0.85     # 보이는 변의 길이가 치수의 이 비율보다 작으면 거름
    min_height_ratio: float = 0.85  # 윗면 높이가 H 의 이 비율보다 작으면 거름
    low_ratio: float = 0.2      # 윗면 높이나 위아래 길이가 H 의 이 비율보다 작으면 바닥 (잘려 보여도 거름)
    pct: float = 3.0            # 높이를 잴 때 위아래에서 버리는 점 비율 (%)
    cell: float = 0.01          # 덩어리를 찾는 격자 (m)
    min_points: int = 50        # 이보다 적으면 판단 안 함 (추정 쪽 min_points 가 거름)
    max_range: float = 6.0      # 크기를 잴 때 쓰는 최대 거리 (m)
    trust_range: float = 2.0    # 이보다 멀면 작다 / 낮다고 거르지 않음 (마스크 침식·깊이 잡음으로 작게 재짐)
    max_points: int = 10000


@dataclass
class SizeResult:
    ok: bool
    reason: str = ''
    width: float = 0.0          # 바닥과 나란한 길이 (m)
    height: float = 0.0         # 위아래 길이 (m)
    top: float = 0.0            # 바닥에서 가장 높은 점까지 (m)
    known: bool = False         # 폭을 끝까지 봤음. False 면 화면 끝에서 잘려 작은지는 확인 못 함
    center: tuple = None        # 위에서 본 가운데 (base x, y)
    decisive: bool = False      # 크기가 다른 물체가 확실함 (바닥·잘린 조각이라 거른 것은 False)


def largest_blob(xy, cell):
    """위에서 본 격자에서 (한 칸까지 떨어진 것은 이어서) 점이 가장 많은 덩어리의 점 (bool)."""
    ij = np.floor((xy - xy.min(axis=0)) / cell).astype(int) + 1
    grid = np.zeros(ij.max(axis=0) + 2, np.int32)
    np.add.at(grid, (ij[:, 0], ij[:, 1]), 1)
    occ = (grid >= 2).astype(np.uint8)
    _, label = cv2.connectedComponents(cv2.dilate(occ, np.ones((3, 3), np.uint8)))
    label = np.where(occ > 0, label, 0)[ij[:, 0], ij[:, 1]]
    count = np.bincount(label)
    count[0] = 0
    if count.max() == 0:
        return np.ones(len(xy), bool)
    return label == count.argmax()


def horizontal_size(xy, border, flat, end=0.015):
    """
    위에서 본 점들의 한 변 길이와 그 변을 끝까지 봤는지. (길이, known).

    납작하면(벽 한 면) 가장 긴 방향의 길이, 아니면 방향을 돌려 가며 감싼 사각형의 긴 변 중 최솟값
    (상자의 옆면 두 개가 보여도 대각선이 아니라 변 길이가 나옴).
    border: 점마다 화면 끝 근처인지. 변의 끝(end m 안)에 있는 점이 대부분 화면 끝이면 잘린 것.
    """
    th = np.deg2rad(np.arange(0, 180, 2))
    proj = xy @ np.stack([np.cos(th), np.sin(th)])
    lo, hi = proj.min(axis=0), proj.max(axis=0)
    ext = hi - lo
    half = len(th) // 2
    if ext.min() < flat:
        axes = [int(ext.argmax())]
        width = ext.max()
    else:
        both = np.maximum(ext, np.roll(ext, -half))
        i = int(both.argmin())
        axes = [i, (i + half) % len(th)]
        width = both[i]
    cut = any(border[side].mean() > 0.5 for a in axes
              for side in (proj[:, a] < lo[a] + end, proj[:, a] > hi[a] - end))
    return float(width), not cut


def check_size(depth, mask, k, T, spec, floor_z, params=SizeParams(), depth_scale=0.001,
               erode_px=4, z_floor=0.015):
    """검출 하나의 실제 크기가 spec 과 맞는지. T: base ← 카메라 optical (4×4)."""
    cam = mask_to_points(depth, mask, k, depth_scale, erode_px, params.max_range)
    pts = transform(cam, T)
    n_all = len(pts)
    above = pts[:, 2] > floor_z + z_floor
    cam, pts = cam[above], pts[above]
    if len(pts) < params.min_points:
        if n_all >= 10 * params.min_points:
            return SizeResult(False, f'바닥 (바닥보다 높은 점 {len(pts)}/{n_all})')
        return SizeResult(True)                 # 깊이가 거의 없음: 크기를 알 수 없음
    if len(pts) > params.max_points:
        pick = np.random.default_rng(0).choice(len(pts), params.max_points, replace=False)
        cam, pts = cam[pick], pts[pick]
    blob = largest_blob(pts[:, :2], params.cell)
    cam, pts = cam[blob], pts[blob]

    # 점마다 화면 끝에서 2 cm 안인지 (영상 좌표로 되돌려서)
    h, w = mask.shape
    u = cam[:, 0] / cam[:, 2] * k[0] + k[2]
    v = cam[:, 1] / cam[:, 2] * k[1] + k[3]
    near = np.maximum(0.02 * k[0] / cam[:, 2], 3)
    border = (u < near) | (v < near) | (u > w - 1 - near) | (v > h - 1 - near)

    side = max(spec.L, spec.W)
    width, known = horizontal_size(pts[:, :2], border, side / 4)
    close = float(np.median(cam[:, 2])) <= params.trust_range
    known = known and close
    z_lo, z_hi = np.percentile(pts[:, 2], [params.pct, 100 - params.pct])
    height, top = float(z_hi - z_lo), float(z_hi - floor_z)
    thin = min(top, height)
    # 가장 높은 곳이 화면 끝이면 그 위가 더 있을 수 있음. 위아래 길이도 같이 보는 건 카메라 높이 오차 때문
    top_seen = border[pts[:, 2] > z_hi - 0.02].mean() <= 0.5
    tall = max(top, height)

    def limit(size):
        return size * (1 + params.tol) + params.margin

    def cm(a, sign, b):
        return f'{a * 100:.0f} cm {sign} {b * 100:.0f} cm'
    reason = ''
    if width > limit(side):
        reason = f'너무 넓음 {cm(width, ">", limit(side))}'
    elif height > limit(spec.H):
        reason = f'너무 높음 {cm(height, ">", limit(spec.H))}'
    elif top > spec.H + params.top_margin:
        reason = f'윗면이 바닥에서 {cm(top, ">", spec.H + params.top_margin)}'
    elif thin < spec.H * params.low_ratio:
        reason = f'바닥처럼 납작함 {cm(thin, "<", spec.H * params.low_ratio)}'
    elif known and width < side * params.min_ratio:
        reason = f'너무 작음 {cm(width, "<", side * params.min_ratio)}'
    elif close and top_seen and tall < spec.H * params.min_height_ratio:
        reason = f'너무 낮음 {cm(tall, "<", spec.H * params.min_height_ratio)}'
    center = tuple(float(c) for c in (pts[:, :2].min(axis=0) + pts[:, :2].max(axis=0)) / 2)
    decisive = bool(reason) and thin >= spec.H * params.low_ratio
    return SizeResult(not reason, reason, width, height, top, known, center, decisive)
