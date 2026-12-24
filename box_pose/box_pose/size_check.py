"""
YOLO 검출의 실제 크기 검사 (ROS 의존 없음). 합판 배경처럼 상자가 아닌 것을 추정 전에 거름.

마스크 안 깊이 점 전체를 base 좌표로 옮겨 가로·세로 길이를 재고 상자 치수와 비교한다.
추정용 전처리(cloud.preprocess)는 중앙에서 먼 점을 버려 큰 합판도 상자만 하게 잘리므로, 자르기 전 점으로 잰다.

  크다       : 바닥과 나란한 길이 또는 높이 > 치수 × (1 + tol) + margin
  높이 있다  : 가장 높은 점이 바닥에서 H + top_margin 보다 위 (벽 위쪽)
  바닥이다   : 깊이는 있는데 바닥보다 높은 점이 거의 없음, 또는 윗면 높이나 위아래 길이 < H × low_ratio
  작다       : 바닥과 나란한 길이 또는 윗면 높이 < 치수 × min_ratio
               (마스크가 화면 끝에 닿아 잘렸으면 검사 안 함)

길이는 pct 백분위로 재서 마스크 가장자리로 새어 들어온 배경 점은 무시한다.
"""
from dataclasses import dataclass

import numpy as np

from .cloud import mask_to_points, transform


@dataclass
class SizeParams:
    tol: float = 0.25           # 치수보다 이 비율까지 큰 것은 허용
    margin: float = 0.02        # 더하는 여유 (m, 깊이 잡음)
    top_margin: float = 0.10    # 윗면 높이 여유 (m, 카메라 기울기·높이 오차)
    min_ratio: float = 0.5      # 보이는 길이가 치수의 이 비율보다 작으면 거름
    low_ratio: float = 0.2      # 윗면 높이나 위아래 길이가 H 의 이 비율보다 작으면 바닥으로 봄 (잘려 보여도 거름)
    pct: float = 4.0            # 양 끝에서 버리는 점 비율 (%)
    min_points: int = 50        # 이보다 적으면 판단 안 함 (추정 쪽 min_points 가 거름)
    max_range: float = 6.0      # 크기를 잴 때 쓰는 최대 거리 (m)
    max_points: int = 4000


@dataclass
class SizeResult:
    ok: bool
    reason: str = ''
    width: float = 0.0          # 바닥과 나란한 길이 (m)
    height: float = 0.0         # 위아래 길이 (m)
    top: float = 0.0            # 바닥에서 가장 높은 점까지 (m)


def horizontal_size(xy, pct, flat):
    """
    위에서 본 점들의 한 변 길이.

    납작하면(벽 한 면) 가장 긴 방향의 길이, 아니면 방향을 돌려 가며 감싼 사각형의 긴 변 중 최솟값
    (상자의 옆면 두 개가 보여도 대각선이 아니라 변 길이가 나옴).
    """
    th = np.deg2rad(np.arange(0, 180, 2))
    proj = xy @ np.stack([np.cos(th), np.sin(th)])
    lo, hi = np.percentile(proj, [pct, 100 - pct], axis=0)
    ext = hi - lo
    if ext.min() < flat:
        return float(ext.max())
    return float(np.maximum(ext, np.roll(ext, len(th) // 2)).min())


def touches_border(mask, px=3):
    """마스크가 화면 끝에 닿음 (상자가 잘려 보임)."""
    return bool(mask[:px].any() or mask[-px:].any() or mask[:, :px].any() or mask[:, -px:].any())


def check_size(depth, mask, k, T, spec, floor_z, params=SizeParams(), depth_scale=0.001,
               erode_px=4, z_floor=0.015):
    """검출 하나의 실제 크기가 spec 과 맞는지. T: base ← 카메라 optical (4×4)."""
    pts = transform(mask_to_points(depth, mask, k, depth_scale, erode_px, params.max_range), T)
    n_all = len(pts)
    pts = pts[pts[:, 2] > floor_z + z_floor]
    if len(pts) < params.min_points:
        if n_all >= 10 * params.min_points:
            return SizeResult(False, f'바닥 (바닥보다 높은 점 {len(pts)}/{n_all})')
        return SizeResult(True)                 # 깊이가 거의 없음: 크기를 알 수 없음
    if len(pts) > params.max_points:
        rng = np.random.default_rng(0)
        pts = pts[rng.choice(len(pts), params.max_points, replace=False)]
    side = max(spec.L, spec.W)
    width = horizontal_size(pts[:, :2], params.pct, side / 4)
    z_lo, z_hi = np.percentile(pts[:, 2], [params.pct, 100 - params.pct])
    height, top = float(z_hi - z_lo), float(z_hi - floor_z)

    def limit(size):
        return size * (1 + params.tol) + params.margin
    reason = ''
    if width > limit(side):
        reason = f'너무 넓음 {width * 100:.0f} cm > {limit(side) * 100:.0f} cm'
    elif height > limit(spec.H):
        reason = f'너무 높음 {height * 100:.0f} cm > {limit(spec.H) * 100:.0f} cm'
    elif top > spec.H + params.top_margin:
        reason = (f'윗면이 바닥에서 {top * 100:.0f} cm > '
                  f'{(spec.H + params.top_margin) * 100:.0f} cm')
    elif min(top, height) < spec.H * params.low_ratio:
        reason = (f'바닥처럼 납작함 {min(top, height) * 100:.0f} cm < '
                  f'{spec.H * params.low_ratio * 100:.0f} cm')
    elif not touches_border(mask):
        if width < side * params.min_ratio:
            reason = f'너무 작음 {width * 100:.0f} cm < {side * params.min_ratio * 100:.0f} cm'
        elif top < spec.H * params.min_ratio:
            reason = f'너무 낮음 {top * 100:.0f} cm < {spec.H * params.min_ratio * 100:.0f} cm'
    return SizeResult(not reason, reason, width, height, top)
