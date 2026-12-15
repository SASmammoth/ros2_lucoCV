"""
구호물품/victim 상자의 3D 위치 추정.

세그 모델(box_openvino_model)의 폴리곤 안 depth 픽셀을 3D 점으로 바꾸고 그 중앙값을 상자 위치로 씀.
좌표는 카메라 optical 좌표계(x 오른쪽, y 아래, z 앞, 단위 m).
상자 중심이 아니라 카메라에 보이는 면의 중심에 가까움.

depth 는 컬러 영상에 정렬(align)된 것이어야 하며, K 는 컬러 카메라 내부 파라미터.
"""
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class BoxParams:
    conf: float = 0.5           # 검출 신뢰도 하한
    imgsz: int = 640
    erode_px: int = 5           # 마스크 가장자리의 depth 튐 제거
    min_depth: float = 0.2      # m
    max_depth: float = 3.0      # m
    depth_band: float = 0.15    # 중앙 depth 에서 이보다 먼 점은 버림 (m)
    min_points: int = 50        # 유효 depth 픽셀이 이보다 적으면 실패


@dataclass
class BoxDet:
    name: str
    conf: float
    poly: np.ndarray            # (N, 2) 픽셀
    xyz: np.ndarray = None      # 카메라 optical 좌표 (m), depth 가 부족하면 None


def position_from_poly(poly, depth_m, k, params=BoxParams()):
    """폴리곤 안의 depth 로 3D 위치를 계산. k = (fx, fy, cx, cy). 실패하면 None."""
    mask = np.zeros(depth_m.shape, np.uint8)
    cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 1)
    if params.erode_px > 0:
        size = 2 * params.erode_px + 1
        mask = cv2.erode(mask, np.ones((size, size), np.uint8))
    v, u = np.nonzero(mask)
    z = depth_m[v, u]
    valid = (z > params.min_depth) & (z < params.max_depth)
    u, v, z = u[valid], v[valid], z[valid]
    if len(z) < params.min_points:
        return None
    near = np.abs(z - np.median(z)) < params.depth_band
    u, v, z = u[near], v[near], z[near]
    fx, fy, cx, cy = k
    points = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], axis=1)
    return np.median(points, axis=0)


def find_box(model, img, depth_m, k, target='supply_box', params=BoxParams()):
    """검출 결과에서 target 이름 중 신뢰도가 가장 높은 것. 없으면 None."""
    res = model.predict(img, conf=params.conf, imgsz=params.imgsz, verbose=False)[0]
    if res.masks is None:
        return None
    best = None
    for poly, cls, conf in zip(res.masks.xy, res.boxes.cls.tolist(), res.boxes.conf.tolist()):
        name = res.names[int(cls)]  # 예: '00_supply_box'
        if target in name and len(poly) >= 3 and (best is None or conf > best.conf):
            best = BoxDet(name, conf, poly)
    if best is not None:
        best.xyz = position_from_poly(best.poly, depth_m, k, params)
    return best


class BoxTracker:
    """최근 위치들의 중앙값. 위치가 크게 뛰거나 한동안 안 보이면 새로 시작."""

    def __init__(self, size=7, min_count=3, jump=0.10, timeout=1.0):
        self.buf = deque(maxlen=size)
        self.min_count, self.jump, self.timeout = min_count, jump, timeout
        self.last = 0.0

    def update(self, xyz, t):
        """고정 좌표계의 위치를 넣고, 충분히 모이면 중앙값을 반환."""
        if self.buf and (t - self.last > self.timeout
                         or np.linalg.norm(xyz - np.median(self.buf, axis=0)) > self.jump):
            self.buf.clear()
        self.buf.append(xyz)
        self.last = t
        return np.median(self.buf, axis=0) if len(self.buf) >= self.min_count else None

    def reset(self):
        self.buf.clear()


def draw_det(img, det, lines=()):
    """폴리곤과 글자를 img 에 그림."""
    if det is not None:
        pts = np.round(det.poly).astype(np.int32)
        cv2.polylines(img, [pts], True, (0, 255, 0), 2)
        x, y = pts.min(axis=0)
        cv2.putText(img, f'{det.name} {det.conf:.2f}', (int(x), max(15, int(y) - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    for i, text in enumerate(lines):
        cv2.putText(img, text, (10, 25 + 25 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return img
