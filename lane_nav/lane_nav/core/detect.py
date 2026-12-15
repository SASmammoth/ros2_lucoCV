"""차선 검출 (명세 5장). ROS 의존 없음.

순서: ROI 자르기 → HSV 이진화(흰색: S 낮고 V 높음 / 노란색: H 범위) → open(점 제거) → close(구멍 메우기)
     → (바닥 투영 뒤) 모양 필터: 실제 폭이 테이프보다 훨씬 굵은 덩어리, 너무 작은 덩어리는 버림.

카메라 노출과 화이트밸런스는 고정해야 한다 (realsense 파라미터). 임계값은 D435 영상으로 다시 잰다.
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class DetectParams:
    roi_top_ratio: float = 0.0      # 화면 위쪽 이 비율은 버림 (지평선이 보일 때만. 피치 45°는 0)
    white_s_max: int = 60
    white_v_min: int = 220
    yellow_h: tuple = (20, 35)      # OpenCV H 범위 0~179
    yellow_s_min: int = 80
    yellow_v_min: int = 80
    open_px: int = 3                # 모폴로지 커널 (px)
    close_px: int = 5
    # 국소 대비: 주변 바닥보다 이만큼 밝아야 흰색 (0 이면 끔). 고정 임계값으로 안 될 때 켠다
    local_contrast: int = 0
    local_win: int = 31
    # 바닥 투영 뒤 모양 필터 (m)
    max_line_width: float = 0.05    # 이보다 굵은 덩어리는 버림 (테이프 2.4cm)
    min_blob_area: float = 0.002    # 이보다 작은 덩어리는 버림 (m², 예: 2.4cm x 8cm)
    bev_res: float = 0.01           # 모양 필터용 조감도 칸 크기


def color_masks(bgr, p: DetectParams):
    """흰색 / 노란색 이진 마스크 (uint8 0/255, 입력과 같은 크기, ROI 위쪽은 0)."""
    h = bgr.shape[0]
    top = int(round(h * p.roi_top_ratio))
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hh, ss, vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    # 흰색: 채도 낮음 + 밝음. H 는 보지 않음 (휴대폰 사진에서 테이프 V 245~253, 바닥 반사 190~204)
    white = (ss <= p.white_s_max) & (vv >= p.white_v_min)
    if p.local_contrast > 0:
        bg = cv2.blur(vv, (p.local_win, p.local_win))
        white &= vv.astype(np.int16) - bg.astype(np.int16) >= p.local_contrast
    yellow = ((hh >= p.yellow_h[0]) & (hh <= p.yellow_h[1])
              & (ss >= p.yellow_s_min) & (vv >= p.yellow_v_min))
    out = []
    ko = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p.open_px, p.open_px))
    kc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p.close_px, p.close_px))
    for m in (white, yellow):
        m = m.astype(np.uint8) * 255
        m[:top] = 0
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ko)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kc)
        out.append(m)
    return out[0], out[1]


def mask_pixels(mask, stride=1):
    """마스크의 켜진 픽셀 좌표 (u, v). stride > 1 이면 격자로 솎아 냄 (계산량 줄이기)."""
    if stride > 1:
        sub = np.zeros_like(mask)
        sub[::stride, ::stride] = mask[::stride, ::stride]
        mask = sub
    v, u = np.nonzero(mask)
    return u, v


def width_filter(xy, p: DetectParams):
    """바닥 투영한 점(base 또는 odom xy, m)에 모양 필터를 건다. 반환: keep (N,) bool.

    점을 bev_res 조감도에 찍고 덩어리(8 연결)마다
      - 굵기 = 2 × (덩어리 안에서 바깥까지 거리의 최댓값)  > max_line_width 이면 버림
      - 면적 < min_blob_area 이면 버림
    거리 변환 한 번 + 라벨별 최댓값으로 계산 (덩어리마다 for 문 없음).
    """
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    if len(xy) == 0:
        return np.zeros(0, dtype=bool)
    r = p.bev_res
    ij = np.floor((xy - xy.min(axis=0)) / r).astype(int) + 2
    shape = ij.max(axis=0) + 3
    img = np.zeros((shape[1], shape[0]), np.uint8)
    img[ij[:, 1], ij[:, 0]] = 255
    # 먼 곳은 점 간격이 칸보다 넓어 구멍이 생김 → 작은 close 로 메움
    img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab = cv2.connectedComponents(img, connectivity=8)
    dt = cv2.distanceTransform(img, cv2.DIST_L2, 3) * r
    max_dt = np.zeros(n)
    np.maximum.at(max_dt, lab.ravel(), dt.ravel())
    area = np.bincount(lab.ravel(), minlength=n) * r * r
    # 폭 k 칸인 띠의 가운데 칸 거리값은 약 (k+1)/2 칸 → 굵기 ≈ 2·dt − 1칸
    good = (2.0 * max_dt - r <= p.max_line_width) & (area >= p.min_blob_area)
    good[0] = False
    return good[lab[ij[:, 1], ij[:, 0]]]
