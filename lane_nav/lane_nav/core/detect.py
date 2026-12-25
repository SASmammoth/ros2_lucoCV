"""차선 검출 (명세 5장). ROS 의존 없음.

순서: ROI 자르기 → HSV 이진화(흰색: S 낮고 V 높음 / 노란색: H 범위) → open(점 제거) → close(구멍 메우기)
     → (바닥 투영 뒤) 모양 필터: 실제 폭이 테이프보다 훨씬 굵은 덩어리, 너무 작은 덩어리는 버림.

흰색 top-hat (tophat_win > 0): 고정 V 임계값은 조명이 고르지 않으면 먼 쪽 / 어두운 쪽 테이프를 놓치고,
  반사로 바닥이 밝은 곳에서 끊긴다 (2026-12-16 bag lane_1216_0126). 그래서 HSV 흰색에 더해
  "주변 바닥보다 tophat_min 이상 밝은 좁은 띠" 도 흰색으로 본다 (둘 중 하나면 흰색).
  - 계산은 tophat_scale(0.5) 로 줄인 영상에서 (전체 해상도는 프레임당 약 30 ms, 절반이면 약 3 ms. 검출 95% 유지)
  - 먼저 median(median_px, 줄인 영상 기준) 으로 바닥의 촘촘한 무늬를 지움 (안 하면 반사 비친 무늬가 잡힘)
  - top-hat = V − opening(V, 원 tophat_win px): 창보다 좁고 밝은 것만 남음. 넓은 반사는 0 근처
  - 창은 흐려진 근거리 테이프 폭보다 넓게 (848x480 원본 기준 61 px)

바닥 대비 밝기 필터 (floor_ratio > 0, 바닥 투영 뒤 width_filter 에서): 덩어리마다 V / 바닥 V 의 평균을 구해
  short_len 보다 짧으면 floor_ratio, 길면 floor_ratio_long 이상일 때만 남긴다. 바닥 배선함(콘센트 덮개)과 전선 거르기.
  - 바닥 V = 넓은 창의 중앙값 (floor_ratio_map) 이라 테이프, 콘센트 구멍처럼 좁은 것에 끌려가지 않음
  - 배선함: 1.2 ~ 1.4 배, 길이 28 cm 이하 (크기 15 x 22 cm). 테이프: 보통 1.9 배, 흔들려 흐려지면 1.3 ~ 1.4 배까지
    내려가지만 대부분 길게 이어짐 → 밝기만으로는 안 나뉘어 길이를 같이 봄
  - 예전 기준(평균 top-hat 45, 12-26 까지)은 어두운 구멍 옆의 띠를 50 ~ 90 으로 부풀려 보고, 밝기 210 을 넘은
    덩어리는 아예 안 걸렀다 (빛을 2배로 흉내 낸 영상에서 배선함이 벽이 됨)
  - 바닥까지 하얗게 날아가면(노출 과다) 테이프도 비율이 떨어져 지워짐 → 카메라 노출로 막을 것

검출 직후 면적 필터 (min_px_area > 0): 흰색 마스크를 open 한 바로 뒤, close 전에 8-연결 덩어리의 픽셀 수가
  min_px_area 보다 적으면 지운다. close(영상) / 조감도 close 를 거치면 차선 옆 작은 덩어리(바닥 배선함 등)가
  차선에 붙어 한 덩어리가 되어 width_filter 의 면적 기준으로는 못 거르기 때문. 픽셀 수라 먼 곳일수록 작게
  잡혀, 크게 잡으면 때가 타서 조각난 먼 쪽 테이프가 같이 빠진다 (배선함은 floor_ratio 가 거르니 작게 둘 것).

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
    # 국소 대비: HSV 흰색은 주변(local_win 평균)보다 이만큼 밝아야 (0 이면 끔). 반사 속 바닥 무늬 점을 거름
    local_contrast: int = 0
    local_win: int = 31
    # 흰색 top-hat (0 이면 끔): 주변보다 tophat_min 이상 밝고, 채도 white_s_max 이하, V tophat_v_min 이상
    tophat_win: int = 0
    tophat_min: int = 30
    tophat_v_min: int = 140
    median_px: int = 5              # 줄인 영상 기준
    tophat_scale: float = 0.5
    min_px_area: int = 0            # 검출 직후(open 뒤, close 전) 흰색 덩어리 최소 픽셀 수 (0 이면 끔)
    # 바닥 투영 뒤 모양 필터 (m)
    max_line_width: float = 0.05    # 이보다 굵은 덩어리는 버림 (테이프 2.4cm)
    min_blob_area: float = 0.002    # 이보다 작은 덩어리는 버림 (m², 예: 2.4cm x 8cm)
    bev_res: float = 0.01           # 모양 필터용 조감도 칸 크기
    # 바닥 대비 밝기 필터: 덩어리의 V / 바닥 V 평균 하한 (floor_ratio 0 이면 안 거름)
    floor_ratio: float = 0.0        # short_len 보다 짧은 덩어리
    floor_ratio_long: float = 1.2   # 긴 덩어리
    short_len: float = 0.32         # 배선함 대각선(28 cm)보다 길게 (m)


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
    if p.tophat_win > 0:
        white = white | tophat_white(ss, vv, p)
    yellow = ((hh >= p.yellow_h[0]) & (hh <= p.yellow_h[1])
              & (ss >= p.yellow_s_min) & (vv >= p.yellow_v_min))
    out = []
    ko = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p.open_px, p.open_px))
    kc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p.close_px, p.close_px))
    for k, m in enumerate((white, yellow)):
        m = m.astype(np.uint8) * 255
        m[:top] = 0
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ko)
        if k == 0 and p.min_px_area > 0:
            m = drop_small_blobs(m, p.min_px_area)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kc)
        out.append(m)
    return out[0], out[1]


def drop_small_blobs(m, min_px):
    """8-연결 덩어리 중 픽셀 수가 min_px 이상인 것만 남긴 마스크 (uint8 0/255)."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return m
    keep = st[:, cv2.CC_STAT_AREA] >= min_px
    keep[0] = False
    return keep[lab].astype(np.uint8) * 255


def tophat_white(ss, vv, p: DetectParams):
    """주변 바닥보다 밝은 좁은 띠 (bool). 위 docstring 의 '흰색 top-hat'."""
    h, w = vv.shape
    sc = p.tophat_scale if 0.0 < p.tophat_scale < 1.0 else 1.0
    if sc < 1.0:
        size = (max(1, int(w * sc)), max(1, int(h * sc)))
        vv = cv2.resize(vv, size, interpolation=cv2.INTER_AREA)
        ss = cv2.resize(ss, size, interpolation=cv2.INTER_AREA)
    k = p.median_px if p.median_px % 2 else p.median_px + 1
    if k > 1:
        vv, ss = cv2.medianBlur(vv, k), cv2.medianBlur(ss, k)
    win = max(3, int(round(p.tophat_win * sc)) | 1)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (win, win))
    # 가장자리 복제: 기본 경계값이면 화면 가장자리가 밝게 잡힘
    th = cv2.morphologyEx(vv, cv2.MORPH_TOPHAT, ker, borderType=cv2.BORDER_REPLICATE)
    m = ((th >= p.tophat_min) & (ss <= p.white_s_max) & (vv >= p.tophat_v_min)).astype(np.uint8)
    if sc < 1.0:
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    return m > 0


def floor_ratio_map(bgr):
    """픽셀마다 V / 주변 바닥의 V (float32, 1/2 크기). 바닥 = 1/4 영상에서 61 px(원본 약 244 px) 창의 중앙값."""
    vv = bgr.max(axis=2)                # HSV 의 V 와 같음
    h, w = vv.shape
    q = cv2.resize(vv, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
    size = (max(1, w // 2), max(1, h // 2))
    floor = cv2.medianBlur(q, 61).astype(np.float32)
    floor = cv2.resize(floor, size, interpolation=cv2.INTER_LINEAR)
    return cv2.resize(vv, size, interpolation=cv2.INTER_AREA) / np.maximum(floor, 1.0)


def mask_pixels(mask, stride=1):
    """마스크의 켜진 픽셀 좌표 (u, v). stride > 1 이면 격자로 솎아 냄 (계산량 줄이기)."""
    if stride > 1:
        sub = np.zeros_like(mask)
        sub[::stride, ::stride] = mask[::stride, ::stride]
        mask = sub
    v, u = np.nonzero(mask)
    return u, v


def width_filter(xy, p: DetectParams, ratio=None):
    """바닥 투영한 점(base 또는 odom xy, m)에 모양 필터를 건다. 반환: keep (N,) bool.

    ratio: 점마다 V / 바닥 V (N,). 주면 바닥 대비 밝기 필터도 건다 (흰 선만, p.floor_ratio > 0 일 때).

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
    lab_pt = lab[ij[:, 1], ij[:, 0]]
    if ratio is not None and p.floor_ratio > 0:
        cnt = np.maximum(np.bincount(lab_pt, minlength=n), 1)
        mean_r = np.bincount(lab_pt, weights=ratio, minlength=n) / cnt
        good &= mean_r >= min(p.floor_ratio, p.floor_ratio_long)
        for k in np.nonzero(good & (mean_r < p.floor_ratio))[0]:       # 애매한 덩어리만 길이를 잼
            length = max(cv2.minAreaRect(xy[lab_pt == k].astype(np.float32))[1])
            good[k] = length >= p.short_len and mean_r[k] >= p.floor_ratio_long
    return good[lab_pt]
