"""원형 표적(Concentric Cs) 판정 라이브러리.
ring_judge_cells.py의 판정 부분만 모은 것 (matplotlib 없음) + cv2 오버레이 + 다수결.
"""
from collections import Counter, deque
from dataclasses import dataclass, field
from enum import Enum

import cv2
import numpy as np

# ── 보조 함수 ──────────────────────────────────────────────
def ellipse_residual(pts, ell):
    """각 점이 타원 경계에서 몇 px 떨어졌는지 (근사).
    점을 타원 좌표계로 옮겨 단위원으로 정규화 → 반지름이 1에서 벗어난 정도 × 평균 반지름"""
    (cx, cy), (d1, d2), ang = ell
    a, b = d1 / 2, d2 / 2  # fitEllipse는 지름을 줌 → 반지름으로
    t = np.deg2rad(ang)
    c, s = np.cos(t), np.sin(t)
    dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
    u = (dx * c + dy * s) / a  # 1번 축(d1, 각도 방향) 성분
    v = (-dx * s + dy * c) / b  # 2번 축 성분
    rho = np.sqrt(u * u + v * v)  # 경계 위면 1
    return np.abs(rho - 1) * (a + b) / 2


def ransac_ellipse(pts, iters=300, thresh=2.0, seed=0):
    """5점 뽑아 피팅 → 인라이어 개수 세기를 반복, 가장 많은 인라이어로 최종 피팅.
    반환: (타원, 인라이어 bool 배열). 실패하면 (None, None)"""
    pts = np.asarray(pts, np.float32)
    if len(pts) < 5:
        return None, None
    rng = np.random.default_rng(seed)
    best_in = None
    for _ in range(iters):
        sample = pts[rng.choice(len(pts), 5, replace=False)]
        try:
            ell = cv2.fitEllipse(sample)
        except cv2.error:
            continue
        (cx, cy), (d1, d2), _ = ell
        # 5점이 한쪽에 몰리면 말도 안 되는 타원이 나옴 → 거르기
        if (
            not np.all(np.isfinite([cx, cy, d1, d2]))
            or min(d1, d2) < 5
            or max(d1, d2) / min(d1, d2) > 3
        ):
            continue
        inl = ellipse_residual(pts, ell) < thresh
        if best_in is None or inl.sum() > best_in.sum():
            best_in = inl
    if best_in is None or best_in.sum() < 5:
        return None, None
    return cv2.fitEllipse(pts[best_in]), best_in


def refine_ellipse(img, ell0, band=0.05, thresh=2.0):
    """초기 타원 경계 ±band 띠 안에서만 이진화 → 에지점 → RANSAC 타원.
    반환: (타원, 에지점, 인라이어, 이진화, 띠 마스크). 실패하면 타원이 None"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    r = (ell0[1][0] + ell0[1][1]) / 4  # 평균 반지름
    bw = max(int(band * r), 2)  # 띠 반폭 (px)

    # 1) 띠 마스크: 타원을 두께 2*bw로 그리면 그게 띠
    band_mask = np.zeros_like(gray)
    cv2.ellipse(band_mask, ell0, 255, thickness=2 * bw)

    # 2) Otsu 임계값은 띠 안 픽셀로만 계산, 적용은 전체에
    #    (띠만 이진화하면 띠 테두리 자체가 가짜 에지가 됨)
    t, _ = cv2.threshold(
        gray[band_mask > 0], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    _, binary = cv2.threshold(gray, t, 255, cv2.THRESH_BINARY)

    # 3) 이진 이미지의 에지 → 띠 안에 있는 것만
    edges = cv2.Canny(binary, 50, 150)
    edges[band_mask == 0] = 0
    pts = np.argwhere(edges > 0)[:, ::-1].astype(np.float32)  # (row,col) → (x,y)

    ell, inl = ransac_ellipse(pts, thresh=thresh)
    return ell, pts, inl, binary, band_mask


def rectify_affine(img, ell, N=300, margin=1.2, border=255):
    """타원 ell을 반지름 N인 원으로 펴서, 출력 이미지 정중앙에 놓음.
    반환: (보정 이미지, 2x3 변환행렬 M, 출력 이미지에서의 원 중심)"""
    (cx, cy), (w, h), ang = ell
    a, b = w / 2, h / 2  # 두 축의 반지름
    t = np.deg2rad(ang)
    R = np.array(
        [[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]  # 열벡터 = 타원의 두 축 방향
    )
    S = np.diag([N / a, N / b])  # 각 축을 N 길이로 늘이거나 줄임
    A = R @ S @ R.T  # 축 좌표계로 돌려서 → 늘이고 → 다시 돌려놓기

    size = int(round(2 * N * margin))  # 원 바깥 여유 포함 출력 크기
    o = np.array([size / 2, size / 2])  # 출력 이미지 중심
    tvec = o - A @ np.array([cx, cy])  # 타원 중심이 출력 중심으로 가도록 이동
    M = np.hstack([A, tvec[:, None]])  # 2x3 행렬 [A | t]

    out = cv2.warpAffine(
        img, M, (size, size), flags=cv2.INTER_LINEAR, borderValue=(border,) * 3
    )
    return out, M, (size / 2, size / 2)


def radial_boundaries(gray, c, r_max, n_th=720, smooth=5):
    """c 중심으로 r_max까지 펼쳐서, 반지름 프로파일이 밝음↔어두움으로 바뀌는 반지름들(px)"""
    n_r = int(round(r_max))
    polar = cv2.warpPolar(
        gray, (n_r, n_th), c, r_max, cv2.INTER_LINEAR + cv2.WARP_POLAR_LINEAR
    )
    r_px = np.arange(n_r) * r_max / n_r
    prof = np.median(polar, axis=0).astype(float)  # 각도 방향 중앙값
    prof = np.convolve(prof, np.ones(smooth) / smooth, mode="same")
    thr = (np.percentile(prof, 10) + np.percentile(prof, 90)) / 2  # 어두움/밝음 중간값
    d = prof - thr
    idx = np.where(np.sign(d[:-1]) * np.sign(d[1:]) < 0)[0]  # 부호가 바뀌는 곳 = 경계
    return [
        r_px[j] + (r_px[j + 1] - r_px[j]) * d[j] / (d[j] - d[j + 1]) for j in idx
    ]  # 선형 보간


def fit_ring_ellipses(img, c0, R0, min_r=6, band=0.1, thresh=1.5, max_iter=12):
    """바깥 링(c0, R0)에서 시작해 안쪽 경계를 하나씩:
    현재 중심으로 펼치기 → 바로 안쪽 경계 반지름 → 그 경계를 정밀화 → 중심 갱신
    무한 반복 방지: 반지름이 반드시 줄어들어야 하고, 최대 max_iter번까지만"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    ells = []
    c, r_cur = tuple(c0), R0
    for _ in range(max_iter):
        bs = [
            r
            for r in radial_boundaries(gray, c, r_cur * 1.05)
            if min_r < r < r_cur * 0.92
        ]
        if not bs:
            break
        r_next = max(bs)  # 지금 경계 바로 안쪽 경계
        ell, *_ = refine_ellipse(
            img, (c, (2 * r_next, 2 * r_next), 0.0), band=band, thresh=thresh
        )
        if ell is None:
            break
        r_fit = sum(ell[1]) / 4
        if abs(r_fit - r_next) > 0.2 * r_next or max(ell[1]) / min(ell[1]) > 1.2:
            break  # 엉뚱한 타원이면 중단
        if r_fit >= r_cur * 0.95:
            break  # 정밀화가 바깥 경계로 되돌아감 → 같은 경계를 계속 도는 무한 반복 방지
        ells.append(ell)
        c, r_cur = ell[0], r_fit
    return ells


def ellipse_pts(ell, th):
    """타원 중심에서 각도 th(라디안 배열) 방향으로 쏜 선이 타원과 만나는 점"""
    (cx, cy), (w, h), ang = ell
    a, b = w / 2, h / 2
    phi = th - np.deg2rad(ang)  # 타원 축 기준 각도
    r = a * b / np.sqrt((b * np.cos(phi)) ** 2 + (a * np.sin(phi)) ** 2)
    return cx + r * np.cos(th), cy + r * np.sin(th)


def ring_profile(gray, ell_out, ell_in, n_th=720, n_t=7, pad=0.2):
    """링 하나(바깥 경계 ~ 안쪽 경계) 사이를 각도별로 샘플링. 각 경계는 자기 중심·자기 타원 기준"""
    th = np.deg2rad(np.arange(n_th) * 360.0 / n_th)
    xo, yo = ellipse_pts(ell_out, th)
    xi, yi = ellipse_pts(ell_in, th)
    ts = np.linspace(pad, 1 - pad, n_t)[:, None]
    mx = ((1 - ts) * xo + ts * xi).astype(np.float32)
    my = ((1 - ts) * yo + ts * yi).astype(np.float32)
    return cv2.remap(gray, mx, my, cv2.INTER_LINEAR).mean(axis=0)


def close_circular(mask, k):
    """원형 1D bool 배열에서 길이 k 미만의 짧은 끊김을 메움 (팽창 → 침식, 0°/360° 이어짐 고려)"""
    if k <= 1:
        return mask.copy()
    x = np.pad(mask.astype(int), k, mode="wrap")
    dil = np.convolve(x, np.ones(k), mode="same") > 0
    ero = np.convolve(dil.astype(int), np.ones(k), mode="same") >= k
    return ero[k:-k]


def find_gap(profile, thr, close_deg=8.0):
    """링 색이 아닌 가장 긴 구간 = 구멍. close_deg보다 짧은 끊김(글자 등)은 메운 뒤 찾음.
    반환: (구멍 중심 각도[deg], 구멍 폭[deg])"""
    n = len(profile)
    step = 360.0 / n
    ring_dark = np.median(profile) < thr
    not_ring = (profile > thr) if ring_dark else (profile < thr)
    not_ring = close_circular(not_ring, int(round(close_deg / step)))

    x = np.concatenate([not_ring, not_ring]).astype(int)  # 0°/360° 경계 처리
    best_len, best_end, run = 0, 0, 0
    for i, v in enumerate(x):
        run = run + 1 if v else 0
        if run > best_len:
            best_len, best_end = run, i
    best_len = min(best_len, n)
    center = (best_end - (best_len - 1) / 2) % n
    return center * step, best_len * step


def to_dir8(angle_deg):
    """0=오른쪽, 1=오른쪽아래, 2=아래, 3=왼쪽아래, 4=왼쪽, 5=왼쪽위, 6=위, 7=오른쪽위 (이미지 기준)"""
    return int(np.round(angle_deg / 45.0)) % 8


# ── 판정 ───────────────────────────────────────────────────
DIR_NAME = ["R", "DR", "D", "DL", "L", "UL", "U", "UR"]


class Status(str, Enum):
    OK = "OK"                          # 정상
    AMBIGUOUS = "AMBIGUOUS"            # 판정은 했지만 필요한 level 중 방향 경계(22.5°)에 너무 가까운 게 있음
    LOW_RES = "LOW_RES"                # 필요한 level의 구멍이 너무 작음 → 더 가까이
    FEW_LEVELS = "FEW_LEVELS"          # 필요한 level 수만큼 링을 못 찾음
    NO_DETECTION = "NO_DETECTION"      # YOLO가 못 찾음
    LOW_CONF = "LOW_CONF"              # 찾았지만 신뢰도가 기준 미만
    BAD_POLY = "BAD_POLY"              # 폴리곤 점이 너무 적음
    REFINE_FAIL = "REFINE_FAIL"        # 바깥 경계 정밀화 실패
    RING_FAIL = "RING_FAIL"            # 링 묶음(연회색 링) 못 찾음


@dataclass
class RingLevel:
    level: int                 # 1 = 맨 바깥 검은 띠(글자 탭)
    angle: float               # 구멍 방향 [deg], 이미지 기준 (0=오른쪽, 시계방향)
    width: float               # 구멍 폭 [deg]
    dir8: int                  # 이미지 기준 8방향
    margin: float              # 가장 가까운 방향 경계까지 [deg] (0~22.5, 클수록 확실)
    rel_angle: float | None    # 탭(L1) 기준 상대 각도 [deg]
    rel_dir8: int | None       # 탭 기준 8방향 (0 = 탭과 같은 방향)
    rel_margin: float | None
    gap_px: float              # 구멍 폭을 링 가운데 둘레 길이로 환산한 px (해상도 판단용)


@dataclass
class RingResult:
    status: Status
    message: str = ""
    conf: float = 0.0
    tab_angle: float | None = None            # L1 구멍(글자 탭) 방향 [deg]
    levels: list = field(default_factory=list)  # [RingLevel, ...]
    debug: dict = field(default_factory=dict)   # 그림 그리기용 중간 결과


def dir_margin(angle):
    """가장 가까운 8방향 경계(22.5° + 45°k)까지의 거리 [deg]"""
    return 22.5 - abs(((angle + 22.5) % 45.0) - 22.5)


def judge_ring_from_poly(img, poly, conf=1.0, need_levels=3,
                         min_gap_px=4.0, min_margin=5.0, crop_margin=0.15):
    """원본 이미지 + YOLO 폴리곤(원본 좌표) → RingResult"""
    dbg = {}
    poly = np.asarray(poly, np.float32)
    if len(poly) < 5:
        return RingResult(Status.BAD_POLY, f"polygon points {len(poly)} < 5", conf)

    # ── 자르기 (박스 + 여유) ──
    H, W = img.shape[:2]
    x1, y1 = poly.min(axis=0)
    x2, y2 = poly.max(axis=0)
    m = crop_margin * max(x2 - x1, y2 - y1)
    x0, y0 = max(int(x1 - m), 0), max(int(y1 - m), 0)
    x3, y3 = min(int(x2 + m), W), min(int(y2 + m), H)
    crop = img[y0:y3, x0:x3].copy()
    poly_crop = (poly - (x0, y0)).astype(np.float32)
    dbg.update(crop=crop, offset=(x0, y0), poly=poly)

    # ── 초기 타원 → 정밀화 ──
    ell0 = cv2.fitEllipse(poly_crop)
    ell, *_ = refine_ellipse(crop, ell0, band=0.05, thresh=2.0)
    if ell is None:
        return RingResult(Status.REFINE_FAIL, "outer boundary refine failed", conf, debug=dbg)
    dbg.update(ell0=ell0, ell=ell)

    # ── 원근 보정 ──
    N = int(max(ell[1]) / 2)
    if not (10 <= N <= max(crop.shape[:2])) or max(ell[1]) / min(ell[1]) > 3:
        # 정밀화가 엉뚱한 거대/납작 타원을 내면 보정 이미지가 수만 px이 되어 멈춘 것처럼 보임
        return RingResult(Status.REFINE_FAIL, f"bad ellipse (N={N})", conf, debug=dbg)
    rect, M, center = rectify_affine(crop, ell, N=N)
    rect_gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
    dbg.update(rect=rect, M=M, center=center, N=N)

    # ── 링 묶음(연회색 링) 찾기 ──
    inside = np.zeros(rect_gray.shape, np.uint8)
    cv2.circle(inside, (int(center[0]), int(center[1])), int(N * 0.97), 255, -1)
    t, _ = cv2.threshold(rect_gray[inside > 0], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, light = cv2.threshold(rect_gray, t, 255, cv2.THRESH_BINARY)
    light[inside == 0] = 0
    cs, _ = cv2.findContours(light, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return RingResult(Status.RING_FAIL, "no light region inside disk", conf, debug=dbg)
    blob = max(cs, key=cv2.contourArea)
    ell_ring, _ = ransac_ellipse(blob.reshape(-1, 2).astype(np.float32), thresh=2.0)
    if ell_ring is None or max(ell_ring[1]) / min(ell_ring[1]) > 1.2:
        return RingResult(Status.RING_FAIL, "light ring fit failed", conf, debug=dbg)

    # ── 링 경계들 (바깥 → 안쪽, 경계마다 자기 중심) ──
    ring_ells = [ell_ring] + fit_ring_ellipses(rect, ell_ring[0], max(ell_ring[1]) / 2)
    outer = ((float(center[0]), float(center[1])), (2.0 * N, 2.0 * N), 0.0)
    bounds = [outer] + ring_ells
    dbg.update(bounds=bounds)

    # ── 검은 띠만 골라 구멍 찾기 ──
    thr = (np.percentile(rect_gray[inside > 0], 5) + np.percentile(rect_gray[inside > 0], 95)) / 2
    dark = []
    for k in range(len(bounds) - 1):
        prof = ring_profile(rect_gray, bounds[k], bounds[k + 1])
        if np.median(prof) < thr:
            dark.append((k, bounds[k], bounds[k + 1], prof))
    dbg.update(thr=thr, dark=dark)

    levels = []
    for lv, (k, e_out, e_in, prof) in enumerate(dark, start=1):
        ang, width = find_gap(prof, thr)
        r_mid = (sum(e_out[1]) + sum(e_in[1])) / 8          # 링 가운데 반지름 (px)
        gap_px = np.deg2rad(width) * r_mid
        levels.append(RingLevel(lv, ang, width, int(np.round(ang / 45)) % 8,
                                dir_margin(ang), None, None, None, gap_px))

    res = RingResult(Status.OK, "", conf, levels=levels, debug=dbg)
    if not levels:
        res.status, res.message = Status.FEW_LEVELS, "no dark ring found"
        return res

    # ── 탭(L1) 기준 상대 각도 (L1이 바깥 원판 띠일 때만) ──
    if dark[0][0] == 0:
        res.tab_angle = levels[0].angle
        for L in levels:
            rel = (L.angle - res.tab_angle) % 360.0
            L.rel_angle, L.rel_dir8, L.rel_margin = rel, int(np.round(rel / 45)) % 8, dir_margin(rel)

    # ── 상태 판단 (심각한 것부터) ──
    if len(levels) < need_levels:
        res.status, res.message = Status.FEW_LEVELS, f"found {len(levels)} < need {need_levels}"
        return res
    need = levels[:need_levels]
    small = [L.level for L in need if L.gap_px < min_gap_px]
    if small:
        res.status, res.message = Status.LOW_RES, f"gap too small at level {small}"
        return res
    amb = [L.level for L in need if L.margin < min_margin]
    if amb:
        res.status, res.message = Status.AMBIGUOUS, f"near direction boundary at level {amb}"
    return res


def judge_ring(img, model, conf_min=0.5, cls_id=0, imgsz=640, **kw):
    """원본 이미지 + YOLO 모델 → RingResult (가장 신뢰도 높은 원형 표적 하나)"""
    r = model.predict(img, imgsz=imgsz, conf=0.05, classes=[cls_id], verbose=False)[0]
    if r.masks is None or len(r.boxes) == 0:
        return RingResult(Status.NO_DETECTION, "no detection")
    confs = r.boxes.conf.cpu().numpy()
    i = int(confs.argmax())
    conf = float(confs[i])
    if conf < conf_min:
        return RingResult(Status.LOW_CONF, f"conf {conf:.2f} < {conf_min}", conf)
    return judge_ring_from_poly(img, r.masks.xy[i], conf=conf, **kw)


def print_result(res):
    print(f"[{res.status.value}] conf={res.conf:.2f} {res.message}")
    if res.tab_angle is not None:
        print(f"  tab(L1) = {res.tab_angle:.1f}°")
    for L in res.levels:
        s = (f"  L{L.level}: {L.angle:6.1f}° → {DIR_NAME[L.dir8]:2s} (margin {L.margin:4.1f}°)"
             f"  width {L.width:5.1f}° ({L.gap_px:5.1f}px)")
        if L.rel_angle is not None:
            s += f" | tab 기준 {L.rel_angle:6.1f}° → {L.rel_dir8} (margin {L.rel_margin:4.1f}°)"
        print(s)




# ── cv2 오버레이 (실시간 화면용) ────────────────────────────
STATUS_COLOR = {"OK": (0, 200, 0), "AMBIGUOUS": (0, 200, 255), "LOW_RES": (0, 140, 255)}
LEVEL_COLORS = [(255, 128, 0), (0, 128, 255), (0, 200, 0), (0, 0, 255),
                (255, 0, 255), (128, 0, 128), (255, 255, 0), (0, 255, 255)]


def put_lines(img, lines, org=(10, 30), scale=0.7, color=(255, 255, 255)):
    """여러 줄 글씨 (검은 테두리로 잘 보이게)"""
    x, y = org
    for s in lines:
        cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)
        y += int(32 * scale / 0.7)
    return img


def draw_frame_overlay(img, res):
    """원본 프레임 위: YOLO 폴리곤 + 상태"""
    vis = img.copy()
    poly = res.debug.get("poly")
    color = STATUS_COLOR.get(res.status.value, (0, 0, 255))
    if poly is not None:
        cv2.polylines(vis, [poly.astype(np.int32)], True, color, 2)
    put_lines(vis, [f"[{res.status.value}] conf={res.conf:.2f}", res.message], scale=1.0, color=color)
    return vis


def draw_rect_overlay(res, size=720):
    """보정 이미지 위: 링 가운데 선 + 구멍 방향 + 레벨별 결과. rect가 없으면 None"""
    d = res.debug
    if "rect" not in d:
        return None
    vis = d["rect"].copy()
    th = np.linspace(0, 2 * np.pi, 361)
    for L, (k, e_out, e_in, prof) in zip(res.levels, d.get("dark", [])):
        c = LEVEL_COLORS[(L.level - 1) % len(LEVEL_COLORS)]
        xo, yo = ellipse_pts(e_out, th)
        xi, yi = ellipse_pts(e_in, th)
        mid = np.c_[(xo + xi) / 2, (yo + yi) / 2].astype(np.int32)
        cv2.polylines(vis, [mid], True, c, 1, cv2.LINE_AA)
        a = np.array([np.deg2rad(L.angle)])
        gxo, gyo = ellipse_pts(e_out, a)
        gxi, gyi = ellipse_pts(e_in, a)
        g = (int((gxo + gxi)[0] / 2), int((gyo + gyi)[0] / 2))
        ctr = (int((e_out[0][0] + e_in[0][0]) / 2), int((e_out[0][1] + e_in[0][1]) / 2))
        cv2.line(vis, ctr, g, c, 2, cv2.LINE_AA)
        cv2.circle(vis, g, 5, c, -1)
        cv2.putText(vis, f"L{L.level}", (g[0] + 6, g[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
    s = size / max(vis.shape[:2])
    return cv2.resize(vis, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def level_lines(res, rel=False):
    """레벨별 결과 문자열 목록"""
    out = []
    for L in res.levels:
        if rel and L.rel_angle is not None:
            out.append(f"L{L.level}: rel {L.rel_angle:6.1f} -> {L.rel_dir8} (m{L.rel_margin:4.1f}) {L.gap_px:4.0f}px")
        else:
            out.append(f"L{L.level}: {L.angle:6.1f} -> {DIR_NAME[L.dir8]:2s} (m{L.margin:4.1f}) {L.gap_px:4.0f}px")
    return out


# ── 여러 프레임 다수결 ──────────────────────────────────────
class LevelVoter:
    """최근 n프레임의 레벨별 방향을 margin 가중치로 투표.
    OK / AMBIGUOUS 결과만 반영 (LOW_RES 등은 무시). 필요한 level 수(need_levels)보다 안쪽 level 은
    구멍이 min_gap_px 보다 작으면 그 level 만 뺌 (멀리서 작게 보여 방향을 믿을 수 없음)"""

    def __init__(self, n=15, rel=False, min_gap_px=4.0):
        self.hist = deque(maxlen=n)
        self.rel = rel
        self.min_gap_px = min_gap_px

    def reset(self):
        self.hist.clear()

    def add(self, res):
        if res.status.value not in ("OK", "AMBIGUOUS"):
            return
        frame = {}
        for L in res.levels:
            if L.gap_px < self.min_gap_px:
                continue
            if self.rel:
                if L.rel_dir8 is None:
                    continue
                frame[L.level] = (L.rel_dir8, max(L.rel_margin, 0.5))
            else:
                frame[L.level] = (L.dir8, max(L.margin, 0.5))
        self.hist.append(frame)

    def result(self):
        """{level: (방향, 득표 비율, 프레임 수)}"""
        votes, counts = {}, Counter()
        for frame in self.hist:
            for lv, (d, w) in frame.items():
                votes.setdefault(lv, Counter())[d] += w
                counts[lv] += 1
        out = {}
        for lv, c in sorted(votes.items()):
            d, w = c.most_common(1)[0]
            out[lv] = (d, w / sum(c.values()), counts[lv])
        return out

    def lines(self):
        name = (lambda d: str(d)) if self.rel else (lambda d: DIR_NAME[d])
        return [f"L{lv}: {name(d)}  {ratio*100:3.0f}%  ({n}f)" for lv, (d, ratio, n) in self.result().items()]
