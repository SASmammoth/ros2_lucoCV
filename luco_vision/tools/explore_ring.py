# %%

import matplotlib

matplotlib.use("TkAgg")  # 그림을 셀이 아닌 새 창으로 (pyplot보다 먼저)
import matplotlib.pyplot as plt

from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO
import pyrealsense2 as rs

# %%
from tools.paths import SEG_WEIGHTS  # cwd = src/luco_vision (VS Code 셀 실행 기준)

model = YOLO(str(SEG_WEIGHTS))
print(model.names)

# %%
img = cv2.imread(
    str(Path.home() / "datasets/rescue_hazmat/label_sets/victim_box_etc/tool_test/cap_20261126_232903_551.jpg")
)  # BGR, (H, W, 3), uint8
if img is None:
    raise FileNotFoundError("못 읽음")
# %%
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.title("frame")
plt.show()

# %%
r = model.predict(img, imgsz=640, conf=0.25, classes=[0], verbose=False)[0]

if r.masks is None:  # 아무것도 못 찾음
    raise RuntimeError("no detection")
cls = r.boxes.cls.cpu().numpy().astype(int)  # (N,)   클래스 번호
conf = r.boxes.conf.cpu().numpy()  # (N,)   신뢰도
boxes = r.boxes.xyxy.cpu().numpy()  # (N,4)  x1,y1,x2,y2 (원본 좌표)
polys = r.masks.xy  # 길이 N 리스트, 각각 (K,2) 폴리곤 (원본 좌표)

# %%
vis = r.plot()
plt.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.title("frame")
plt.show()

# %%
i = int(conf.argmax())  # 신뢰도 가장 높은 것
x1, y1, x2, y2 = boxes[i].astype(int)
w, h = x2 - x1, y2 - y1
m = int(0.15 * max(w, h))
x1, y1 = max(x1 - m, 0), max(y1 - m, 0)
x2, y2 = min(x2 + m, img.shape[1]), min(y2 + m, img.shape[0])
crop = img[y1:y2, x1:x2]
poly_crop = polys[i] - [x1, y1]

plt.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.title("frame")
plt.show()

# %%
gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(
    gray, (5, 5), 0
)  # 노이즈 줄이기 (잔점이 컨투어로 잡히는 것 방지)


binary = cv2.adaptiveThreshold(
    blur,
    255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,  # 주변을 가우시안 가중 평균 (MEAN_C는 단순 평균)
    cv2.THRESH_BINARY_INV,  # 주변보다 어두운 픽셀 → 흰색(물체)
    51,  # blockSize: 비교할 주변 크기 (홀수)
    10,  # C: 평균에서 이만큼 더 어두워야 물체로 인정
)

contours, hierarchy = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
print("컨투어 개수:", len(contours))

dbg = crop.copy()
cv2.drawContours(dbg, contours, -1, (0, 255, 0), 1)  # -1 = 전부 그리기

fig, axs = plt.subplots(1, 2, figsize=(14, 7))
axs[0].imshow(binary, cmap="gray")
axs[0].set_title("binary")
axs[1].imshow(cv2.cvtColor(dbg, cv2.COLOR_BGR2RGB))
axs[1].set_title("contours")
for a in axs:
    a.axis("off")
plt.show()

# %%
big = sorted(contours, key=cv2.contourArea, reverse=True)[:6]  # 면적 큰 순서로 6개

dbg = crop.copy()
colors = [
    (0, 0, 255),
    (0, 255, 0),
    (255, 0, 0),
    (0, 255, 255),
    (255, 0, 255),
    (255, 255, 0),
]
for i, c in enumerate(big):
    area = cv2.contourArea(c)
    peri = cv2.arcLength(c, True)
    circ = 4 * np.pi * area / (peri * peri)  # 원형도: 원이면 1, 찌그러질수록 작아짐
    cv2.drawContours(dbg, [c], -1, colors[i], 2)
    x, y = c[0, 0]
    cv2.putText(
        dbg, str(i), (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colors[i], 2
    )
    print(i, f"area={area:.0f}  points={len(c)}  circularity={circ:.2f}")

plt.imshow(cv2.cvtColor(dbg, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.show()


# %%
c = big[0]  # 컨투어 셀에서 면적이 제일 큰 것 (번호는 바꿔 가며 확인)
ell_contour = cv2.fitEllipse(c)  # 비교용 (원근 보정에는 정밀화 결과 ell을 씀)
(cx, cy), (w, h), ang = ell_contour
print(f"center=({cx:.1f}, {cy:.1f})  axes=({w:.1f}, {h:.1f})  angle={ang:.1f}")
print(f"반지름: {w/2:.1f}, {h/2:.1f}   찌그러짐(장/단): {max(w,h)/min(w,h):.3f}")

dbg = crop.copy()
cv2.drawContours(dbg, [c], -1, (0, 255, 0), 1)  # 초록: 컨투어
cv2.ellipse(dbg, ell_contour, (0, 0, 255), 2)  # 빨강: 피팅된 타원
cv2.circle(dbg, (int(cx), int(cy)), 3, (255, 0, 0), -1)  # 파랑: 중심
plt.imshow(cv2.cvtColor(dbg, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.show()


# %%
# ── 정밀화 함수들 ─────────────────────────────────────────────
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


# %%
# ── 정밀화 실행: YOLO 폴리곤 → 초기 타원 → 띠 + RANSAC ─────────
ell0 = cv2.fitEllipse(poly_crop.astype(np.float32))
ell, pts, inl, binary_band, band_mask = refine_ellipse(
    crop, ell0, band=0.05, thresh=2.0
)
if ell is None:
    raise RuntimeError("refine failed")
print("init   :", ell0)
print("refined:", ell, f"inliers {inl.sum()}/{len(pts)}")

dbg = crop.copy()
dbg[band_mask > 0] = (0.6 * dbg[band_mask > 0]).astype(np.uint8)  # 띠 영역 살짝 어둡게
xy = pts.astype(int)
dbg[xy[inl, 1], xy[inl, 0]] = (0, 255, 0)  # 초록: 인라이어
dbg[xy[~inl, 1], xy[~inl, 0]] = (0, 0, 255)  # 빨강: 아웃라이어
cv2.ellipse(dbg, ell0, (0, 255, 255), 1)  # 노랑: 초기 (YOLO)
cv2.ellipse(dbg, ell, (255, 0, 255), 2)  # 보라: 정밀화

fig, axs = plt.subplots(1, 2, figsize=(14, 7))
axs[0].imshow(cv2.cvtColor(dbg, cv2.COLOR_BGR2RGB))
axs[0].set_title("edges + ellipses")
axs[1].imshow(binary_band, cmap="gray")
axs[1].set_title("band binary")
for a in axs:
    a.axis("off")
plt.show()


# %%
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

N = int(max(ell[1]) / 2)

rect, M, center = rectify_affine(crop, ell, N)

# 확인: 보정 후 다시 원을 그려서 경계에 맞는지
dbg = rect.copy()
cv2.circle(dbg, (int(center[0]), int(center[1])), N, (255, 0, 255), 1)
plt.imshow(cv2.cvtColor(dbg, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.show()


# %%
# ── 링 묶음 중심 찾기 (보정된 rect에서) ───────────────────
rect_gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)

# 원판 안쪽만 (경계 3% 안쪽) → Otsu → 연회색 영역
inside = np.zeros(rect_gray.shape, np.uint8)
cv2.circle(inside, (int(center[0]), int(center[1])), int(N * 0.97), 255, -1)
t, _ = cv2.threshold(rect_gray[inside > 0], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
_, light = cv2.threshold(rect_gray, t, 255, cv2.THRESH_BINARY)
light[inside == 0] = 0

# 가장 큰 연회색 덩어리(열쇠구멍 모양)의 바깥 테두리 → RANSAC 원
cs, _ = cv2.findContours(light, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
blob = max(cs, key=cv2.contourArea)
ell_ring, inl_ring = ransac_ellipse(blob.reshape(-1, 2).astype(np.float32), thresh=2.0)

ring_c = ell_ring[0]  # 링 묶음 중심
ring_R = max(ell_ring[1]) / 2  # 연회색 링 바깥 반지름
print("ring:", ell_ring, f"inliers {inl_ring.sum()}/{len(inl_ring)}")
print("원판 중심 대비 오프셋:", np.subtract(ring_c, center))

dbg = rect.copy()
cv2.drawContours(dbg, [blob], -1, (0, 255, 255), 1)  # 노랑: 연회색 덩어리 테두리
cv2.ellipse(dbg, ell_ring, (255, 0, 255), 2)  # 보라: 링 원
cv2.circle(dbg, (int(ring_c[0]), int(ring_c[1])), 4, (0, 0, 255), -1)  # 빨강: 링 중심
cv2.circle(dbg, (int(center[0]), int(center[1])), 4, (255, 0, 0), -1)  # 파랑: 원판 중심
plt.imshow(cv2.cvtColor(dbg, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.show()


# %%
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


def fit_ring_ellipses(img, c0, R0, min_r=6, band=0.1, thresh=1.5):
    """바깥 링(c0, R0)에서 시작해 안쪽 경계를 하나씩:
    현재 중심으로 펼치기 → 바로 안쪽 경계 반지름 → 그 경계를 정밀화 → 중심 갱신"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    ells = []
    c, r_cur = tuple(c0), R0
    while True:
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
        ells.append(ell)
        c, r_cur = ell[0], r_fit
    return ells


ring_ells = [ell_ring] + fit_ring_ellipses(rect, ell_ring[0], max(ell_ring[1]) / 2)

dbg = rect.copy()
for k, e in enumerate(ring_ells):
    r = sum(e[1]) / 4
    print(
        f"{k}: r={r:6.1f}  center=({e[0][0]:.1f}, {e[0][1]:.1f})  axes=({e[1][0]:.1f}, {e[1][1]:.1f})"
    )
    cv2.ellipse(dbg, e, (255, 0, 255), 1)
    cv2.circle(dbg, (int(e[0][0]), int(e[0][1])), 2, (0, 0, 255), -1)
plt.imshow(cv2.cvtColor(dbg, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.show()


# %%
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


# ── 실행: 이웃한 경계 두 개 = 링 하나 ──────────────────────

DIR_NAME = ["R", "DR", "D", "DL", "L", "UL", "U", "UR"]
rect_gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
thr = (
    np.percentile(rect_gray[inside > 0], 5) + np.percentile(rect_gray[inside > 0], 95)
) / 2

# 경계 목록: 바깥 검은 원판(원근 보정으로 반지름 N 원이 됨) + 링 묶음 경계들
outer = ((float(center[0]), float(center[1])), (2.0 * N, 2.0 * N), 0.0)
bounds = [outer] + ring_ells

# 이웃한 경계 두 개 = 띠 하나. 검은 띠만 C(구멍 있음), 연회색 띠는 배경이라 건너뜀
dark_rings = []
for k in range(len(bounds) - 1):
    prof = ring_profile(rect_gray, bounds[k], bounds[k + 1])
    if np.median(prof) >= thr:
        print(f"band {k}: light (skip)")
        continue
    dark_rings.append((bounds[k], bounds[k + 1], prof))

n_ring = len(dark_rings)
fig = plt.figure(figsize=(18, max(7, 2.4 * n_ring)))
gs = fig.add_gridspec(n_ring, 2, width_ratios=[1, 1.4])
ax_img = fig.add_subplot(gs[:, 0])
ax_img.imshow(cv2.cvtColor(rect, cv2.COLOR_BGR2RGB))
ax_img.axis("off")

th = np.linspace(0, 2 * np.pi, 361)
results = []
for lv, (e_out, e_in, prof) in enumerate(
    dark_rings, start=1
):  # level 1 = 맨 바깥 검은 띠
    color = plt.cm.tab10((lv - 1) % 10)
    ang, width = find_gap(prof, thr)
    d = to_dir8(ang)
    results.append((lv, ang, width, d))
    print(f"level {lv}: gap {ang:6.1f}°  width {width:5.1f}°  → {d} ({DIR_NAME[d]})")

    # 사진 위 표시: 두 경계(각자 중심)의 가운데를 지나는 선
    (cxo, cyo), (wo, ho), _ = e_out
    (cxi, cyi), (wi, hi), _ = e_in
    ro, ri = (wo + ho) / 4, (wi + hi) / 4
    t = 0.5  # 링 가운데 (바깥 0 ~ 안쪽 1)
    xs = (1 - t) * (cxo + ro * np.cos(th)) + t * (cxi + ri * np.cos(th))
    ys = (1 - t) * (cyo + ro * np.sin(th)) + t * (cyi + ri * np.sin(th))
    ax_img.plot(xs, ys, color=color, lw=1)
    a = np.deg2rad(ang)
    gx = (1 - t) * (cxo + ro * np.cos(a)) + t * (cxi + ri * np.cos(a))
    gy = (1 - t) * (cyo + ro * np.sin(a)) + t * (cyi + ri * np.sin(a))
    cx, cy = (cxo + cxi) / 2, (cyo + cyi) / 2
    ax_img.plot([cx, gx], [cy, gy], color=color, lw=1.5)
    ax_img.plot(gx, gy, "o", color=color, ms=6)
    ax_img.text(gx, gy, f" L{lv}", color=color, fontsize=11, fontweight="bold")

    ax = fig.add_subplot(gs[lv - 1, 1])
    ax.plot(np.arange(len(prof)) * 360 / len(prof), prof, color=color)
    ax.axhline(thr, color="gray", ls=":")
    ax.axvline(ang, color="r")
    ax.set_xlim(0, 360)
    ax.set_xticks(range(0, 361, 45))
    ax.set_title(
        f"level {lv}: {ang:.1f}° (width {width:.1f}°) → {DIR_NAME[d]}", fontsize=9
    )

ax_img.set_title("rect + gap directions")
plt.tight_layout()
plt.show()

# %%
