# %% [0] 설정 ─────────────────────────────────────────────────
"""judge_ring_from_poly를 셀 단위로 펼쳐서 단계마다 그림으로 확인.
VS Code(# %% 셀) 또는 Jupyter에서 위에서부터 한 셀씩 실행.

폴리곤 얻는 방법 (POLY_SOURCE)
    "model" : YOLO seg 모델로 추론 (judge_ring과 같은 방식, conf 최고 1개)
    "label" : YOLO seg 라벨 txt (cls x1 y1 x2 y2 ... 정규화 좌표)
"""
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

LIB_DIR = "~/ros2_lucoCV/src/luco_vision/tools/"                                # ring_lib.py가 있는 폴더
IMG_PATH = str(Path.home() / "datasets/rescue_hazmat/raw/cap_20261125_201830_430.jpg")
POLY_SOURCE = "model"                        # "model" 또는 "label"
MODEL_PATH = "~/luco_ws/model/seg_openvino_model"   # POLY_SOURCE="model"일 때 (tools/paths.py와 같은 위치)
LABEL_PATH = None                            # POLY_SOURCE="label"일 때 (.txt)
CLS_ID = 0                                   # 원형 표적 클래스
IMGSZ = 640

# judge_ring_from_poly 기본값과 같게 (바꿔 가며 실험)
NEED_LEVELS = 3
MIN_GAP_PX = 4.0
MIN_MARGIN = 5.0
CROP_MARGIN = 0.15

sys.path.insert(0, str(Path(LIB_DIR).expanduser().resolve()))
import ring_lib as rl   # noqa: E402

plt.rcParams["figure.dpi"] = 110
# 한글 제목이 네모로 나오지 않게: 설치된 한글 폰트 하나 고르기
from matplotlib import font_manager as _fm  # noqa: E402
for _name in ("Noto Sans CJK KR", "NanumGothic", "Malgun Gothic", "AppleGothic", "Noto Sans KR"):
    if any(f.name == _name for f in _fm.fontManager.ttflist):
        plt.rcParams["font.family"] = _name
        break
plt.rcParams["axes.unicode_minus"] = False


def rgb(img):
    """cv2(BGR / 흑백) → matplotlib용 RGB"""
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def show(imgs, titles=None, cols=None, size=4.5, cmap="gray"):
    imgs = imgs if isinstance(imgs, (list, tuple)) else [imgs]
    cols = cols or len(imgs)
    rows = (len(imgs) + cols - 1) // cols
    fig, axs = plt.subplots(rows, cols, figsize=(size * cols, size * rows), squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for k, im in enumerate(imgs):
        ax = axs.ravel()[k]
        ax.imshow(rgb(im), cmap=cmap if im.ndim == 2 else None)
        if titles:
            ax.set_title(titles[k], fontsize=10)
    plt.tight_layout()
    plt.show()


def draw_ell(img, ell, color, th=2):
    """float 타원을 cv2.ellipse로 그릴 수 있게 그대로 넘김"""
    cv2.ellipse(img, ell, color, th, cv2.LINE_AA)
    cx, cy = map(int, ell[0])
    cv2.drawMarker(img, (cx, cy), color, cv2.MARKER_CROSS, 12, th)
    return img


def fmt_ell(ell):
    (cx, cy), (w, h), a = ell
    return f"center=({cx:.1f}, {cy:.1f})  axes(지름)=({w:.1f}, {h:.1f})  angle={a:.1f}°"


# %% [1] 이미지 + 폴리곤 ──────────────────────────────────────
img = cv2.imread(str(Path(IMG_PATH).expanduser()))
assert img is not None, f"이미지를 못 읽음: {IMG_PATH}"
H, W = img.shape[:2]

if POLY_SOURCE == "model":
    from ultralytics import YOLO
    model = YOLO(str(Path(MODEL_PATH).expanduser()))
    r = model.predict(img, imgsz=IMGSZ, conf=0.05, classes=[CLS_ID], verbose=False)[0]
    assert r.masks is not None and len(r.boxes), "탐지 없음"
    confs = r.boxes.conf.cpu().numpy()
    i = int(confs.argmax())
    poly, conf = np.asarray(r.masks.xy[i], np.float32), float(confs[i])
    print(f"탐지 {len(confs)}개, 최고 conf = {conf:.3f}")
else:
    cands = []
    for line in open(Path(LABEL_PATH).expanduser()):
        v = line.split()
        if len(v) >= 11 and int(v[0]) == CLS_ID:          # 점 5개 이상인 폴리곤만
            xy = (np.array(v[1:], np.float32).reshape(-1, 2) * [W, H]).astype(np.float32)
            cands.append(xy)
    assert cands, "라벨에 해당 클래스 폴리곤 없음"
    poly = max(cands, key=lambda p: cv2.contourArea(p))   # 가장 큰 것
    conf = 1.0

print(f"이미지 {W}x{H}, 폴리곤 점 {len(poly)}개")
vis = img.copy()
cv2.polylines(vis, [poly.astype(np.int32)], True, (0, 255, 0), max(2, W // 400))
show(vis, ["원본 + 폴리곤"], size=8)


# %% [2] 크롭 ─────────────────────────────────────────────────
x1, y1 = poly.min(axis=0)
x2, y2 = poly.max(axis=0)
m = CROP_MARGIN * max(x2 - x1, y2 - y1)
x0, y0 = max(int(x1 - m), 0), max(int(y1 - m), 0)
x3, y3 = min(int(x2 + m), W), min(int(y2 + m), H)
crop = img[y0:y3, x0:x3].copy()
poly_crop = (poly - (x0, y0)).astype(np.float32)

print(f"크롭 [{x0}:{x3}, {y0}:{y3}] → {crop.shape[1]}x{crop.shape[0]}, offset=({x0}, {y0})")
vis = crop.copy()
cv2.polylines(vis, [poly_crop.astype(np.int32)], True, (0, 255, 0), 2)
show(vis, ["크롭 + 폴리곤(크롭 좌표)"], size=6)


# %% [3] 폴리곤 → 초기 타원 ell0 ──────────────────────────────
ell0 = cv2.fitEllipse(poly_crop)
print("ell0 =", ell0)
print("     ", fmt_ell(ell0))
vis = crop.copy()
cv2.polylines(vis, [poly_crop.astype(np.int32)], True, (0, 255, 0), 1)
draw_ell(vis, ell0, (0, 255, 255))
show(vis, ["초록=폴리곤, 노랑=ell0 (fitEllipse)"], size=6)


# %% [4] 바깥 경계 정밀화 (refine_ellipse 안쪽을 펼쳐서) ────────
gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
ell, edge_pts, inl, binary, band_mask = rl.refine_ellipse(crop, ell0, band=0.05, thresh=2.0)

# 띠 안 픽셀로 Otsu → t (refine_ellipse 안에서 쓴 값과 같음)
t_otsu, _ = cv2.threshold(gray[band_mask > 0], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
print(f"띠 반폭 = {max(int(0.05 * (ell0[1][0] + ell0[1][1]) / 4), 2)} px,  Otsu t = {t_otsu:.0f}")
print(f"에지점 {len(edge_pts)}개, 인라이어 {0 if inl is None else int(inl.sum())}개")
if ell is None:
    print("!! REFINE_FAIL: 정밀화 실패 (아래 그림에서 이유 확인)")
else:
    print("ell  =", fmt_ell(ell))

band_vis = crop.copy()
band_vis[band_mask > 0] = (0.5 * band_vis[band_mask > 0] + [0, 90, 0]).astype(np.uint8)

edge_vis = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR) // 3
if inl is not None:
    for (px, py), ok in zip(edge_pts.astype(int), inl):
        edge_vis[py, px] = (0, 255, 0) if ok else (0, 0, 255)

cmp_vis = crop.copy()
draw_ell(cmp_vis, ell0, (0, 255, 255), 1)
if ell is not None:
    draw_ell(cmp_vis, ell, (0, 255, 0), 1)

show([band_vis, binary, edge_vis, cmp_vis],
     ["띠 마스크 (초록)", f"이진화 (t={t_otsu:.0f}, 전체 적용)",
      "띠 안 에지: 초록=인라이어, 빨강=아웃라이어", "노랑=ell0, 초록=정밀화 ell"], cols=2, size=5)

plt.figure(figsize=(7, 2.8))
plt.hist(gray[band_mask > 0].ravel(), bins=64, range=(0, 255), color="gray")
plt.axvline(t_otsu, color="r", label=f"Otsu t={t_otsu:.0f}")
plt.title("띠 안 밝기 히스토그램 (봉우리 2개면 정상)")
plt.legend(); plt.tight_layout(); plt.show()


# %% [5] 이상한 타원 검사 → 원근 보정 ─────────────────────────
assert ell is not None, "REFINE_FAIL — [4]에서 멈춤"
N = int(max(ell[1]) / 2)
ratio = max(ell[1]) / min(ell[1])
print(f"N = {N} (허용 10~{max(crop.shape[:2])}),  장단축비 = {ratio:.2f} (허용 ≤ 3)")
assert 10 <= N <= max(crop.shape[:2]) and ratio <= 3, "REFINE_FAIL: bad ellipse"

rect, M, center = rl.rectify_affine(crop, ell, N=N)
rect_gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
print("M =\n", np.round(M, 3))
print(f"rect {rect.shape[1]}x{rect.shape[0]}, center = {center}")

vis = rect.copy()
cv2.circle(vis, (int(center[0]), int(center[1])), N, (0, 255, 0), 1, cv2.LINE_AA)
show([cmp_vis, vis], ["보정 전 (초록=ell)", f"보정 후 (초록=반지름 N={N} 원)"], size=5.5)


# %% [6] 연회색 링 묶음 찾기 ──────────────────────────────────
inside = np.zeros(rect_gray.shape, np.uint8)
cv2.circle(inside, (int(center[0]), int(center[1])), int(N * 0.97), 255, -1)
t_in, _ = cv2.threshold(rect_gray[inside > 0], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
_, light = cv2.threshold(rect_gray, t_in, 255, cv2.THRESH_BINARY)
light[inside == 0] = 0
cs, _ = cv2.findContours(light, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
print(f"원 안 Otsu t = {t_in:.0f}, 밝은 윤곽 {len(cs)}개")
assert cs, "RING_FAIL: no light region"

blob = max(cs, key=cv2.contourArea)
ell_ring, ring_inl = rl.ransac_ellipse(blob.reshape(-1, 2).astype(np.float32), thresh=2.0)
assert ell_ring is not None, "RING_FAIL: ransac 실패"
print("ell_ring =", fmt_ell(ell_ring), f" 장단축비 {max(ell_ring[1]) / min(ell_ring[1]):.3f} (≤ 1.2)")

vis = rect.copy()
cv2.drawContours(vis, cs, -1, (255, 0, 255), 1)
pts_b = blob.reshape(-1, 2)
for (px, py), ok in zip(pts_b, ring_inl):
    cv2.circle(vis, (int(px), int(py)), 1, (0, 255, 0) if ok else (0, 0, 255), -1)
draw_ell(vis, ell_ring, (255, 200, 0), 1)
show([light, vis], [f"밝은 영역 (t={t_in:.0f}, 0.97N 원 안)",
                    "보라=윤곽들, 점=가장 큰 윤곽(초록 인라이어), 하늘=ell_ring"], size=5.5)


# %% [7] 안쪽 경계 하나씩 (fit_ring_ellipses를 펼쳐서) ─────────
def radial_debug(g, c, r_max, n_th=720, smooth=5):
    """radial_boundaries와 같은 계산 + 그림용 중간값"""
    n_r = int(round(r_max))
    polar = cv2.warpPolar(g, (n_r, n_th), c, r_max, cv2.INTER_LINEAR + cv2.WARP_POLAR_LINEAR)
    r_px = np.arange(n_r) * r_max / n_r
    prof = np.median(polar, axis=0).astype(float)
    prof = np.convolve(prof, np.ones(smooth) / smooth, mode="same")
    thr = (np.percentile(prof, 10) + np.percentile(prof, 90)) / 2
    return polar, r_px, prof, thr, rl.radial_boundaries(g, c, r_max, n_th, smooth)


min_r, band_in, thresh_in, max_iter = 6, 0.1, 1.5, 12
c, r_cur = tuple(ell_ring[0]), max(ell_ring[1]) / 2
my_ells, logs = [], []
for it in range(max_iter):
    polar, r_px, prof, thr_r, bs_all = radial_debug(rect_gray, c, r_cur * 1.05)
    bs = [r for r in bs_all if min_r < r < r_cur * 0.92]
    log = dict(it=it, c=c, r_cur=r_cur, r_px=r_px, prof=prof, thr=thr_r, bs_all=bs_all, bs=bs, polar=polar)
    logs.append(log)
    if not bs:
        log["stop"] = "후보 없음 (정상 종료)"; break
    r_next = max(bs); log["r_next"] = r_next
    e, *_ = rl.refine_ellipse(rect, (c, (2 * r_next, 2 * r_next), 0.0), band=band_in, thresh=thresh_in)
    if e is None:
        log["stop"] = "refine 실패"; break
    r_fit = sum(e[1]) / 4; log["r_fit"] = r_fit
    if abs(r_fit - r_next) > 0.2 * r_next or max(e[1]) / min(e[1]) > 1.2:
        log["stop"] = f"엉뚱한 타원 (r_fit {r_fit:.1f} vs r_next {r_next:.1f}, 비 {max(e[1]) / min(e[1]):.2f})"; break
    if r_fit >= r_cur * 0.95:
        log["stop"] = "바깥 경계로 되돌아감"; break
    my_ells.append(e)
    c, r_cur = e[0], r_fit

for L in logs:
    s = f"[iter {L['it']}] c=({L['c'][0]:.1f},{L['c'][1]:.1f}) r_cur={L['r_cur']:.1f}  경계 {np.round(L['bs_all'], 1)}"
    if "r_next" in L:
        s += f"  → r_next={L['r_next']:.1f}"
    if "r_fit" in L:
        s += f", r_fit={L['r_fit']:.1f}"
    if "stop" in L:
        s += f"  ■ 중단: {L['stop']}"
    print(s)

lib_ells = rl.fit_ring_ellipses(rect, ell_ring[0], max(ell_ring[1]) / 2)
print(f"\n펼친 루프 {len(my_ells)}개 / 라이브러리 {len(lib_ells)}개 (같아야 정상)")

# 반복마다 반지름 프로파일
n = len(logs)
fig, axs = plt.subplots(n, 1, figsize=(8, 2.2 * n), squeeze=False)
for ax, L in zip(axs[:, 0], logs):
    ax.plot(L["r_px"], L["prof"], "k-", lw=1)
    ax.axhline(L["thr"], color="r", ls="--", lw=0.8)
    ax.axvspan(min_r, L["r_cur"] * 0.92, color="g", alpha=0.08)        # 후보 범위
    for b in L["bs_all"]:
        ax.axvline(b, color="b", lw=0.6)
    if "r_next" in L:
        ax.axvline(L["r_next"], color="m", lw=2)
    ax.set_title(f"iter {L['it']}: r_cur={L['r_cur']:.1f}  (초록=후보 범위, 파랑=경계, 보라=r_next)"
                 + (f"  ■ {L['stop']}" if "stop" in L else ""), fontsize=9)
    ax.set_xlabel("반지름 px")
plt.tight_layout(); plt.show()

ring_ells = [ell_ring] + my_ells
vis = rect.copy()
for k, e in enumerate(ring_ells):
    draw_ell(vis, e, rl.LEVEL_COLORS[k % len(rl.LEVEL_COLORS)], 1)
show([logs[0]["polar"], vis], ["iter 0 극좌표 펼침 (가로=반지름, 세로=각도)",
                               "찾은 경계들 (ell_ring + 안쪽)"], size=5.5)


# %% [8] bounds → 띠마다 프로파일 → 검은 띠만 ─────────────────
outer = ((float(center[0]), float(center[1])), (2.0 * N, 2.0 * N), 0.0)
bounds = [outer] + ring_ells
thr = (np.percentile(rect_gray[inside > 0], 5) + np.percentile(rect_gray[inside > 0], 95)) / 2
print(f"thr = {thr:.1f}  (원 안 5%/95% 백분위 중간)")

bands = []
for k in range(len(bounds) - 1):
    prof = rl.ring_profile(rect_gray, bounds[k], bounds[k + 1])
    med = float(np.median(prof))
    bands.append((k, bounds[k], bounds[k + 1], prof, med < thr))
    print(f"  띠 k={k}: 중앙값 {med:6.1f} → {'검은 띠' if med < thr else '밝은 띠 (건너뜀)'}")
dark = [(k, eo, ei, p) for k, eo, ei, p, is_dark in bands if is_dark]

th_deg = np.arange(720) * 0.5
fig, axs = plt.subplots(len(bands), 1, figsize=(9, 1.8 * len(bands)), squeeze=False)
for ax, (k, _, _, prof, is_dark) in zip(axs[:, 0], bands):
    ax.plot(th_deg, prof, color="k" if is_dark else "0.6", lw=1)
    ax.axhline(thr, color="r", ls="--", lw=0.8)
    ax.set_xlim(0, 360); ax.set_ylim(0, 255)
    ax.set_title(f"k={k} {'(검은 띠)' if is_dark else '(밝은 띠)'}", fontsize=9)
axs[-1, 0].set_xlabel("각도 [deg]  (0=오른쪽, 90=아래)")
plt.tight_layout(); plt.show()


# %% [9] 검은 띠마다 구멍 찾기 (find_gap을 펼쳐서) ─────────────
levels = []
fig, axs = plt.subplots(max(len(dark), 1), 1, figsize=(9, 2.0 * max(len(dark), 1)), squeeze=False)
for ax, (lv, (k, e_out, e_in, prof)) in zip(axs[:, 0], enumerate(dark, start=1)):
    raw = prof > thr if np.median(prof) < thr else prof < thr
    closed = rl.close_circular(raw, int(round(8.0 / 0.5)))
    ang, width = rl.find_gap(prof, thr)
    r_mid = (sum(e_out[1]) + sum(e_in[1])) / 8
    gap_px = np.deg2rad(width) * r_mid
    levels.append((lv, k, ang, width, gap_px, e_out, e_in))
    print(f"L{lv} (k={k}): 구멍 {ang:6.1f}° → {rl.DIR_NAME[rl.to_dir8(ang)]:2s}"
          f"  margin {rl.dir_margin(ang):4.1f}°  폭 {width:5.1f}°  r_mid {r_mid:5.1f}px  gap {gap_px:5.1f}px")

    ax.plot(th_deg, prof, "k-", lw=1)
    ax.axhline(thr, color="r", ls="--", lw=0.8)
    ax.fill_between(th_deg, 0, 255, where=raw, color="orange", alpha=0.25, step="mid")
    ax.fill_between(th_deg, 0, 40, where=closed, color="b", alpha=0.4, step="mid")
    ax.axvline(ang, color="g", lw=2)
    for b in np.arange(22.5, 360, 45):
        ax.axvline(b, color="0.7", lw=0.6, ls=":")
    ax.set_xlim(0, 360); ax.set_ylim(0, 255)
    ax.set_title(f"L{lv}: 주황=링 색 아님(원본), 파랑=8° 메운 뒤, 초록=구멍 중심 {ang:.1f}°, 점선=방향 경계",
                 fontsize=9)
plt.tight_layout(); plt.show()

# 극좌표로 펼친 rect 위에 구멍 각도 표시
polar_full = cv2.warpPolar(rect, (N, 720), center, N, cv2.INTER_LINEAR + cv2.WARP_POLAR_LINEAR)
pv = polar_full.copy()
for lv, k, ang, width, gap_px, e_out, e_in in levels:
    row = int(round(ang / 0.5)) % 720
    rr = int((sum(e_out[1]) + sum(e_in[1])) / 8)
    cv2.circle(pv, (rr, row), 6, rl.LEVEL_COLORS[(lv - 1) % 8], -1)
show(pv, ["rect 극좌표 펼침 (가로=반지름, 세로=각도 0→360 아래로), 점=찾은 구멍"], size=7)


# %% [10] 탭 기준 상대 방향 + 상태 판정 + 라이브러리 결과와 비교 ──
tab = levels[0][2] if dark and dark[0][0] == 0 else None
print("tab_angle =", None if tab is None else f"{tab:.1f}°",
      "" if tab is not None else "(첫 검은 띠가 k=0이 아님 → 상대 방향 없음)")
for lv, k, ang, width, gap_px, *_ in levels:
    s = f"L{lv}: {ang:6.1f}° → {rl.DIR_NAME[rl.to_dir8(ang)]}"
    if tab is not None:
        rel = (ang - tab) % 360
        s += f" | tab 기준 {rel:6.1f}° → {rl.to_dir8(rel)} (margin {rl.dir_margin(rel):4.1f}°)"
    print(s)

need = levels[:NEED_LEVELS]
if len(levels) < NEED_LEVELS:
    status = f"FEW_LEVELS ({len(levels)} < {NEED_LEVELS})"
elif any(g < MIN_GAP_PX for _, _, _, _, g, *_ in need):
    status = "LOW_RES"
elif any(rl.dir_margin(a) < MIN_MARGIN for _, _, a, *_ in need):
    status = "AMBIGUOUS"
else:
    status = "OK"
print("\n펼친 계산의 상태 :", status)

res = rl.judge_ring_from_poly(img, poly, conf=conf, need_levels=NEED_LEVELS,
                              min_gap_px=MIN_GAP_PX, min_margin=MIN_MARGIN, crop_margin=CROP_MARGIN)
print("라이브러리 결과   :")
rl.print_result(res)

out = rl.draw_rect_overlay(res)
show([rl.draw_frame_overlay(img, res)] + ([out] if out is not None else []),
     ["draw_frame_overlay", "draw_rect_overlay"], size=6)
