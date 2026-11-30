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
    str(Path.home() / "datasets/rescue_hazmat/label_sets/victim_box_etc/tool_test/cap_20261127_011636_709.jpg")
)  # BGR, (H, W, 3), uint8
if img is None:
    raise FileNotFoundError("못 읽음")
# %%
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.title("frame")
plt.show()

# %%
r = model.predict(
    img, imgsz=640, conf=0.25, classes=[1], retina_masks=True, verbose=False
)[0]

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
g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
g = cv2.GaussianBlur(g, (5, 5), 0)  # 노이즈 완화

poly_i = poly_crop.astype(np.int32)
mask = np.zeros(g.shape, np.uint8)
cv2.fillPoly(mask, [poly_i], 255)  # 뚜껑 영역 = 255

_, _, bw, bh = cv2.boundingRect(poly_i)
D = max(bw, bh)  # 뚜껑 지름(px). 이후 크기는 전부 D 기준

k = max(3, int(0.06 * D))  # 커널 지름 → 각 방향으로 약 3%씩 줄어듦
ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
(cx, cy), (ax1, ax2), angle = cv2.fitEllipse(poly_i)  # 중심, 축 길이(지름), 기울기
s = 0.90  # 반지름 90%만 남김 = -10%
mask_in = np.zeros(g.shape, np.uint8)
cv2.ellipse(mask_in, ((cx, cy), (ax1 * s, ax2 * s), angle), 255, -1)  # -1 = 내부 채우기
med = np.median(g[mask_in > 0])                  # 마스크 안의 "보통 밝기"
dark = ((g < 0.5 * med) & (mask_in > 0)).astype(np.uint8) * 255
med = np.median(g[mask_in > 0])                  # 마스크 안의 "보통 밝기"
dark = ((g < 0.5 * med) & (mask_in > 0)).astype(np.uint8) * 255

med = np.median(g[mask_in > 0])  # 마스크 안의 "보통 밝기"
dark = ((g < 0.5 * med) & (mask_in > 0)).astype(np.uint8) * 255

ko = max(3, int(0.02 * D))
dark_o = cv2.morphologyEx(
    dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ko, ko))
)

# %%
n, lab, stats, cents = cv2.connectedComponentsWithStats(dark_o)
best = None
for j in range(1, n):  # 0번은 배경
    area = stats[j, cv2.CC_STAT_AREA]
    if not (0.001 * D * D < area < 0.03 * D * D):  # 크기 범위 (실측으로 조정)
        continue
    pts = np.column_stack(np.where(lab == j))[:, ::-1].astype(np.float32)  # (x, y)
    (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
    print(j, area, area / (D * D), round(fill, 2))
    fill = area / max(rw * rh, 1)  # 꽉 찬 정도 (사각형이면 1에 가까움)
    if fill < 0.7:
        continue
    if best is None or area > best[0]:
        best = (area, cents[j])
if best is None:
    raise RuntimeError("점 못 찾음")
dot = best[1] + [x1, y1]  # 원본 이미지 좌표로

M = cv2.moments(poly_i)
c = np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]]) + [x1, y1]
ang = np.degrees(np.arctan2(dot[1] - c[1], dot[0] - c[0]))  # 0°=오른쪽, 시계방향 +
print(ang)

# %%
fig, ax = plt.subplots(1, 3, figsize=(12, 4))
ax[0].imshow(mask_in, cmap="gray")
ax[0].set_title("mask_in")
ax[1].imshow(dark, cmap="gray")
ax[1].set_title("dark")
ax[2].imshow(dark_o, cmap="gray")
ax[2].set_title("opened")
for a in ax:
    a.axis("off")
plt.show()


# %%
def get_angle(img, conf_min=0.25):
    """프레임 한 장 → (각도[deg], 점 좌표, 중심 좌표). 실패하면 None
    각도: 0° = 오른쪽, 시계방향 +, 범위 -180~180"""
    r = model.predict(
        img, imgsz=640, conf=conf_min, classes=[1], retina_masks=True, verbose=False
    )[0]
    if r.masks is None:
        return None
    conf = r.boxes.conf.cpu().numpy()
    i = int(conf.argmax())

    # 크롭
    x1, y1, x2, y2 = r.boxes.xyxy.cpu().numpy()[i].astype(int)
    m = int(0.15 * max(x2 - x1, y2 - y1))
    x1, y1 = max(x1 - m, 0), max(y1 - m, 0)
    x2, y2 = min(x2 + m, img.shape[1]), min(y2 + m, img.shape[0])
    crop = img[y1:y2, x1:x2]
    poly_i = (r.masks.xy[i] - [x1, y1]).astype(np.int32)

    # 이진화
    g = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, _, bw, bh = cv2.boundingRect(poly_i)
    D = max(bw, bh)
    (cx, cy), (ax1, ax2), angle = cv2.fitEllipse(poly_i)
    s = 0.90
    mask_in = np.zeros(g.shape, np.uint8)
    cv2.ellipse(mask_in, ((cx, cy), (ax1 * s, ax2 * s), angle), 255, -1)
    med = np.median(g[mask_in > 0])
    dark = ((g < 0.5 * med) & (mask_in > 0)).astype(np.uint8) * 255
    ko = max(3, int(0.02 * D))
    dark_o = cv2.morphologyEx(
        dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ko, ko))
    )

    # 점 고르기
    n, lab, stats, cents = cv2.connectedComponentsWithStats(dark_o)
    best = None
    for j in range(1, n):
        area = stats[j, cv2.CC_STAT_AREA]
        if not (0.001 * D * D < area < 0.03 * D * D):
            continue
        pts = np.column_stack(np.where(lab == j))[:, ::-1].astype(np.float32)
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
        fill = area / max(rw * rh, 1)
        if fill < 0.7:
            continue
        if best is None or area > best[0]:
            best = (area, cents[j])
    if best is None:
        return None

    # 각도 (원본 좌표 기준)
    dot = best[1] + [x1, y1]
    M = cv2.moments(poly_i)
    c = np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]]) + [x1, y1]
    ang = np.degrees(np.arctan2(dot[1] - c[1], dot[0] - c[0]))
    return ang, dot, c


print(get_angle(img))

# %%
import time

pipe = rs.pipeline()
cfg = rs.config()
cfg.enable_stream(rs.stream.color, 1920, 1080, rs.format.bgr8, 30)
pipe.start(cfg)
for _ in range(30):  # 자동 노출 안정화
    pipe.wait_for_frames()

ts, angs = [], []
T = 15.0  # 모을 시간(초)
t0 = time.time()
try:
    while time.time() - t0 < T:
        f = pipe.wait_for_frames().get_color_frame()
        frame = np.asanyarray(f.get_data()).copy()
        out = get_angle(frame)
        if out is None:
            continue  # 못 찾은 프레임은 건너뜀
        ts.append(time.time() - t0)
        angs.append(out[0])
finally:
    pipe.stop()

print(f"{len(angs)}개, {len(angs) / T:.1f} 프레임/초")

plt.plot(ts, angs, ".")
plt.xlabel("t [s]")
plt.ylabel("angle [deg]")
plt.grid()
plt.show()


# %%
def wrap180(d):
    return (d + 180) % 360 - 180


# %%
import time

SKIP_T = 1.0  # 시작 후 이 시간(초)까지는 버림 (팔 멈춘 직후 흔들림, 노출 변화)
MIN_N = 30  # 판정하려면 최소 이만큼 샘플 필요
STOP_DEG = 10.0  # 이만큼 돌면 판정하고 정지
MAX_T = 30.0  # 이 시간 안에 못 정하면 포기
MAX_JUMP = 20.0  # 한 프레임 변화가 이보다 크면 잘못 잡은 점 → 버림


def wrap180(d):
    return (d + 180) % 360 - 180


pipe = rs.pipeline()
cfg = rs.config()
cfg.enable_stream(rs.stream.color, 1920, 1080, rs.format.bgr8, 30)
pipe.start(cfg)
for _ in range(30):
    pipe.wait_for_frames()

ts, angs = [], []  # angs = 펼친 각도
result, slope, rejects = None, 0.0, 0
t0 = time.time()
try:
    while True:
        f = pipe.wait_for_frames().get_color_frame()
        t = time.time() - t0  # 프레임 받은 직후 시각
        if t > MAX_T:
            break
        if t < SKIP_T:
            continue  # 앞부분은 계산도 안 함

        out = get_angle(np.asanyarray(f.get_data()).copy())
        if out is None:
            continue
        a = out[0]

        if angs:
            d = wrap180(a - angs[-1])
            if abs(d) > MAX_JUMP:  # 튄 값
                rejects += 1
                if rejects > 10:  # 계속 튀면 기준점이 잘못된 것 → 처음부터
                    ts, angs, rejects = [], [], 0
                continue
            a = angs[-1] + d
        rejects = 0
        ts.append(t)
        angs.append(a)

        if len(angs) >= MIN_N:
            slope, b = np.polyfit(ts, angs, 1)
            change = slope * (ts[-1] - ts[0])  # 직선 위에서 처음~끝 변화량
            if abs(change) >= STOP_DEG:
                result = "CW" if slope > 0 else "CCW"
                break
finally:
    pipe.stop()

print(
    f"결과: {result}  ({ts[-1]:.1f}초, 샘플 {len(angs)}개, {slope:+.2f} deg/s)"
    if result
    else f"판정 실패 (샘플 {len(angs)}개)"
)

plt.plot(ts, angs, ".", label="unwrapped")
if result:
    tt = np.array([ts[0], ts[-1]])
    plt.plot(tt, slope * tt + b, "r-", label=f"fit {slope:+.2f} deg/s")
plt.xlabel("t [s]")
plt.ylabel("angle [deg]")
plt.legend()
plt.grid()
plt.show()

# %%
