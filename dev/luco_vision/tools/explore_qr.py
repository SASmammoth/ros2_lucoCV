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
    str(Path.home() / "datasets/rescue_hazmat/label_sets/victim_box_etc/tool_test/cap_20261127_020008_507.jpg")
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
    img, imgsz=640, conf=0.25, classes=[2], retina_masks=True, verbose=False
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
poly_i = (polys[i] - [x1, y1]).astype(np.int32)
mask = np.zeros(crop.shape[:2], np.uint8)
cv2.fillPoly(mask, [poly_i], 255)

# 마스크를 조금 키우기: QR 모서리가 원 경계에 가까워서, 마스크가 몇 % 작게 잡히면 모서리가 지워짐
(cx, cy), (ax1, ax2), ang = cv2.fitEllipse(poly_i)
s = 0.94  # 반지름 95% = 5% 줄임 (1보다 크면 키움)
mask = np.zeros(crop.shape[:2], np.uint8)
cv2.ellipse(mask, ((cx, cy), (ax1 * s, ax2 * s), ang), 255, -1)

clean = crop.copy()
clean[mask == 0] = 255  # 원 바깥 = 흰색
clean = cv2.copyMakeBorder(
    clean,
    20,
    20,
    20,
    20,  # 둘레 흰 여백 추가
    cv2.BORDER_CONSTANT,
    value=(255, 255, 255),
)


plt.imshow(cv2.cvtColor(clean, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.title("frame")
plt.show()


# %%
from tools.paths import WECHAT_DIR

W = str(WECHAT_DIR) + "/"
wq = cv2.wechat_qrcode_WeChatQRCode(
    W + "detect.prototxt",
    W + "detect.caffemodel",
    W + "sr.prototxt",
    W + "sr.caffemodel",
)

datas, pts = wq.detectAndDecode(clean)  # 흰색 채운 BGR 크롭 그대로
print(datas)  # 문자열 튜플. 못 읽으면 ()
