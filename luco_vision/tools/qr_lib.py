"""QR 판독 라이브러리 (YOLO 세그로 스티커 위치 → 원 바깥 흰색 → WeChat QR).
explore_qr 셀 내용을 함수로 모은 것 (matplotlib 없음) + cv2 오버레이 + 여러 프레임 다수결.

흐름:
    reader, mode = make_reader(wechat_dir)   WeChat 판독기 (모델 있으면 CNN, 없으면 기본 모드)
    res = read_qr(img, model, reader)        프레임 한 장 → QRResult
    voter.add(res)                           같은 글자가 need번 나오면 확정
"""
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


# ── 파라미터 ────────────────────────────────────────────────
@dataclass
class QRParams:
    cls_id: int = 2                  # qr
    imgsz: int = 640
    conf_min: float = 0.25
    crop_margin: float = 0.15        # 박스를 이만큼 키워서 크롭
    scale: float = 0.94              # 마스크 타원 반지름 비율 (1보다 크면 키움)
    pad: int = 20                    # 둘레 흰 여백(px)
    retry_scales: tuple = (2.0,)     # 원본 크기로 실패하면 이 배율로 확대해서 다시 시도


@dataclass
class QRResult:
    ok: bool
    msg: str = ""
    text: str = None                 # 읽은 글자 (여러 개면 첫 번째)
    texts: tuple = ()
    pts: np.ndarray = None           # QR 네 꼭짓점 (원본 좌표, (4,2))
    conf: float = 0.0
    poly: np.ndarray = None          # YOLO 폴리곤 (원본 좌표)
    used_scale: float = None         # 몇 배 확대에서 읽혔는지
    debug: dict = field(default_factory=dict)


# ── WeChat 판독기 ───────────────────────────────────────────
def _wechat_class():
    if hasattr(cv2, "wechat_qrcode") and hasattr(cv2.wechat_qrcode, "WeChatQRCode"):
        return cv2.wechat_qrcode.WeChatQRCode
    if hasattr(cv2, "wechat_qrcode_WeChatQRCode"):
        return cv2.wechat_qrcode_WeChatQRCode
    raise RuntimeError("WeChat QR 없음: opencv-contrib-python 하나만 설치돼 있는지 확인")


def make_reader(wechat_dir=None):
    """(판독기, 모드 문자열) 반환.
    OpenCV 4.x: detect.prototxt/.caffemodel + sr.prototxt/.caffemodel (인자 4개)
    OpenCV 5.x: detect.onnx + sr.onnx (인자 2개)
    모델이 없거나 불러오기 실패하면 모델 없는 기본 모드로."""
    WC = _wechat_class()
    if wechat_dir:
        d = Path(wechat_dir).expanduser()
        tries = []
        if (d / "detect.onnx").exists() and (d / "sr.onnx").exists():
            tries.append(("cnn(onnx)", (str(d / "detect.onnx"), str(d / "sr.onnx"))))
        caffe = [d / f for f in ("detect.prototxt", "detect.caffemodel", "sr.prototxt", "sr.caffemodel")]
        if all(f.exists() for f in caffe):
            tries.append(("cnn(caffe)", tuple(str(f) for f in caffe)))
        for mode, args in tries:
            try:
                return WC(*args), mode
            except Exception as e:                 # 버전에 안 맞는 형식이면 다음 것
                print(f"[qr] {mode} 불러오기 실패 ({cv2.__version__}): {type(e).__name__}")
    return WC(), "basic"


# ── 프레임 한 장 → QR ───────────────────────────────────────
def detect(img, model, p=QRParams()):
    """YOLO 탐지 → (폴리곤, 박스, 신뢰도). 없으면 None"""
    r = model.predict(img, imgsz=p.imgsz, conf=p.conf_min, classes=[p.cls_id],
                      retina_masks=True, verbose=False)[0]
    if r.masks is None or len(r.boxes) == 0:
        return None
    conf = r.boxes.conf.cpu().numpy()
    i = int(conf.argmax())
    return r.masks.xy[i], r.boxes.xyxy.cpu().numpy()[i], float(conf[i])


def make_clean(img, poly, box=None, p=QRParams()):
    """크롭 → 타원 마스크 바깥을 흰색 → 흰 여백. (clean, (x1, y1)) 반환"""
    poly = np.asarray(poly, np.float32)
    if box is None:
        bx, by, bw, bh = cv2.boundingRect(poly.astype(np.int32))
        box = (bx, by, bx + bw, by + bh)
    x1, y1, x2, y2 = np.asarray(box).astype(int)
    m = int(p.crop_margin * max(x2 - x1, y2 - y1))
    x1, y1 = max(x1 - m, 0), max(y1 - m, 0)
    x2, y2 = min(x2 + m, img.shape[1]), min(y2 + m, img.shape[0])
    crop = img[y1:y2, x1:x2]
    poly_i = (poly - [x1, y1]).astype(np.int32)

    (cx, cy), (ax1, ax2), ang = cv2.fitEllipse(poly_i)
    mask = np.zeros(crop.shape[:2], np.uint8)
    cv2.ellipse(mask, ((cx, cy), (ax1 * p.scale, ax2 * p.scale), ang), 255, -1)

    clean = crop.copy()
    clean[mask == 0] = 255
    clean = cv2.copyMakeBorder(clean, p.pad, p.pad, p.pad, p.pad,
                               cv2.BORDER_CONSTANT, value=(255, 255, 255))
    return clean, (x1, y1)


def decode(reader, img):
    """WeChat 판독 → (글자 튜플, 꼭짓점 리스트)"""
    texts, pts = reader.detectAndDecode(img)
    texts = tuple(t for t in texts if t)
    return texts, list(pts) if pts is not None else []


def read_qr_from_poly(img, poly, reader, box=None, conf=1.0, p=QRParams()):
    """폴리곤이 주어졌을 때 판독 (모델 없이 테스트 가능)"""
    res = QRResult(ok=False, conf=conf, poly=np.asarray(poly, np.float32))
    if len(poly) < 5:
        res.msg = "polygon too small"
        return res
    clean, (x1, y1) = make_clean(img, poly, box, p)
    res.debug = dict(clean=clean, offset=(x1, y1))

    for s in (1.0,) + tuple(p.retry_scales):
        src = clean if s == 1.0 else cv2.resize(clean, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        texts, pts = decode(reader, src)
        if texts:
            res.ok, res.texts, res.text, res.used_scale = True, texts, texts[0], s
            if pts:   # clean 좌표 → 원본 좌표
                res.pts = np.asarray(pts[0], np.float32).reshape(-1, 2) / s - p.pad + [x1, y1]
            res.msg = f"'{res.text}'  (x{s:g})"
            return res
    res.msg = "found sticker, QR not decoded"
    return res


def read_qr(img, model, reader, p=QRParams()):
    """프레임 한 장 → QRResult"""
    det = detect(img, model, p)
    if det is None:
        return QRResult(ok=False, msg="no detection")
    poly, box, conf = det
    return read_qr_from_poly(img, poly, reader, box, conf, p)


# ── 여러 프레임 다수결 ──────────────────────────────────────
class QRVoter:
    """최근 n프레임에서 같은 글자가 need번 이상 나오면 확정.
    한 번 잘못 읽힌 글자(오독)로 바로 답하지 않으려는 용도."""

    def __init__(self, n=30, need=3):
        self.n, self.need = n, need
        self.reset()

    def reset(self):
        self.hist = deque(maxlen=self.n)   # 프레임마다 글자 또는 None
        self.result = None

    def add(self, res):
        self.hist.append(res.text if res.ok else None)
        if self.result is None:
            c = Counter(t for t in self.hist if t)
            if c:
                t, k = c.most_common(1)[0]
                if k >= self.need:
                    self.result = t
        return self.result

    def lines(self):
        c = Counter(t for t in self.hist if t)
        read = sum(1 for t in self.hist if t)
        out = [f"read {read}/{len(self.hist)} frames"]
        out += [f"  {k}x  '{t}'" for t, k in c.most_common(3)]
        return out


# ── cv2 오버레이 ────────────────────────────────────────────
GREEN, RED, YELLOW, GRAY = (0, 200, 0), (0, 0, 255), (0, 220, 255), (160, 160, 160)


def put_lines(img, lines, org=(10, 30), scale=0.7, color=(255, 255, 255)):
    x, y = org
    for s in lines:
        cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)
        y += int(32 * scale / 0.7)
    return img


def draw_frame_overlay(img, res):
    """원본 위: 폴리곤 (읽음=초록, 스티커만 찾음=노랑, 실패=빨강) + QR 꼭짓점"""
    vis = img.copy()
    color = GREEN if res.ok else (YELLOW if res.poly is not None else RED)
    if res.poly is not None:
        cv2.polylines(vis, [res.poly.astype(np.int32)], True, color, 3)
    if res.pts is not None:
        cv2.polylines(vis, [res.pts.astype(np.int32)], True, (255, 0, 255), 3)
        cv2.circle(vis, tuple(res.pts[0].astype(int)), 10, (255, 0, 255), -1)   # 0번 꼭짓점
    return vis


def draw_clean(res, size=720):
    """판독기에 들어간 이미지 (흰색 채운 크롭)"""
    out = np.zeros((size, size, 3), np.uint8)
    c = res.debug.get("clean")
    if c is None:
        return out
    s = size / max(c.shape[:2])
    v = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
    out[:v.shape[0], :v.shape[1]] = v
    return out
