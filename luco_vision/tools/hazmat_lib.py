"""하즈맷 표지판 인식 라이브러리 (별도 detect 모델, Ultralytics .pt).
ring_lib / rot_lib / qr_lib와 같은 모양으로 맞춘 것 (matplotlib 없음) + cv2 오버레이 + 다수결.

흐름:
    res = detect_hazmat(img, model)     프레임 한 장 → HazmatResult (박스 여러 개)
    voter.add(res)                      최근 n프레임 중 need프레임 이상 보인 클래스를 확정
"""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class HazmatParams:
    imgsz: int = 640
    conf_min: float = 0.5


@dataclass
class Det:
    cls: int
    name: str
    conf: float
    box: np.ndarray          # x1, y1, x2, y2 (원본 좌표)


@dataclass
class HazmatResult:
    dets: list = field(default_factory=list)   # Det 목록 (신뢰도 높은 순)
    infer_ms: float = 0.0

    @property
    def ok(self):
        return len(self.dets) > 0

    @property
    def msg(self):
        if not self.dets:
            return "no hazmat"
        return ", ".join(f"{d.name} {d.conf:.2f}" for d in self.dets)


def detect_hazmat(img, model, p=HazmatParams()):
    """프레임 한 장 → HazmatResult"""
    r = model.predict(img, imgsz=p.imgsz, conf=p.conf_min, verbose=False)[0]
    res = HazmatResult(infer_ms=sum(r.speed.values()) if getattr(r, "speed", None) else 0.0)
    if r.boxes is None or len(r.boxes) == 0:
        return res
    cls = r.boxes.cls.cpu().numpy().astype(int)
    conf = r.boxes.conf.cpu().numpy()
    xyxy = r.boxes.xyxy.cpu().numpy()
    for k in np.argsort(-conf):
        res.dets.append(Det(int(cls[k]), model.names[int(cls[k])], float(conf[k]), xyxy[k]))
    return res


# ── 여러 프레임 다수결 ──────────────────────────────────────
class HazmatVoter:
    """최근 n프레임에서 클래스별로 '보인 프레임 수'를 세서, need 이상이면 확정.
    한 프레임에 표지판이 여러 개여도 클래스마다 따로 셈 (같은 클래스가 두 개면 한 번만)."""

    def __init__(self, n=15, need=10):
        self.n, self.need = n, need
        self.reset()

    def reset(self):
        self.hist = deque(maxlen=self.n)   # 프레임마다 {name: 최고 conf}

    def add(self, res):
        frame = {}
        for d in res.dets:
            frame[d.name] = max(frame.get(d.name, 0.0), d.conf)
        self.hist.append(frame)

    def table(self):
        """[(name, 보인 프레임 수, 평균 conf, 확정 여부)] 많이 보인 순"""
        cnt, csum = Counter(), defaultdict(float)
        for f in self.hist:
            for name, c in f.items():
                cnt[name] += 1
                csum[name] += c
        return [(nm, k, csum[nm] / k, k >= self.need) for nm, k in cnt.most_common()]

    def confirmed(self):
        return [nm for nm, _, _, ok in self.table() if ok]

    def lines(self, top=5):
        out = [f"[vote {len(self.hist)}f, need {self.need}]"]
        for nm, k, c, ok in self.table()[:top]:
            out.append(f"{'*' if ok else ' '} {nm}  {k}f  avg {c:.2f}")
        return out


# ── 정답 라벨과 비교 (폴더 모드 평가용) ─────────────────────
def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def load_yolo_labels(txt, w, h):
    """YOLO 박스 라벨 txt → [(cls, box xyxy)]. 폴리곤 라벨이면 둘레 박스로"""
    out = []
    for line in open(txt):
        v = line.split()
        if len(v) < 5:
            continue
        c, xs = int(v[0]), np.array(v[1:], np.float32)
        if len(xs) == 4:
            cx, cy, bw, bh = xs
            box = [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]
        else:
            px, py = xs[0::2] * w, xs[1::2] * h
            box = [px.min(), py.min(), px.max(), py.max()]
        out.append((c, np.array(box)))
    return out


def match(dets, gts, thr=0.5):
    """IoU 기준 짝짓기 → (맞음, 틀린 클래스 [(정답, 예측)], 남은 예측 수, 놓친 정답 수)"""
    used, tp, wrong = set(), 0, []
    for gc, gb in gts:
        best, bi = thr, None
        for i, d in enumerate(dets):
            if i in used:
                continue
            v = iou(gb, d.box)
            if v >= best:
                best, bi = v, i
        if bi is None:
            continue
        used.add(bi)
        if dets[bi].cls == gc:
            tp += 1
        else:
            wrong.append((gc, dets[bi].cls))
    fp = len(dets) - len(used)
    fn = len(gts) - tp - len(wrong)
    return tp, wrong, fp, fn


# ── cv2 오버레이 ────────────────────────────────────────────
PALETTE = [(255, 56, 56), (255, 157, 151), (255, 112, 31), (255, 178, 29), (207, 210, 49),
           (72, 249, 10), (146, 204, 23), (61, 219, 134), (26, 147, 52), (0, 212, 187),
           (44, 153, 168), (0, 194, 255), (52, 69, 147), (100, 115, 255), (0, 24, 236)]


def color(c):
    r, g, b = PALETTE[c % len(PALETTE)]
    return (b, g, r)


def put_lines(img, lines, org=(10, 30), scale=0.7, color_=(255, 255, 255)):
    x, y = org
    for s in lines:
        cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color_, 2, cv2.LINE_AA)
        y += int(32 * scale / 0.7)
    return img


def draw_dets(img, res, gts=None, names=None):
    """박스 + '이름 conf'. gts가 있으면 정답 박스를 흰 점선 느낌(얇은 선)으로 같이"""
    vis = img.copy()
    if gts:
        for gc, gb in gts:
            b = gb.astype(int)
            cv2.rectangle(vis, tuple(b[:2]), tuple(b[2:]), (255, 255, 255), 1)
            label = names[gc] if names else str(gc)
            cv2.putText(vis, f"GT {label}", (b[0], b[3] + 22), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 255), 2, cv2.LINE_AA)
    for d in res.dets:
        b = d.box.astype(int)
        col = color(d.cls)
        cv2.rectangle(vis, tuple(b[:2]), tuple(b[2:]), col, 3)
        t = f"{d.name} {d.conf:.2f}"
        (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        y = max(b[1], th + 8)
        cv2.rectangle(vis, (b[0], y - th - 8), (b[0] + tw + 6, y), col, -1)
        cv2.putText(vis, t, (b[0] + 3, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return vis


def crops_strip(img, res, size=180, n=4):
    """신뢰도 높은 박스 n개를 잘라 세로로 붙인 미리보기 (헷갈리는 쌍 확인용)"""
    out = np.zeros((size * n, size, 3), np.uint8)
    for k, d in enumerate(res.dets[:n]):
        x1, y1, x2, y2 = d.box.astype(int)
        c = img[max(y1, 0):y2, max(x1, 0):x2]
        if c.size == 0:
            continue
        s = (size - 30) / max(c.shape[:2])
        c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        y0 = k * size
        out[y0:y0 + c.shape[0], :c.shape[1]] = c
        put_lines(out, [f"{d.name[:16]} {d.conf:.2f}"], org=(4, y0 + size - 8), scale=0.45, color_=color(d.cls))
    return out
