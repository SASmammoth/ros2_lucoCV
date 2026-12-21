"""회전 원판(rot_motion) 판정 라이브러리.
explore_rot.py에서 셀로 검증한 내용을 함수로 모은 것 (matplotlib 없음) + cv2 오버레이.

흐름:
    get_angle(img, model)        프레임 한 장 → 점 각도 (AngleResult)
    RotTracker.add(t, angle)     프레임마다 각도를 펴서 쌓고, STOP_DEG만큼 돌면 CW/CCW 판정
    judge_rotation(grab, model)  위 두 개를 묶은 루프 (로봇에서 바로 쓰는 용도)

각도 기준: 이미지 좌표, 0° = 오른쪽, 시계방향 +  (y축이 아래라서 화면에서 시계방향이 +)
"""
import time
from dataclasses import dataclass, field

import cv2
import numpy as np


# ── 파라미터 ────────────────────────────────────────────────
@dataclass
class RotParams:
    cls_id: int = 1            # rot_motion
    imgsz: int = 640
    conf_min: float = 0.25     # 탐지 최소 신뢰도
    crop_margin: float = 0.15  # 박스를 이만큼 키워서 크롭
    shrink: float = 0.65       # 마스크 타원 반지름을 이 비율로 줄임 (캔 옆면 그늘 제거)
    dark_ratio: float = 0.5    # 마스크 안 중앙값의 이 비율보다 어두우면 '어두운 픽셀'
    open_frac: float = 0.02    # 열림 커널 = 지름 × 이 값 (얇은 선 제거)
    area_min: float = 0.001    # 점 넓이 범위 (지름² 대비)
    area_max: float = 0.03
    fill_min: float = 0.7      # 꽉 찬 정도 최소값 (넓이 / minAreaRect 넓이)


@dataclass
class AngleResult:
    ok: bool
    msg: str = ""
    angle: float = None        # deg, -180~180
    dot: np.ndarray = None     # 점 중심 (원본 좌표)
    center: np.ndarray = None  # 뚜껑 중심 (원본 좌표)
    conf: float = 0.0
    poly: np.ndarray = None    # YOLO 폴리곤 (원본 좌표)
    debug: dict = field(default_factory=dict)


def wrap180(d):
    """각도 차이를 -180~180으로 접기"""
    return (d + 180) % 360 - 180


# ── 프레임 한 장 → 각도 ─────────────────────────────────────
def detect(img, model, p=RotParams()):
    """YOLO 탐지 → (폴리곤(원본 좌표), 박스 xyxy, 신뢰도). 없으면 None"""
    r = model.predict(img, imgsz=p.imgsz, conf=p.conf_min, classes=[p.cls_id],
                      retina_masks=True, verbose=False)[0]
    if r.masks is None or len(r.boxes) == 0:
        return None
    conf = r.boxes.conf.cpu().numpy()
    i = int(conf.argmax())
    return r.masks.xy[i], r.boxes.xyxy.cpu().numpy()[i], float(conf[i])


def find_dot(img, poly, box=None, conf=1.0, p=RotParams()):
    """폴리곤이 주어졌을 때 고전 CV로 점을 찾고 각도 계산 (모델 없이 테스트 가능)"""
    res = AngleResult(ok=False, conf=conf, poly=np.asarray(poly, np.float32))
    if len(poly) < 5:
        res.msg = "polygon too small"
        return res

    # 크롭 (박스가 없으면 폴리곤으로 박스 계산)
    if box is None:
        bx, by, bw, bh = cv2.boundingRect(res.poly.astype(np.int32))
        box = (bx, by, bx + bw, by + bh)
    x1, y1, x2, y2 = np.asarray(box).astype(int)
    m = int(p.crop_margin * max(x2 - x1, y2 - y1))
    x1, y1 = max(x1 - m, 0), max(y1 - m, 0)
    x2, y2 = min(x2 + m, img.shape[1]), min(y2 + m, img.shape[0])
    crop = img[y1:y2, x1:x2]
    poly_i = (res.poly - [x1, y1]).astype(np.int32)

    # 이진화: 줄인 타원 마스크 안에서 중앙값 대비 어두운 픽셀
    g = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, _, bw, bh = cv2.boundingRect(poly_i)
    D = max(bw, bh)
    (cx, cy), (ax1, ax2), ang_e = cv2.fitEllipse(poly_i)
    mask_in = np.zeros(g.shape, np.uint8)
    ell_in = ((cx, cy), (ax1 * p.shrink, ax2 * p.shrink), ang_e)
    cv2.ellipse(mask_in, ell_in, 255, -1)
    if not np.any(mask_in):
        res.msg = "empty mask"
        return res
    med = np.median(g[mask_in > 0])
    dark = ((g < p.dark_ratio * med) & (mask_in > 0)).astype(np.uint8) * 255
    ko = max(3, int(p.open_frac * D))
    dark_o = cv2.morphologyEx(dark, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ko, ko)))

    # 점 고르기: 크기 범위 + 꽉 찬 정도
    n, lab, stats, cents = cv2.connectedComponentsWithStats(dark_o)
    comps, best = [], None
    for j in range(1, n):
        area = stats[j, cv2.CC_STAT_AREA]
        pts = np.column_stack(np.where(lab == j))[:, ::-1].astype(np.float32)
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
        fill = area / max(rw * rh, 1)
        ar = area / (D * D)
        ok = p.area_min < ar < p.area_max and fill >= p.fill_min
        comps.append(dict(cent=cents[j], area=ar, fill=fill, ok=ok))
        if ok and (best is None or area > best[0]):
            best = (area, cents[j], fill)

    M = cv2.moments(poly_i)
    center = np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]]) + [x1, y1]
    res.center = center
    # 점을 찾는 영역 (줄인 타원, 원본 좌표) - 화면에 반지름 표시용
    ell_in_full = ((cx + x1, cy + y1), ell_in[1], ang_e)
    res.debug = dict(crop=crop, offset=(x1, y1), mask_in=mask_in, dark=dark,
                     dark_o=dark_o, comps=comps, D=D, med=med,
                     ell_in=ell_in_full, shrink=p.shrink)
    if best is None:
        res.msg = f"no dot ({len(comps)} blobs)"
        return res

    dot = best[1] + [x1, y1]
    res.dot = dot
    res.angle = float(np.degrees(np.arctan2(dot[1] - center[1], dot[0] - center[0])))
    res.ok = True
    res.msg = f"angle {res.angle:7.1f}  fill {best[2]:.2f}"
    return res


def get_angle(img, model, p=RotParams()):
    """프레임 한 장 → AngleResult"""
    det = detect(img, model, p)
    if det is None:
        return AngleResult(ok=False, msg="no detection")
    poly, box, conf = det
    return find_dot(img, poly, box, conf, p)


# ── 여러 프레임 → 회전 방향 ─────────────────────────────────
class RotTracker:
    """프레임마다 각도를 펴서(unwrap) 쌓고, 직선 피팅 변화량이 stop_deg를 넘으면 판정.

    status: SKIP(앞부분 버리는 중) / COLLECT / DONE / TIMEOUT
    result: "CW" / "CCW" / None
    """

    def __init__(self, skip_t=1.0, min_n=30, stop_deg=10.0, max_t=30.0,
                 max_jump=20.0, max_rejects=10):
        self.skip_t, self.min_n, self.stop_deg = skip_t, min_n, stop_deg
        self.max_t, self.max_jump, self.max_rejects = max_t, max_jump, max_rejects
        self.reset()

    def reset(self, t_start=None):
        """t_start: 기준 시각 (None이면 첫 add 때 그 시각으로)"""
        self.t_start = t_start
        self.ts, self.angs = [], []       # 시간(기준 시각부터 초), 펼친 각도
        self.rejects = 0
        self.slope = self.intercept = 0.0
        self.change = 0.0
        self.result = None
        self.status = "SKIP"

    @property
    def done(self):
        return self.status in ("DONE", "TIMEOUT")

    def elapsed(self, t):
        return 0.0 if self.t_start is None else t - self.t_start

    def add(self, t, angle):
        """t: 프레임 시각(초, time.time() 등), angle: deg 또는 None(못 찾음). 상태 문자열 반환"""
        if self.done:
            return self.status
        if self.t_start is None:
            self.t_start = t
        rel = t - self.t_start
        if rel > self.max_t:
            self.status = "TIMEOUT"
            return self.status
        if rel < self.skip_t:
            self.status = "SKIP"
            return self.status
        self.status = "COLLECT"
        if angle is None:
            return self.status

        a = float(angle)
        if self.angs:
            d = wrap180(a - self.angs[-1])
            if abs(d) > self.max_jump:            # 튄 값
                self.rejects += 1
                if self.rejects > self.max_rejects:   # 계속 튀면 기준점이 잘못된 것
                    self.ts, self.angs, self.rejects = [], [], 0
                return self.status
            a = self.angs[-1] + d
        self.rejects = 0
        self.ts.append(rel)
        self.angs.append(a)

        if len(self.angs) >= max(self.min_n, 2):
            self.slope, self.intercept = np.polyfit(self.ts, self.angs, 1)
            self.change = self.slope * (self.ts[-1] - self.ts[0])
            if abs(self.change) >= self.stop_deg:
                self.result = "CW" if self.slope > 0 else "CCW"
                self.status = "DONE"
        return self.status

    def summary(self):
        if self.status == "DONE":
            return (f"{self.result}  ({self.ts[-1]:.1f}s, n={len(self.angs)}, "
                    f"{self.slope:+.2f} deg/s)")
        return f"{self.status}  (n={len(self.angs)}, change {self.change:+.1f} deg)"


def judge_rotation(grab, model, p=RotParams(), tracker=None, on_frame=None):
    """grab() → (img, t) 를 반복 호출해서 판정이 날 때까지 돌림.
    on_frame(img, res, tracker): 프레임마다 부를 함수 (화면 표시 등, 선택)
    반환: tracker (tracker.result = "CW" / "CCW" / None)"""
    tr = tracker or RotTracker()
    tr.reset()
    while not tr.done:
        img, t = grab()
        if tr.t_start is not None and tr.elapsed(t) < tr.skip_t:
            tr.add(t, None)                   # 앞부분은 계산 안 함
            continue
        res = get_angle(img, model, p)
        tr.add(t, res.angle if res.ok else None)
        if on_frame is not None:
            on_frame(img, res, tr)
    return tr


# ── cv2 오버레이 ────────────────────────────────────────────
GREEN, RED, YELLOW, CYAN, GRAY = (0, 200, 0), (0, 0, 255), (0, 220, 255), (255, 200, 0), (160, 160, 160)


def put_lines(img, lines, org=(10, 30), scale=0.7, color=(255, 255, 255)):
    """여러 줄 글씨 (검은 테두리)"""
    x, y = org
    for s in lines:
        cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)
        y += int(32 * scale / 0.7)
    return img


def draw_frame_overlay(img, res):
    """원본 위: 폴리곤, 점 찾는 영역(줄인 타원 + 반지름), 중심, 점, 중심→점 선"""
    vis = img.copy()
    color = GREEN if res.ok else RED
    if res.poly is not None:
        cv2.polylines(vis, [res.poly.astype(np.int32)], True, color, 3)
    ell = res.debug.get("ell_in")
    if ell is not None:
        (ex, ey), (ea1, ea2), ang = ell
        cv2.ellipse(vis, ((float(ex), float(ey)), (float(ea1), float(ea2)), float(ang)),
                    CYAN, 2, cv2.LINE_AA)
        # 반지름 선 (타원 장축 방향) + 글씨: 비율 / 반지름 px
        r = max(ea1, ea2) / 2
        th = np.radians(ang + (0 if ea1 >= ea2 else 90))
        c0 = (int(ex), int(ey))
        c1 = (int(ex + r * np.cos(th)), int(ey + r * np.sin(th)))
        cv2.line(vis, c0, c1, CYAN, 2, cv2.LINE_AA)
        put_lines(vis, [f"r x{res.debug.get('shrink', 0):.2f} = {r:.0f}px"],
                  org=(int(ex - r), int(ey - min(ea1, ea2) / 2 - 12)), scale=0.8, color=CYAN)
    if res.center is not None:
        c = tuple(int(v) for v in res.center)
        cv2.drawMarker(vis, c, CYAN, cv2.MARKER_CROSS, 30, 3)
        if res.dot is not None:
            d = tuple(int(v) for v in res.dot)
            cv2.line(vis, c, d, YELLOW, 3, cv2.LINE_AA)
            cv2.circle(vis, d, 12, YELLOW, 3)
    return vis


def draw_debug(res, size=360):
    """크롭 위에 열림 결과(빨강) + 덩어리별 넓이/fill (통과=초록, 탈락=회색)"""
    d = res.debug
    if "crop" not in d:
        return np.zeros((size, size, 3), np.uint8)
    vis = d["crop"].copy()
    vis[d["mask_in"] == 0] = (vis[d["mask_in"] == 0] * 0.4).astype(np.uint8)
    vis[d["dark_o"] > 0] = (0, 0, 255)
    s = size / max(vis.shape[:2])
    vis = cv2.resize(vis, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    for c in d["comps"]:
        x, y = int(c["cent"][0] * s), int(c["cent"][1] * s)
        col = GREEN if c["ok"] else GRAY
        cv2.putText(vis, f"{c['area'] * 100:.2f}% f{c['fill']:.2f}", (x + 6, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, f"{c['area'] * 100:.2f}% f{c['fill']:.2f}", (x + 6, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    out = np.zeros((size, size, 3), np.uint8)
    out[:vis.shape[0], :vis.shape[1]] = vis
    return out


def draw_plot(tr, w=720, h=360):
    """펼친 각도 vs 시간 그래프 + 피팅 직선 + ±stop_deg 범위"""
    img = np.full((h, w, 3), 30, np.uint8)
    L, R, T, B = 60, 15, 15, 35
    cv2.rectangle(img, (L, T), (w - R, h - B), (90, 90, 90), 1)
    if len(tr.ts) < 2:
        put_lines(img, ["(collecting...)"], org=(L + 10, T + 30), scale=0.6, color=GRAY)
        return img
    ts, an = np.array(tr.ts), np.array(tr.angs)
    t_hi = max(ts[-1], tr.skip_t + 1.0)
    mid = an[0]
    span = max(tr.stop_deg * 1.5, np.abs(an - mid).max() * 1.1)
    lo, hi = mid - span, mid + span

    def px(t, a):
        x = L + (t / t_hi) * (w - L - R)
        y = (h - B) - (a - lo) / (hi - lo) * (h - B - T)
        return int(x), int(y)

    for k in (-1, 1):                         # 판정 기준선 (처음 각도 ± stop_deg)
        y = px(0, mid + k * tr.stop_deg)[1]
        cv2.line(img, (L, y), (w - R, y), (70, 70, 140), 1)
    for t, a in zip(ts, an):
        cv2.circle(img, px(t, a), 2, CYAN, -1)
    if len(ts) >= max(tr.min_n, 2):
        col = GREEN if tr.status == "DONE" else YELLOW
        cv2.line(img, px(ts[0], tr.slope * ts[0] + tr.intercept),
                 px(ts[-1], tr.slope * ts[-1] + tr.intercept), col, 2, cv2.LINE_AA)
    cv2.putText(img, f"{hi:.0f}", (5, T + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, GRAY, 1)
    cv2.putText(img, f"{lo:.0f}", (5, h - B), cv2.FONT_HERSHEY_SIMPLEX, 0.45, GRAY, 1)
    cv2.putText(img, f"{t_hi:.0f}s", (w - R - 35, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, GRAY, 1)
    return img
