"""탐지 미션 4개 통합 테스트: 원형 표적 · 회전 원판 · QR · 하즈맷

세그 모델(Concentric_Cs / rot_motion / qr)은 프레임마다 한 번만 추론하고, 클래스별로 가장 신뢰도 높은
것을 각 판정 함수에 넘긴다. 하즈맷은 별도 detect 모델로 한 번 더 추론.

필요한 파일 (같은 폴더): ring_lib.py, rot_lib.py, qr_lib.py, hazmat_lib.py

사용 예 (yolo_train venv):
    python all_live.py --source cam
    python all_live.py --source cam --only ring,qr            # 일부만
    python all_live.py --source ~/datasets/.../tool_test        # 폴더 (n/p로 넘기기)

키:
    q / ESC   종료
    space     (카메라) 일시정지 / 재개
    r         다수결·트래커 전부 초기화
    1 2 3 4   원형 표적 / 회전 원판 / QR / 하즈맷 켜기·끄기
    m         원형 표적: 이미지 기준 ↔ 탭 기준 전환
    s         현재 프레임 + 결과 저장
    n / p     (사진 모드) 다음 / 이전
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

import ring_lib
import rot_lib
import qr_lib
import hazmat_lib
from rot_lib import put_lines
from paths import SEG_WEIGHTS, HAZMAT_WEIGHTS, WECHAT_DIR, check_model


VIEW_H = 720
TILE = VIEW_H // 2
TASKS = ["ring", "rot", "qr", "hazmat"]
CLS = {"ring": 0, "rot": 1, "qr": 2}            # 세그 모델 클래스 번호

GREEN, RED, YELLOW, WHITE, GRAY = (0, 200, 0), (0, 0, 255), (0, 220, 255), (255, 255, 255), (160, 160, 160)
RING_COLOR = {"OK": GREEN, "AMBIGUOUS": YELLOW, "LOW_RES": (0, 140, 255)}


# ── 카메라 ──────────────────────────────────────────────────
class RSCamera:
    def __init__(self, width=1920, height=1080, fps=30, warmup=30):
        import pyrealsense2 as rs
        self.pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        self.pipeline.start(cfg)
        for _ in range(warmup):
            self.pipeline.wait_for_frames()

    def grab(self):
        f = self.pipeline.wait_for_frames().get_color_frame()
        t = time.time()
        return np.asanyarray(f.get_data()).copy(), t

    def stop(self):
        self.pipeline.stop()


# ── 판정기 묶음 ─────────────────────────────────────────────
class AllJudge:
    def __init__(self, args):
        self.args = args
        self.seg = YOLO(check_model(args.weights))
        print("seg classes:", self.seg.names)
        self.haz = YOLO(check_model(args.hazmat_weights)) if "hazmat" in args.only else None
        if self.haz is not None:
            print("hazmat classes:", self.haz.names)
        self.reader, self.qr_mode = qr_lib.make_reader(args.wechat or None)
        print(f"OpenCV {cv2.__version__}, WeChat reader = {self.qr_mode}")

        self.rot_p = rot_lib.RotParams()
        self.qr_p = qr_lib.QRParams()
        self.haz_p = hazmat_lib.HazmatParams(imgsz=args.hazmat_imgsz, conf_min=args.hazmat_conf)
        self.on = {k: (k in args.only) for k in TASKS}
        self.rel = args.rel
        self.reset()

    def reset(self):
        a = self.args
        self.ring_v = ring_lib.LevelVoter(n=a.vote, rel=self.rel)
        self.rot_t = rot_lib.RotTracker(skip_t=a.skip, stop_deg=a.stop_deg, max_t=a.max_t)
        self.qr_v = qr_lib.QRVoter(n=30, need=3)
        self.haz_v = hazmat_lib.HazmatVoter(n=a.vote, need=max(1, int(a.vote * 2 / 3)))

    def seg_detect(self, img):
        """세그 한 번 → {task: (폴리곤, 박스, conf)} (클래스마다 신뢰도 1등)"""
        out = {}
        if not any(self.on[k] for k in CLS):
            return out
        r = self.seg.predict(img, imgsz=640, conf=self.args.conf, retina_masks=True, verbose=False)[0]
        if r.masks is None or len(r.boxes) == 0:
            return out
        cls = r.boxes.cls.cpu().numpy().astype(int)
        conf = r.boxes.conf.cpu().numpy()
        xyxy = r.boxes.xyxy.cpu().numpy()
        for task, c in CLS.items():
            idx = np.where(cls == c)[0]
            if len(idx):
                i = idx[conf[idx].argmax()]
                out[task] = (r.masks.xy[i], xyxy[i], float(conf[i]))
        return out

    def __call__(self, img, t=None):
        """프레임 한 장 → {task: 결과}. t가 있으면(카메라) 다수결·트래커에도 넣음"""
        res, tm = {}, {}
        t0 = time.time()
        dets = self.seg_detect(img)
        tm["seg"] = (time.time() - t0) * 1000

        if self.on["ring"]:
            t1 = time.time()
            if "ring" not in dets:
                rr = ring_lib.RingResult(ring_lib.Status.NO_DETECTION, "no detection")
            elif dets["ring"][2] < self.args.ring_conf:
                rr = ring_lib.RingResult(ring_lib.Status.LOW_CONF,
                                         f"conf {dets['ring'][2]:.2f} < {self.args.ring_conf}", dets["ring"][2])
            else:
                poly, _, c = dets["ring"]
                # 프레임 판정은 min_levels 만 있으면 통과 (그 안쪽 level 은 보이면 같이 투표)
                need = getattr(self.args, "min_levels", None) or self.args.levels
                rr = ring_lib.judge_ring_from_poly(img, poly, conf=c, need_levels=need)
            res["ring"] = rr
            if t is not None:
                self.ring_v.add(rr)
            tm["ring"] = (time.time() - t1) * 1000

        if self.on["rot"]:
            t1 = time.time()
            if "rot" in dets:
                poly, box, c = dets["rot"]
                ra = rot_lib.find_dot(img, poly, box, c, self.rot_p)
                if t is not None:                     # 원판이 보일 때만 트래커 진행 (첫 탐지가 시작 시각)
                    self.rot_t.add(t, ra.angle if ra.ok else None)
            else:
                ra = rot_lib.AngleResult(ok=False, msg="no detection")
            res["rot"] = ra
            tm["rot"] = (time.time() - t1) * 1000

        if self.on["qr"]:
            t1 = time.time()
            if "qr" in dets:
                poly, box, c = dets["qr"]
                rq = qr_lib.read_qr_from_poly(img, poly, self.reader, box, c, self.qr_p)
            else:
                rq = qr_lib.QRResult(ok=False, msg="no detection")
            res["qr"] = rq
            if t is not None:
                self.qr_v.add(rq)
            tm["qr"] = (time.time() - t1) * 1000

        if self.on["hazmat"] and self.haz is not None:
            t1 = time.time()
            rh = hazmat_lib.detect_hazmat(img, self.haz, self.haz_p)
            res["hazmat"] = rh
            if t is not None:
                self.haz_v.add(rh)
            tm["hazmat"] = (time.time() - t1) * 1000
        res["_ms"] = tm
        return res

    # 한 줄 요약 (터미널 / 화면 공용)
    def summary(self, res, live):
        out = []
        if "ring" in res:
            r = res["ring"]
            dirs = " ".join(
                f"L{L.level}:{(L.rel_dir8 if self.rel else ring_lib.DIR_NAME[L.dir8])}"
                for L in r.levels[:self.args.levels]) if r.levels else ""
            line = f"RING  [{r.status.value}] {dirs}"
            if live and self.ring_v.hist:
                line += "  | vote " + " ".join(s.split("  ")[0] for s in self.ring_v.lines())
            out.append(("ring", line, RING_COLOR.get(r.status.value, RED)))
        if "rot" in res:
            r = res["rot"]
            line = f"ROT   {r.msg}"
            col = GREEN if r.ok else RED
            if live and self.rot_t.t_start is not None:
                line += f"  | {self.rot_t.summary()}"
                col = GREEN if self.rot_t.status == "DONE" else (RED if self.rot_t.status == "TIMEOUT" else YELLOW)
            out.append(("rot", line, col))
        if "qr" in res:
            r = res["qr"]
            line = f"QR    {r.msg}"
            if live and self.qr_v.result:
                line += f"  | CONFIRMED '{self.qr_v.result}'"
            out.append(("qr", line, GREEN if r.ok else (YELLOW if r.poly is not None else RED)))
        if "hazmat" in res:
            r = res["hazmat"]
            line = f"HAZ   {r.msg}"
            if live:
                c = self.haz_v.confirmed()
                line += "  | CONFIRMED " + (", ".join(c) if c else "-")
            out.append(("hazmat", line, GREEN if r.ok else GRAY))
        return out


# ── 화면 ────────────────────────────────────────────────────
def draw_all(img, res):
    """원본 한 장에 네 결과를 겹쳐 그림"""
    vis = img.copy()
    if "hazmat" in res:
        vis = hazmat_lib.draw_dets(vis, res["hazmat"])
    if "rot" in res and res["rot"].poly is not None:
        vis = rot_lib.draw_frame_overlay(vis, res["rot"])
    if "qr" in res and res["qr"].poly is not None:
        vis = qr_lib.draw_frame_overlay(vis, res["qr"])
    if "ring" in res:
        r = res["ring"]
        poly = r.debug.get("poly") if r.debug else None
        if poly is not None:
            col = RING_COLOR.get(r.status.value, RED)
            cv2.polylines(vis, [np.asarray(poly).astype(np.int32)], True, col, 3)
    return vis


def tile(img, title, lines=(), ts=1.0):
    """정사각형 칸 + 제목 + 글씨 (ts: 글자 크기 배율)"""
    t = np.zeros((TILE, TILE, 3), np.uint8)
    if img is not None:
        s = TILE / max(img.shape[:2])
        v = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        t[:v.shape[0], :v.shape[1]] = v[:TILE, :TILE]
    cv2.rectangle(t, (0, 0), (TILE - 1, TILE - 1), (80, 80, 80), 1)
    put_lines(t, [title], org=(6, int(20 * ts)), scale=0.55 * ts, color=YELLOW)
    if lines:
        dy = int(32 * 0.45 * ts / 0.7)                          # put_lines 줄 간격
        y0 = TILE - 12 - dy * (len(lines) - 1)
        t[y0 - int(20 * ts):] = (t[y0 - int(20 * ts):] * 0.3).astype(np.uint8)   # 글씨 뒤 어둡게
        put_lines(t, list(lines), org=(6, y0), scale=0.45 * ts)
    return t


def compose_text(left, res, J, live, fps=None, extra="", k=1.0):
    """왼쪽 화면 위: 미션별 요약, 아래: 켜짐 / 시간(ms) / fps / extra (k: 글자 크기 배율)"""
    y = int(30 * k)
    for _, line, col in J.summary(res, live):
        put_lines(left, [line], org=(10, y), scale=0.6 * k, color=col)
        y += int(28 * k)
    ms = res.get("_ms", {})
    timing = "  ".join(f"{n} {v:.0f}" for n, v in ms.items())
    onoff = " ".join(f"{i + 1}:{n}{'' if J.on[n] else '(off)'}" for i, n in enumerate(TASKS))
    bottom = [onoff, f"ms  {timing}"] + [b for b in (f"{fps:.1f} fps" if fps else "", extra) if b]
    dy = int(32 * 0.55 * k / 0.7)
    put_lines(left, bottom, org=(10, VIEW_H - 20 - dy * (len(bottom) - 1)), scale=0.55 * k)


def compose(img, res, J, live, fps=None, extra="", text_scale=1.0, text=True):
    """text_scale: 글자 크기 배율. text=False: 왼쪽 화면 위 / 아래 글씨를 안 씀
    (victim_box_node 의 monitor 화면은 결과 글을 위아래 띠에 따로 씀)"""
    k = text_scale
    left = draw_all(img, res)
    s = VIEW_H / left.shape[0]
    left = cv2.resize(left, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    if text:
        compose_text(left, res, J, live, fps, extra, k)

    # 오른쪽 2×2: 원형 표적 보정 / 회전 그래프 / QR 입력 / 하즈맷 크롭
    if "ring" in res:
        r = res["ring"]
        lines = ring_lib.level_lines(r, rel=J.rel)[:4]
        if live and J.ring_v.hist:
            lines = J.ring_v.lines()[:4]
        t1 = tile(ring_lib.draw_rect_overlay(r, size=TILE), f"RING {r.status.value}", lines, k)
    else:
        t1 = tile(None, "RING (off)", ts=k)
    if "rot" in res:
        if live and J.rot_t.t_start is not None:
            t2 = tile(rot_lib.draw_plot(J.rot_t, w=TILE, h=TILE), f"ROT {J.rot_t.status} {J.rot_t.result or ''}",
                      ts=k)
        else:
            t2 = tile(rot_lib.draw_debug(res["rot"], size=TILE), "ROT (single frame)", ts=k)
    else:
        t2 = tile(None, "ROT (off)", ts=k)
    if "qr" in res:
        q = res["qr"]
        lines = J.qr_v.lines()[:3] if live else []
        t3 = tile(q.debug.get("clean"), f"QR [{J.qr_mode}] {q.text or ''}", lines, k)
    else:
        t3 = tile(None, "QR (off)", ts=k)
    if "hazmat" in res:
        h = res["hazmat"]
        strip = hazmat_lib.crops_strip(img, h, size=TILE // 2, n=2) if h.dets else None
        lines = J.haz_v.lines(top=3)[1:] if live else []
        t4 = tile(strip, f"HAZMAT {len(h.dets)} box", lines, k)
    else:
        t4 = tile(None, "HAZMAT (off)", ts=k)
    right = np.vstack([np.hstack([t1, t2]), np.hstack([t3, t4])])
    return np.hstack([left, right])


def save(save_dir, img, res, J, tag):
    save_dir.mkdir(parents=True, exist_ok=True)
    stem = time.strftime("%Y%m%d_%H%M%S") + f"_{tag}"
    cv2.imwrite(str(save_dir / f"{stem}.jpg"), img)
    with open(save_dir / f"{stem}.txt", "w") as f:
        for _, line, _ in J.summary(res, live=True):
            f.write(line + "\n")
    print("saved:", save_dir / stem)


def handle_common_key(k, J):
    """공통 키. 처리했으면 True"""
    if k == ord("r"):
        J.reset()
        print("다수결·트래커 초기화")
    elif k in (ord("1"), ord("2"), ord("3"), ord("4")):
        task = TASKS[k - ord("1")]
        if task == "hazmat" and J.haz is None:
            print("하즈맷 모델이 안 불러와져 있음 (--only에 hazmat 포함해서 실행)")
        else:
            J.on[task] = not J.on[task]
            print(task, "on" if J.on[task] else "off")
    elif k == ord("m"):
        J.rel = not J.rel
        J.ring_v = ring_lib.LevelVoter(n=J.args.vote, rel=J.rel)
    else:
        return False
    return True


# ── 실행 모드 ───────────────────────────────────────────────
def run_camera(J, args):
    cam = RSCamera()
    paused, img, res, fps = False, None, {}, 0.0
    t_prev = time.time()
    done_rot, done_qr, done_haz = False, None, set()
    try:
        while True:
            if not paused:
                img, t = cam.grab()
                res = J(img, t)
                fps, t_prev = 1.0 / max(t - t_prev, 1e-6), t
                # 새로 확정된 것만 터미널에 한 번씩
                if J.rot_t.status == "DONE" and not done_rot:
                    print("ROT 판정:", J.rot_t.summary())
                done_rot = J.rot_t.status == "DONE"
                if J.qr_v.result and J.qr_v.result != done_qr:
                    print("QR 확정:", J.qr_v.result)
                done_qr = J.qr_v.result
                new = set(J.haz_v.confirmed()) - done_haz
                if new:
                    print("HAZMAT 확정:", ", ".join(sorted(new)))
                done_haz = set(J.haz_v.confirmed())
            cv2.imshow("all", compose(img, res, J, live=True, fps=fps, extra="PAUSED" if paused else ""))
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            elif k == ord(" "):
                paused = not paused
            elif k == ord("s") and img is not None:
                save(args.save_dir, img, res, J, "cam")
            elif handle_common_key(k, J):
                if k == ord("r"):
                    done_rot, done_qr, done_haz = False, None, set()
    finally:
        cam.stop()
        cv2.destroyAllWindows()


def run_images(J, args, src):
    files = [src] if src.is_file() else sorted(
        q for q in src.rglob("*") if q.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not files:
        print("no images in", src)
        return
    cache = {}

    def load(q):
        key = (q, tuple(J.on.values()), J.rel)
        if key not in cache:
            img = cv2.imread(str(q))
            res = J(img)
            cache[key] = (img, res)
            print(f"\n{q.name}")
            for _, line, _ in J.summary(res, live=False):
                print("  " + line)
        return cache[key]

    i = 0
    while True:
        q = files[i]
        img, res = load(q)
        cv2.imshow("all", compose(img, res, J, live=False, extra=f"{i + 1}/{len(files)}  {q.name}"))
        k = cv2.waitKey(0) & 0xFF
        if k in (ord("q"), 27):
            break
        elif k in (ord("n"), ord(" "), 83):
            i = min(i + 1, len(files) - 1)
        elif k in (ord("p"), 81):
            i = max(i - 1, 0)
        elif k == ord("s"):
            save(args.save_dir, img, res, J, q.stem)
        else:
            handle_common_key(k, J)
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="cam", help="cam | 이미지 파일 | 폴더")
    ap.add_argument("--only", default="ring,rot,qr,hazmat", help="켤 미션 (쉼표로)")
    ap.add_argument("--weights", default=str(SEG_WEIGHTS), help="세그 모델 (원형 표적/원판/QR)")
    ap.add_argument("--hazmat-weights", default=str(HAZMAT_WEIGHTS))
    ap.add_argument("--wechat", default=str(WECHAT_DIR), help="WeChat 모델 폴더 ('' = 모델 없이)")
    ap.add_argument("--conf", type=float, default=0.25, help="세그 탐지 최소 신뢰도")
    ap.add_argument("--ring-conf", type=float, default=0.5, help="원형 표적 판정에 쓸 최소 신뢰도")
    ap.add_argument("--levels", type=int, default=3, help="원형 표적: 필요한 level 수")
    ap.add_argument("--min-levels", type=int, default=None,
                    help="원형 표적: 프레임 판정에 필요한 최소 level 수 (기본 = --levels)")
    ap.add_argument("--rel", action="store_true", help="원형 표적: 탭 기준으로 시작")
    ap.add_argument("--hazmat-conf", type=float, default=0.5)
    ap.add_argument("--hazmat-imgsz", type=int, default=640)
    ap.add_argument("--vote", type=int, default=15, help="원형 표적/하즈맷 다수결 프레임 수")
    ap.add_argument("--skip", type=float, default=1.0, help="회전: 첫 탐지 후 버릴 시간(초)")
    ap.add_argument("--stop-deg", type=float, default=10.0, help="회전: 이만큼 돌면 판정")
    ap.add_argument("--max-t", type=float, default=30.0, help="회전: 시간 제한(초)")
    ap.add_argument("--save-dir", type=Path, default=Path("all_saves"))
    args = ap.parse_args()
    args.only = [s.strip() for s in args.only.split(",") if s.strip()]

    J = AllJudge(args)
    if args.source == "cam":
        run_camera(J, args)
    else:
        run_images(J, args, Path(args.source).expanduser())


if __name__ == "__main__":
    main()
