"""회전 원판 판정 테스트: D435 실시간 / 사진 한 장 / 폴더

사용 예 (rot_lib.py와 같은 폴더에서, yolo_train venv):
    python rot_live.py --source cam
    python rot_live.py --source ~/datasets/.../tool_test/cap_xxx.jpg
    python rot_live.py --source ~/datasets/.../tool_test          # 폴더

키:
    q / ESC  종료
    r        (카메라) 판정 다시 시작
    space    (카메라) 일시정지 / 재개
    s        현재 프레임 + 결과 저장 (--save-dir)
    n / p    (사진 모드) 다음 / 이전

카메라 모드: 판정이 나면(DONE/TIMEOUT) 결과를 화면에 고정하고, 영상과 이번 프레임 각도는 계속 갱신.
폴더 모드: 파일 이름의 시각(cap_YYYYMMDD_HHMMSS_mmm)을 읽을 수 있으면, 순서대로 RotTracker에 넣은
          결과를 터미널에 출력 (rs_capture.py --interval 로 찍은 연속 사진 검증용).
"""
import argparse
import re
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from rot_lib import (
    RotParams, RotTracker, get_angle, draw_frame_overlay, draw_debug, draw_plot, put_lines,
    GREEN, RED, YELLOW,
)

DEFAULT_WEIGHTS = Path.home() / "datasets/rescue_hazmat/runs/victim_box_etc/ver_1s-2/weights/best.pt"
VIEW_H = 720
STATUS_COLOR = {"DONE": GREEN, "TIMEOUT": RED, "COLLECT": YELLOW, "SKIP": (200, 200, 200)}


# ── 카메라 ──────────────────────────────────────────────────
class RSCamera:
    def __init__(self, width=1920, height=1080, fps=30, warmup=30):
        import pyrealsense2 as rs
        self.pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        self.pipeline.start(cfg)
        for _ in range(warmup):                # 자동 노출 안정화
            self.pipeline.wait_for_frames()

    def grab(self):
        f = self.pipeline.wait_for_frames().get_color_frame()
        t = time.time()                        # 프레임 받은 직후 시각
        return np.asanyarray(f.get_data()).copy(), t

    def stop(self):
        self.pipeline.stop()


# ── 화면 구성 ───────────────────────────────────────────────
def compose(img, res, tr=None, fps=None, extra=""):
    """왼쪽: 원본 + 오버레이 / 오른쪽 위: 이진화 디버그, 오른쪽 아래: 각도 그래프"""
    left = draw_frame_overlay(img, res)
    s = VIEW_H / left.shape[0]
    left = cv2.resize(left, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)

    lines = [f"[this frame] conf={res.conf:.2f}", res.msg]
    put_lines(left, lines, org=(10, 30), scale=0.8, color=GREEN if res.ok else RED)
    if tr is not None:
        col = STATUS_COLOR.get(tr.status, (255, 255, 255))
        put_lines(left, [f"[track] {tr.summary()}"], org=(10, 100), scale=0.9, color=col)
        if tr.status == "DONE":
            put_lines(left, [tr.result], org=(10, 190), scale=3.0, color=GREEN)
    bottom = [f"{fps:.1f} fps" if fps else "", extra]
    put_lines(left, [b for b in bottom if b], org=(10, VIEW_H - 50), scale=0.7)

    if tr is None:                             # 트래커 없음: 디버그만 크게
        right = draw_debug(res, size=VIEW_H)
    else:                                      # 위: 디버그 (정사각형), 아래: 그래프
        half = VIEW_H // 2
        top = np.zeros((half, VIEW_H, 3), np.uint8)
        top[:, :half] = draw_debug(res, size=half)
        info = [f"status  {tr.status}", f"result  {tr.result or '-'}",
                f"samples {len(tr.angs)}", f"change  {tr.change:+.1f} deg",
                f"slope   {tr.slope:+.2f} deg/s", "",
                f"skip {tr.skip_t:g}s  min_n {tr.min_n}", f"stop {tr.stop_deg:g}deg  max_t {tr.max_t:g}s"]
        put_lines(top[:, half:], info, org=(10, 30), scale=0.6)
        right = np.vstack([top, draw_plot(tr, w=VIEW_H, h=VIEW_H - half)])
    return np.hstack([left, right])


def save(save_dir, img, res, tr, tag):
    save_dir.mkdir(parents=True, exist_ok=True)
    stem = time.strftime("%Y%m%d_%H%M%S") + f"_{tag}"
    cv2.imwrite(str(save_dir / f"{stem}.jpg"), img)
    with open(save_dir / f"{stem}.txt", "w") as f:
        f.write(f"ok={res.ok} conf={res.conf:.2f} {res.msg}\n")
        if tr is not None:
            f.write(tr.summary() + "\n")
            f.write("t,angle\n" + "".join(f"{t:.3f},{a:.2f}\n" for t, a in zip(tr.ts, tr.angs)))
    print("saved:", save_dir / stem)


# ── 실행 모드 ───────────────────────────────────────────────
def make_tracker(args):
    return RotTracker(skip_t=args.skip, min_n=args.min_n, stop_deg=args.stop_deg, max_t=args.max_t)


def run_camera(model, p, args):
    cam = RSCamera()
    tr = make_tracker(args)
    paused, img, res, fps = False, None, None, 0.0
    t_prev = time.time()
    try:
        while True:
            if not paused:
                img, t = cam.grab()
                res = get_angle(img, model, p)
                was_done = tr.done
                tr.add(t, res.angle if res.ok else None)
                if tr.done and not was_done:
                    print("판정:", tr.summary())
                fps, t_prev = 1.0 / max(t - t_prev, 1e-6), t
            view = compose(img, res, tr, fps=fps, extra="PAUSED" if paused else "")
            cv2.imshow("rot judge", view)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            elif k == ord(" "):
                paused = not paused
            elif k == ord("r"):
                tr.reset()
                print("판정 다시 시작")
            elif k == ord("s") and img is not None:
                save(args.save_dir, img, res, tr, "cam")
    finally:
        cam.stop()
        cv2.destroyAllWindows()


TIME_RE = re.compile(r"(\d{8})_(\d{6})_(\d{3})")


def file_time(p):
    """cap_20261127_011636_709.jpg → epoch 초. 못 읽으면 None"""
    m = TIME_RE.search(p.stem)
    if not m:
        return None
    dt = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
    return dt.timestamp() + int(m.group(3)) / 1000


def run_images(model, p, args, src):
    files = [src] if src.is_file() else sorted(
        q for q in src.rglob("*") if q.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not files:
        print("no images in", src)
        return

    cache = {}

    def load(q):
        if q not in cache:
            img = cv2.imread(str(q))
            cache[q] = (img, get_angle(img, model, p))
        return cache[q]

    # 연속 사진이면 순서대로 트래커에 넣어 보기
    tr = None
    times = [file_time(q) for q in files]
    if len(files) > 1 and all(t is not None for t in times):
        order = np.argsort(times)
        tr = make_tracker(args)
        tr.skip_t = 0.0                        # 사진은 이미 골라 찍은 것이라 버리지 않음
        tr.max_t = float("inf")
        for k in order:
            img, res = load(files[k])
            print(f"{files[k].name:40s} {res.msg}")
            tr.add(times[k], res.angle if res.ok else None)
            if tr.done:
                break
        print("연속 사진 판정:", tr.summary())

    i = 0
    while True:
        q = files[i]
        img, res = load(q)
        if tr is None:
            print(f"{q.name:40s} {res.msg}")
        view = compose(img, res, tr, extra=f"{i + 1}/{len(files)}  {q.name}")
        cv2.imshow("rot judge", view)
        k = cv2.waitKey(0) & 0xFF
        if k in (ord("q"), 27):
            break
        elif k in (ord("n"), ord(" "), 83):    # 83 = 오른쪽 화살표
            i = min(i + 1, len(files) - 1)
        elif k in (ord("p"), 81):              # 81 = 왼쪽 화살표
            i = max(i - 1, 0)
        elif k == ord("s"):
            save(args.save_dir, img, res, tr, q.stem)
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="cam", help="cam | 이미지 파일 | 폴더")
    ap.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    ap.add_argument("--conf", type=float, default=0.25, help="탐지 신뢰도 최소값")
    ap.add_argument("--skip", type=float, default=1.0, help="시작 후 버릴 시간(초)")
    ap.add_argument("--min-n", type=int, default=30, help="판정에 필요한 최소 샘플 수")
    ap.add_argument("--stop-deg", type=float, default=10.0, help="이만큼 돌면 판정")
    ap.add_argument("--max-t", type=float, default=30.0, help="이 시간 안에 못 정하면 TIMEOUT")
    ap.add_argument("--save-dir", type=Path, default=Path("rot_saves"))
    args = ap.parse_args()

    model = YOLO(args.weights)
    print("classes:", model.names)
    p = RotParams(conf_min=args.conf)
    if args.source == "cam":
        run_camera(model, p, args)
    else:
        run_images(model, p, args, Path(args.source).expanduser())


if __name__ == "__main__":
    main()
