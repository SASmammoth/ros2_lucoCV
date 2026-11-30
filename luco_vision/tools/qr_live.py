"""QR 판독 테스트: D435 실시간 / 사진 한 장 / 폴더

사용 예 (qr_lib.py와 같은 폴더에서, yolo_train venv):
    python qr_live.py --source cam
    python qr_live.py --source ~/datasets/.../tool_test/cap_xxx.jpg
    python qr_live.py --source ~/datasets/.../tool_test          # 폴더 → 몇 장 읽혔는지 집계

키:
    q / ESC  종료
    r        (카메라) 다수결 초기화
    space    (카메라) 일시정지 / 재개
    s        현재 프레임 + 결과 저장 (--save-dir)
    n / p    (사진 모드) 다음 / 이전
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from qr_lib import (
    QRParams, QRVoter, make_reader, read_qr, draw_frame_overlay, draw_clean, put_lines,
    GREEN, RED, YELLOW,
)

DEFAULT_WEIGHTS = Path.home() / "datasets/rescue_hazmat/runs/victim_box_etc/ver_1s-2/weights/best.pt"
DEFAULT_WECHAT = Path.home() / "yolo/wechat"
VIEW_H = 720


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
        return np.asanyarray(f.get_data()).copy()

    def stop(self):
        self.pipeline.stop()


def compose(img, res, mode, voter=None, fps=None, extra=""):
    """왼쪽: 원본 + 오버레이 / 오른쪽: 판독기에 들어간 이미지"""
    left = draw_frame_overlay(img, res)
    s = VIEW_H / left.shape[0]
    left = cv2.resize(left, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    color = GREEN if res.ok else (YELLOW if res.poly is not None else RED)
    put_lines(left, [f"[this frame] conf={res.conf:.2f}  reader={mode}", res.msg],
              org=(10, 30), scale=0.8, color=color)
    if voter is not None:
        put_lines(left, voter.lines(), org=(10, 110), scale=0.7)
        if voter.result:
            put_lines(left, [voter.result], org=(10, 260), scale=1.6, color=GREEN)
    bottom = [b for b in (f"{fps:.1f} fps" if fps else "", extra) if b]
    put_lines(left, bottom, org=(10, VIEW_H - 50), scale=0.7)
    return np.hstack([left, draw_clean(res, size=VIEW_H)])


def save(save_dir, img, res, tag):
    save_dir.mkdir(parents=True, exist_ok=True)
    stem = time.strftime("%Y%m%d_%H%M%S") + f"_{tag}"
    cv2.imwrite(str(save_dir / f"{stem}.jpg"), img)
    if "clean" in res.debug:
        cv2.imwrite(str(save_dir / f"{stem}_clean.png"), res.debug["clean"])
    with open(save_dir / f"{stem}.txt", "w") as f:
        f.write(f"ok={res.ok} conf={res.conf:.2f} {res.msg}\n")
    print("saved:", save_dir / stem)


def run_camera(model, reader, mode, p, args):
    cam = RSCamera()
    voter = QRVoter(n=args.vote, need=args.need)
    paused, img, res, fps = False, None, None, 0.0
    t_prev = time.time()
    try:
        while True:
            if not paused:
                img = cam.grab()
                res = read_qr(img, model, reader, p)
                was = voter.result
                voter.add(res)
                if voter.result and not was:
                    print("확정:", voter.result)
                now = time.time()
                fps, t_prev = 1.0 / max(now - t_prev, 1e-6), now
            cv2.imshow("qr", compose(img, res, mode, voter, fps, "PAUSED" if paused else ""))
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            elif k == ord(" "):
                paused = not paused
            elif k == ord("r"):
                voter.reset()
                print("다수결 초기화")
            elif k == ord("s") and img is not None:
                save(args.save_dir, img, res, "cam")
    finally:
        cam.stop()
        cv2.destroyAllWindows()


def run_images(model, reader, mode, p, args, src):
    files = [src] if src.is_file() else sorted(
        q for q in src.rglob("*") if q.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not files:
        print("no images in", src)
        return

    # 먼저 전부 돌려서 집계
    cache, n_det, n_ok = {}, 0, 0
    for q in files:
        img = cv2.imread(str(q))
        res = read_qr(img, model, reader, p)
        cache[q] = (img, res)
        n_det += res.poly is not None
        n_ok += res.ok
        print(f"{q.name:40s} {res.msg}")
    print(f"\n[{mode}] 전체 {len(files)}장 / 스티커 탐지 {n_det} / 판독 성공 {n_ok}"
          f"  ({n_ok / max(n_det, 1) * 100:.0f}% of detected)")

    i = 0
    while True:
        q = files[i]
        img, res = cache[q]
        cv2.imshow("qr", compose(img, res, mode, extra=f"{i + 1}/{len(files)}  {q.name}"))
        k = cv2.waitKey(0) & 0xFF
        if k in (ord("q"), 27):
            break
        elif k in (ord("n"), ord(" "), 83):
            i = min(i + 1, len(files) - 1)
        elif k in (ord("p"), 81):
            i = max(i - 1, 0)
        elif k == ord("s"):
            save(args.save_dir, img, res, q.stem)
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="cam", help="cam | 이미지 파일 | 폴더")
    ap.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    ap.add_argument("--wechat", default=str(DEFAULT_WECHAT), help="WeChat 모델 폴더 ('' = 모델 없이)")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--scale", type=float, default=0.94, help="마스크 타원 반지름 비율")
    ap.add_argument("--retry", type=float, nargs="*", default=[2.0], help="실패 시 확대 배율들")
    ap.add_argument("--vote", type=int, default=30, help="(카메라) 다수결 프레임 수")
    ap.add_argument("--need", type=int, default=3, help="(카메라) 같은 글자가 몇 번 나오면 확정")
    ap.add_argument("--save-dir", type=Path, default=Path("qr_saves"))
    args = ap.parse_args()

    reader, mode = make_reader(args.wechat or None)
    print(f"OpenCV {cv2.__version__}, WeChat reader = {mode}")
    model = YOLO(args.weights)
    print("classes:", model.names)
    p = QRParams(conf_min=args.conf, scale=args.scale, retry_scales=tuple(args.retry))
    if args.source == "cam":
        run_camera(model, reader, mode, p, args)
    else:
        run_images(model, reader, mode, p, args, Path(args.source).expanduser())


if __name__ == "__main__":
    main()
