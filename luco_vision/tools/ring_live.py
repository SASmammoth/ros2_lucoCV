"""원형 표적 판정 테스트: D435 실시간 / 사진 한 장 / 폴더

사용 예 (ring_lib.py와 같은 폴더에서, yolo_train venv):
    python ring_live.py --source cam
    python ring_live.py --source ~/datasets/.../tool_test/cap_xxx.jpg
    python ring_live.py --source ~/datasets/.../tool_test          # 폴더

키:
    q / ESC  종료
    space    (카메라) 일시정지 / 재개
    s        현재 프레임 + 결과 저장 (--save-dir)
    r        다수결 초기화
    m        이미지 기준 ↔ 탭 기준 표시 전환
    n / p    (사진 모드) 다음 / 이전
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from ring_lib import (
    judge_ring, draw_frame_overlay, draw_rect_overlay, level_lines, put_lines, LevelVoter,
)

DEFAULT_WEIGHTS = Path.home() / "datasets/rescue_hazmat/runs/victim_box_etc/ver_1s-2/weights/best.pt"
VIEW_H = 720            # 화면에 보일 높이 (px)


# ── 카메라 ──────────────────────────────────────────────────
class RSCamera:
    def __init__(self, width=1920, height=1080, fps=30, warmup=30):
        import pyrealsense2 as rs              # 카메라 모드에서만 필요
        self.rs = rs
        self.pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        profile = self.pipeline.start(cfg)
        profile.get_device().first_color_sensor().set_option(rs.option.enable_auto_exposure, 1)
        for _ in range(warmup):                # 자동 노출 안정화
            self.pipeline.wait_for_frames()

    def grab(self):
        f = self.pipeline.wait_for_frames().get_color_frame()
        return np.asanyarray(f.get_data()).copy()

    def stop(self):
        self.pipeline.stop()


# ── 화면 구성 ───────────────────────────────────────────────
def compose(img, res, voter, rel, fps=None, extra=""):
    """왼쪽: 원본 + 폴리곤 + 상태 / 오른쪽: 보정 이미지 + 링 + 레벨별 결과 + 다수결"""
    left = draw_frame_overlay(img, res)
    s = VIEW_H / left.shape[0]
    left = cv2.resize(left, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    if fps is not None or extra:
        put_lines(left, [f"{fps:.1f} fps" if fps else "", extra], org=(10, VIEW_H - 50), scale=0.7)

    right = draw_rect_overlay(res, size=VIEW_H)
    if right is None:
        right = np.zeros((VIEW_H, VIEW_H, 3), np.uint8)
    else:
        pad = np.zeros((VIEW_H, VIEW_H, 3), np.uint8)   # 정사각형 칸에 맞추기
        pad[:right.shape[0], :right.shape[1]] = right
        right = pad

    mode = "rel(tab)" if rel else "image"
    lines = [f"[this frame] ({mode})"] + level_lines(res, rel=rel)
    lines += ["", f"[vote {len(voter.hist)}f] ({mode})"] + voter.lines()
    put_lines(right, lines, org=(10, 25), scale=0.6)
    return np.hstack([left, right])


def save(save_dir, img, res, tag):
    save_dir.mkdir(parents=True, exist_ok=True)
    stem = time.strftime("%Y%m%d_%H%M%S") + f"_{tag}"
    cv2.imwrite(str(save_dir / f"{stem}.jpg"), img)
    with open(save_dir / f"{stem}.txt", "w") as f:
        f.write(f"{res.status.value} conf={res.conf:.2f} {res.message}\n")
        f.write("\n".join(level_lines(res)) + "\n")
        f.write("\n".join(level_lines(res, rel=True)) + "\n")
    print("saved:", save_dir / stem)


# ── 실행 모드 ───────────────────────────────────────────────
def run_camera(model, args):
    cam = RSCamera()
    voter = LevelVoter(n=args.vote, rel=args.rel)
    paused, img, res, judge_ms = False, None, None, 0.0
    t_prev = time.time()
    try:
        while True:
            if not paused:
                img = cam.grab()
                t0 = time.time()
                res = judge_ring(img, model, conf_min=args.conf, need_levels=args.levels)
                judge_ms = (time.time() - t0) * 1000
                voter.add(res)
                now = time.time()
                fps, t_prev = 1.0 / max(now - t_prev, 1e-6), now
            view = compose(img, res, voter, voter.rel, fps=fps,
                           extra=f"judge {judge_ms:.0f} ms" + ("  PAUSED" if paused else ""))
            cv2.imshow("ring judge", view)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            elif k == ord(" "):
                paused = not paused
            elif k == ord("r"):
                voter.reset()
            elif k == ord("m"):
                voter.rel = not voter.rel
                voter.reset()                  # 기준이 바뀌면 이전 표는 섞으면 안 됨
            elif k == ord("s") and img is not None:
                save(args.save_dir, img, res, "cam")
    finally:
        cam.stop()
        cv2.destroyAllWindows()


def run_images(model, args, src):
    files = [src] if src.is_file() else sorted(
        p for p in src.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not files:
        print("no images in", src)
        return
    rel, i, cache = args.rel, 0, {}
    while True:
        p = files[i]
        if p not in cache:
            img = cv2.imread(str(p))
            res = judge_ring(img, model, conf_min=args.conf, need_levels=args.levels)
            cache[p] = (img, res)
            print(f"{p.name:40s} [{res.status.value:12s}] " + " | ".join(level_lines(res, rel=rel)))
        img, res = cache[p]
        voter = LevelVoter(rel=rel)            # 사진 모드는 한 장씩이라 다수결 없음
        view = compose(img, res, voter, rel, extra=f"{i + 1}/{len(files)}  {p.name}")
        cv2.imshow("ring judge", view)
        k = cv2.waitKey(0) & 0xFF
        if k in (ord("q"), 27):
            break
        elif k in (ord("n"), ord(" "), 83):    # 83 = 오른쪽 화살표
            i = min(i + 1, len(files) - 1)
        elif k in (ord("p"), 81):              # 81 = 왼쪽 화살표
            i = max(i - 1, 0)
        elif k == ord("m"):
            rel = not rel
        elif k == ord("s"):
            save(args.save_dir, img, res, p.stem)
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="cam", help="cam | 이미지 파일 | 폴더")
    ap.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    ap.add_argument("--conf", type=float, default=0.5, help="탐지 신뢰도 최소값")
    ap.add_argument("--levels", type=int, default=3, help="판정에 필요한 level 수")
    ap.add_argument("--vote", type=int, default=15, help="다수결에 쓸 최근 프레임 수")
    ap.add_argument("--rel", action="store_true", help="탭 기준으로 시작")
    ap.add_argument("--save-dir", type=Path, default=Path("ring_saves"))
    args = ap.parse_args()

    model = YOLO(args.weights)
    print("classes:", model.names)
    if args.source == "cam":
        run_camera(model, args)
    else:
        run_images(model, args, Path(args.source).expanduser())


if __name__ == "__main__":
    main()
