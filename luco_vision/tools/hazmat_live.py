"""하즈맷 인식 테스트: D435 실시간 / 사진 한 장 / 폴더

사용 예 (hazmat_lib.py와 같은 폴더에서, yolo_train venv):
    python hazmat_live.py --source cam
    python hazmat_live.py --source ~/datasets/.../cap_xxx.jpg
    python hazmat_live.py --source ~/datasets/rescue_hazmat/real/val    # 폴더 (+ 라벨 있으면 채점)

키:
    q / ESC  종료
    space    (카메라) 일시정지 / 재개
    r        (카메라) 다수결 초기화
    + / -    conf 기준 0.05씩 조절
    s        현재 프레임 + 결과 저장 (--save-dir)
    n / p    (사진 모드) 다음 / 이전

폴더 모드: 사진마다 정답 라벨(같은 폴더의 같은 이름 .txt, 또는 images/ → labels/)이 있으면
          IoU 0.5로 짝지어 맞음/클래스 틀림/오검출/놓침을 세고, 자주 헷갈린 쌍을 출력.
"""
import argparse
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from hazmat_lib import (
    HazmatParams, HazmatVoter, detect_hazmat, draw_dets, crops_strip, put_lines,
    load_yolo_labels, match,
)

DEFAULT_WEIGHTS = Path.home() / "datasets/rescue_hazmat/runs/hazmat_/ver_1s/weights/best.pt"
VIEW_H = 720
STRIP_W = 180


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


def compose(img, res, p, voter=None, gts=None, names=None, fps=None, extra=""):
    """왼쪽: 원본 + 박스 / 가운데: 박스 크롭 / 오른쪽: 글자 정보"""
    left = draw_dets(img, res, gts, names)
    s = VIEW_H / left.shape[0]
    left = cv2.resize(left, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    bottom = [b for b in (f"{fps:.1f} fps" if fps else "", extra) if b]
    put_lines(left, bottom, org=(10, VIEW_H - 50), scale=0.7)

    strip = crops_strip(img, res, size=VIEW_H // 4, n=4)[:, :STRIP_W]
    strip = cv2.resize(strip, (STRIP_W, VIEW_H)) if strip.shape[0] != VIEW_H else strip

    info = np.zeros((VIEW_H, VIEW_H - STRIP_W, 3), np.uint8)
    lines = [f"conf>={p.conf_min:.2f}  imgsz {p.imgsz}  infer {res.infer_ms:.0f}ms",
             f"[this frame] {len(res.dets)} box", ]
    lines += [f"  {d.name}  {d.conf:.2f}" for d in res.dets[:6]]
    if voter is not None:
        lines += [""] + voter.lines()
        conf_ = voter.confirmed()
        lines += ["", "CONFIRMED: " + (", ".join(conf_) if conf_ else "-")]
    put_lines(info, lines, org=(10, 30), scale=0.6)
    return np.hstack([left, strip, info])


def save(save_dir, img, res, tag):
    save_dir.mkdir(parents=True, exist_ok=True)
    stem = time.strftime("%Y%m%d_%H%M%S") + f"_{tag}"
    cv2.imwrite(str(save_dir / f"{stem}.jpg"), img)
    with open(save_dir / f"{stem}.txt", "w") as f:
        for d in res.dets:
            f.write(f"{d.cls} {d.name} {d.conf:.3f} {' '.join(f'{v:.1f}' for v in d.box)}\n")
    print("saved:", save_dir / stem)


def run_camera(model, p, args):
    cam = RSCamera()
    voter = HazmatVoter(n=args.vote, need=args.need)
    paused, img, res, fps = False, None, None, 0.0
    t_prev = time.time()
    try:
        while True:
            if not paused:
                img = cam.grab()
                res = detect_hazmat(img, model, p)
                before = set(voter.confirmed())
                voter.add(res)
                new = [n for n in voter.confirmed() if n not in before]
                if new:
                    print("확정:", ", ".join(new))
                now = time.time()
                fps, t_prev = 1.0 / max(now - t_prev, 1e-6), now
            cv2.imshow("hazmat", compose(img, res, p, voter, fps=fps, extra="PAUSED" if paused else ""))
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            elif k == ord(" "):
                paused = not paused
            elif k == ord("r"):
                voter.reset()
                print("다수결 초기화")
            elif k in (ord("+"), ord("=")):
                p.conf_min = min(p.conf_min + 0.05, 0.95)
            elif k == ord("-"):
                p.conf_min = max(p.conf_min - 0.05, 0.05)
            elif k == ord("s") and img is not None:
                save(args.save_dir, img, res, "cam")
    finally:
        cam.stop()
        cv2.destroyAllWindows()


def find_label(img_path):
    cands = [img_path.with_suffix(".txt")]
    parts = list(img_path.parts)
    if "images" in parts:
        i = len(parts) - 1 - parts[::-1].index("images")
        cands.append(Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt"))
    return next((c for c in cands if c.exists()), None)


def run_images(model, p, args, src):
    files = [src] if src.is_file() else sorted(
        q for q in src.rglob("*") if q.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not files:
        print("no images in", src)
        return
    names = model.names

    def evaluate():
        cache, tot = {}, Counter()
        confused = Counter()
        for q in files:
            img = cv2.imread(str(q))
            res = detect_hazmat(img, model, p)
            lab = find_label(q)
            gts = load_yolo_labels(lab, img.shape[1], img.shape[0]) if lab else None
            line = f"{q.name:40s} {res.msg}"
            if gts is not None:
                tp, wrong, fp, fn = match(res.dets, gts)
                tot.update(tp=tp, wrong=len(wrong), fp=fp, fn=fn, gt=len(gts), labeled=1)
                confused.update((names[g], names[d]) for g, d in wrong)
                if wrong or fp or fn:
                    line += f"   <-- 틀림{len(wrong)} 오검출{fp} 놓침{fn}"
            cache[q] = (img, res, gts)
            print(line)
        print(f"\nconf>={p.conf_min:.2f}  전체 {len(files)}장, 박스 있는 사진 "
              f"{sum(1 for v in cache.values() if v[1].ok)}장")
        if tot["labeled"]:
            print(f"라벨 있는 사진 {tot['labeled']}장 / 정답 박스 {tot['gt']}개: "
                  f"맞음 {tot['tp']}, 클래스 틀림 {tot['wrong']}, 놓침 {tot['fn']}, 오검출 {tot['fp']}")
            for (g, d), k in confused.most_common(10):
                print(f"   {g}  →  {d}   {k}번")
        return cache

    cache = evaluate()
    i = 0
    while True:
        q = files[i]
        img, res, gts = cache[q]
        cv2.imshow("hazmat", compose(img, res, p, gts=gts, names=names,
                                     extra=f"{i + 1}/{len(files)}  {q.name}"))
        k = cv2.waitKey(0) & 0xFF
        if k in (ord("q"), 27):
            break
        elif k in (ord("n"), ord(" "), 83):
            i = min(i + 1, len(files) - 1)
        elif k in (ord("p"), 81):
            i = max(i - 1, 0)
        elif k in (ord("+"), ord("="), ord("-")):     # conf 바꾸면 전체 다시 채점
            p.conf_min = min(p.conf_min + 0.05, 0.95) if k != ord("-") else max(p.conf_min - 0.05, 0.05)
            cache = evaluate()
        elif k == ord("s"):
            save(args.save_dir, img, res, q.stem)
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="cam", help="cam | 이미지 파일 | 폴더")
    ap.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=640, help="학습 때 imgsz와 맞추기")
    ap.add_argument("--vote", type=int, default=15, help="(카메라) 다수결 프레임 수")
    ap.add_argument("--need", type=int, default=10, help="(카메라) 이만큼 보이면 확정")
    ap.add_argument("--save-dir", type=Path, default=Path("hazmat_saves"))
    args = ap.parse_args()

    model = YOLO(args.weights)
    print("classes:", model.names)
    p = HazmatParams(imgsz=args.imgsz, conf_min=args.conf)
    if args.source == "cam":
        run_camera(model, p, args)
    else:
        run_images(model, p, args, Path(args.source).expanduser())


if __name__ == "__main__":
    main()
