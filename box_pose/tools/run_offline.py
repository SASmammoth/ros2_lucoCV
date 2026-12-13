#!/usr/bin/env python3
"""
사진 + 깊이 PNG 로 ROS 없이 상자 자세 추정 (명세 11.3).

rs_capture.py --depth 로 찍은 <이름>.jpg, <이름>_depth.png, intrinsics_WxH.txt 를 사용.
카메라 → base 4×4 는 --tf 파일(공백 구분 4줄) 또는 --pan (luco 헤드 카메라 URDF 값).

    python3 run_offline.py <사진 또는 폴더> --size0 L W H --pan 0
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from box_pose.box_fit import BoxSpec, corners, FitParams  # noqa: E402
from box_pose.cloud import draw_wireframe  # noqa: E402
from box_pose.detector import Detector  # noqa: E402
from box_pose.estimator import CloudParams, estimate_frame  # noqa: E402


def head_camera(pan_deg):
    """luco URDF 의 base_link ← head_camera_optical_frame."""
    a = -np.deg2rad(pan_deg)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    s = np.sqrt(0.5)
    R = np.array([[0, s, -s], [1, 0, 0], [0, -s, -s]])     # 팬 0: 뒤(−x)를 45° 아래로
    T = np.eye(4)
    T[:3, :3] = Rz @ R
    T[:3, 3] = [-0.2679, -0.0081, 0.1864] + Rz @ np.array([-0.036779, 0, 0.032657])
    T[:3, 3] += T[:3, :3] @ [-0.0325, 0.0, -0.0023]       # D435 컬러 렌즈 위치
    return T


def read_intrinsics(path):
    d = dict(line.split(' ', 1) for line in path.read_text().splitlines() if ' ' in line)
    k = tuple(float(d[n]) for n in ('fx', 'fy', 'cx', 'cy'))
    return k, float(d.get('depth_scale', 0.001))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('input', type=Path, help='jpg 또는 폴더')
    ap.add_argument('--model', default='~/luco_ws/model/box_openvino_model')
    ap.add_argument('--intrinsics', type=Path, help='생략하면 사진 폴더의 intrinsics_*.txt')
    ap.add_argument('--tf', type=Path, help='base ← camera optical 4×4')
    ap.add_argument('--pan', type=float, default=0.0, help='--tf 가 없을 때 헤드 팬 각도 (deg)')
    ap.add_argument('--floor-z', type=float, default=-0.0613)
    ap.add_argument('--size0', type=float, nargs=3, metavar=('L', 'W', 'H'), help='supply box')
    ap.add_argument('--size1', type=float, nargs=3, metavar=('L', 'W', 'H'), help='victim box')
    ap.add_argument('--out', type=Path, default=Path('offline_out'))
    ap.add_argument('--conf', type=float, default=0.5)
    a = ap.parse_args()

    specs = {}
    if a.size0:
        specs[0] = BoxSpec('00_supply_box', *a.size0)
    if a.size1:
        specs[1] = BoxSpec('01_victim_box', *a.size1, open=True)
    if not specs:
        ap.error('--size0 또는 --size1 이 필요함 (m)')

    images = sorted(a.input.glob('*.jpg')) if a.input.is_dir() else [a.input]
    T = np.loadtxt(a.tf) if a.tf else head_camera(a.pan)
    fit_params = FitParams(floor_z=a.floor_z)
    detector = Detector(a.model)
    a.out.mkdir(parents=True, exist_ok=True)

    for path in images:
        depth = cv2.imread(str(path.with_name(path.stem + '_depth.png')), cv2.IMREAD_UNCHANGED)
        img = cv2.imread(str(path))
        if img is None or depth is None:
            print(f'{path.name}: 영상 또는 _depth.png 없음')
            continue
        intr = a.intrinsics or path.parent / f'intrinsics_{img.shape[1]}x{img.shape[0]}.txt'
        k, scale = read_intrinsics(intr)
        boxes = estimate_frame(detector(img, a.conf), depth, k, T, specs,
                               CloudParams(depth_scale=scale), fit_params, print)
        for box in boxes:
            d = box.to_dict(a.floor_z, fit_params.sym90_tol)
            del d['corners']
            print(path.name, json.dumps(d, ensure_ascii=False))
            draw_wireframe(img, corners(box.beta, box.spec, a.floor_z), T, k,
                           (0, 255, 0) if box.ok else (0, 0, 255))
        if not boxes:
            print(path.name, '상자 없음')
        cv2.imwrite(str(a.out / path.name), img)


if __name__ == '__main__':
    main()
