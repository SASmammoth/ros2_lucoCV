#!/usr/bin/env python3
"""직접 구현한 LM 과 scipy.optimize.least_squares 비교 (명세 8장). scipy 필요."""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

root = Path(__file__).resolve().parents[3] / 'box_pose'  # 실제 패키지 위치
sys.path[:0] = [str(root), str(root / 'test')]
from box_pose.box_fit import BoxSpec, FitParams, levenberg_marquardt, residuals  # noqa: E402
from synth_cloud import cloud, FLOOR_Z, head_camera  # noqa: E402

params = FitParams(floor_z=FLOOR_Z, max_iter=100)
truth = np.array([-0.55, 0.03, np.deg2rad(25)])
for spec in (BoxSpec('closed', 0.12, 0.09, 0.08),
             BoxSpec('open', 0.20, 0.14, 0.08, open=True)):
    pts = cloud(spec, truth, head_camera(), outliers=0.05)
    start = truth + [0.01, -0.01, 0.05]
    ours = levenberg_marquardt(pts, start, spec, params).beta
    ref = least_squares(lambda b: residuals(pts, b, spec, FLOOR_Z)[0], start,
                        jac=lambda b: residuals(pts, b, spec, FLOOR_Z)[1],
                        loss='huber', f_scale=params.huber_k, xtol=1e-12, ftol=1e-12).x
    diff = ours - ref
    print(f'{spec.name}: 위치 차 {np.linalg.norm(diff[:2]) * 1000:.3f} mm, '
          f'θ 차 {abs(np.rad2deg(diff[2])):.3f}°')
