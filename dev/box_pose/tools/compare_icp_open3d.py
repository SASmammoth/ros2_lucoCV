#!/usr/bin/env python3
"""Open3D point-to-plane ICP 와 비교 (명세 8장). open3d 필요, 런타임에는 쓰지 않음."""
import sys
from pathlib import Path

import numpy as np
import open3d as o3d

root = Path(__file__).resolve().parents[3] / 'box_pose'  # 실제 패키지 위치
sys.path[:0] = [str(root), str(root / 'test')]
from box_pose.box_fit import BoxSpec, FitParams, fit_box  # noqa: E402
from synth_cloud import cloud, FLOOR_Z, head_camera, slabs  # noqa: E402

STEP = 0.005


def model_cloud(spec):
    """상자 좌표계의 표면 점·법선 (열린 상자는 판들의 겉면 중 다른 판 속이 아닌 것)."""
    parts = slabs(spec)
    pts, nrm = [], []
    for center, half in parts:
        for axis in range(3):
            u, v = [i for i in range(3) if i != axis]
            gu, gv = np.meshgrid(*[np.arange(-half[i] + STEP / 2, half[i], STEP)
                                   if 2 * half[i] > STEP else np.zeros(1) for i in (u, v)])
            for sign in (-1, 1):
                p = np.zeros((gu.size, 3))
                p[:, u], p[:, v], p[:, axis] = gu.ravel(), gv.ravel(), sign * half[axis]
                n = np.zeros_like(p)
                n[:, axis] = sign
                p += center
                probe = p + n * 1e-4
                inside = np.zeros(len(p), bool)
                for c2, h2 in parts:
                    inside |= np.all(np.abs(probe - c2) < h2, axis=1)
                pts.append(p[~inside])
                nrm.append(n[~inside])
    out = o3d.geometry.PointCloud()
    out.points = o3d.utility.Vector3dVector(np.vstack(pts))
    out.normals = o3d.utility.Vector3dVector(np.vstack(nrm))
    return out


def main():
    params = FitParams(floor_z=FLOOR_Z)
    truth = np.array([-0.55, 0.03, np.deg2rad(25)])
    T = head_camera()
    reg = o3d.pipelines.registration
    for spec in (BoxSpec('closed', 0.12, 0.09, 0.08),
                 BoxSpec('open', 0.20, 0.14, 0.08, open=True)):
        pts = cloud(spec, truth, T)
        beta = fit_box(pts, T[:2, 3], spec, params).beta
        init = np.eye(4)                                  # 상자 → base
        c, s = np.cos(beta[2] + 0.05), np.sin(beta[2] + 0.05)
        init[:2, :2] = [[c, -s], [s, c]]
        init[:3, 3] = [beta[0] + 0.01, beta[1] - 0.01, FLOOR_Z + spec.H / 2]
        source = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
        loss = reg.HuberLoss(params.huber_k)
        res = reg.registration_icp(
            source, model_cloud(spec), 0.03, np.linalg.inv(init),
            reg.TransformationEstimationPointToPlane(loss),
            reg.ICPConvergenceCriteria(max_iteration=100))
        pose = np.linalg.inv(res.transformation)          # 역행렬이 상자 자세
        yaw = np.arctan2(pose[1, 0], pose[0, 0])
        tilt = np.rad2deg(np.arccos(np.clip(pose[2, 2], -1, 1)))
        print(f'{spec.name}: 위치 차 {np.linalg.norm(pose[:2, 3] - beta[:2]) * 1000:.1f} mm, '
              f'yaw 차 {abs(np.rad2deg(yaw - beta[2])):.2f}°, roll·pitch {tilt:.2f}°')


if __name__ == '__main__':
    main()
