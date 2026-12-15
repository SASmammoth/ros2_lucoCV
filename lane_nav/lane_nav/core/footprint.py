"""로봇 외형(직사각형)과 벽 사이 여유 계산. ROS 의존 없음.

외형은 base 프레임(x = 진행 방향) 기준 직사각형: x ∈ [−rear, front], y ∈ [−half_w, half_w].

기본값 = 바퀴 외형 (대회 기준이 "바퀴가 선에 닿으면"이라서, 2026-12-15 결정).
  URDF: 바퀴 축 x ±0.1778 + 반지름 0.1143 → 앞뒤 ±0.292, 바퀴 바깥 면 y ±0.212 → 폭 0.424.
  바퀴를 위에서 본 투영 전체라 보수적이다 (실제 접지면은 앞뒤 약 ±0.18).
몸체 외형 (접은 팔 포함, 팀원 Nav2 footprint): base_front 기준 front 0.37, rear 0.31, 폭 0.46.
  → BODY_FOOTPRINT. 선 위로 몸체가 걸치는 것은 허용되지만, 바닥 위 물체와 부딪히는지는 이걸로 본다.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Footprint:
    front: float = 0.292    # 회전 중심 → 앞끝 (카메라·팔 쪽)
    rear: float = 0.292     # 회전 중심 → 뒤끝
    width: float = 0.424

    @property
    def half_w(self):
        return self.width / 2.0

    @property
    def length(self):
        return self.front + self.rear

    def corners(self, x=0.0, y=0.0, yaw=0.0):
        """네 꼭짓점 (4, 2), 반시계."""
        c = np.array([[self.front, self.half_w], [-self.rear, self.half_w],
                      [-self.rear, -self.half_w], [self.front, -self.half_w]])
        cs, sn = np.cos(yaw), np.sin(yaw)
        return np.column_stack([x + cs * c[:, 0] - sn * c[:, 1], y + sn * c[:, 0] + cs * c[:, 1]])


BODY_FOOTPRINT = Footprint(front=0.37, rear=0.31, width=0.46)


def rect_sdf(px, py, fp: Footprint):
    """base 좌표 점들 → 외형 직사각형까지 부호 거리 (밖 +, 안 −). px, py 같은 모양 배열."""
    cx = (fp.front - fp.rear) / 2.0                 # 직사각형 중심은 회전 중심에서 앞으로 cx
    hx = fp.length / 2.0
    qx = np.abs(px - cx) - hx
    qy = np.abs(py) - fp.half_w
    out = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    return out + inside


def clearance(poses, wall_xy, fp: Footprint, chunk=64):
    """clearance_detail 의 여유 값만."""
    return clearance_detail(poses, wall_xy, fp, chunk)[0]


def clearance_detail(poses, wall_xy, fp: Footprint, chunk=64):
    """자세마다 외형과 벽 점 사이 최소 거리 (m). 벽 점이 외형 안이면 음수.

    poses: (M, 3) [x, y, yaw], wall_xy: (N, 2) 같은 프레임의 벽 점.
    반환: 여유 (M,) — 벽 점이 없으면 inf, 가장 가까운 벽 점 (M, 2) — 없으면 nan.
    자세 × 벽 점 행렬로 한 번에 계산 (메모리 때문에 chunk 개 자세씩).
    """
    poses = np.asarray(poses, dtype=float).reshape(-1, 3)
    wall_xy = np.asarray(wall_xy, dtype=float).reshape(-1, 2)
    out = np.full(len(poses), np.inf)
    near = np.full((len(poses), 2), np.nan)
    if len(wall_xy) == 0:
        return out, near
    reach = np.hypot(max(fp.front, fp.rear), fp.half_w) + 0.3   # 이보다 먼 벽 점은 볼 필요 없음
    for s in range(0, len(poses), chunk):
        p = poses[s:s + chunk]
        # 후보 벽 점: 자세 묶음 근처만
        lo = p[:, :2].min(axis=0) - reach
        hi = p[:, :2].max(axis=0) + reach
        sel = np.all((wall_xy >= lo) & (wall_xy <= hi), axis=1)
        w = wall_xy[sel]
        if len(w) == 0:
            continue
        dx = w[None, :, 0] - p[:, None, 0]
        dy = w[None, :, 1] - p[:, None, 1]
        c, sn = np.cos(p[:, 2])[:, None], np.sin(p[:, 2])[:, None]
        bx = c * dx + sn * dy                       # 벽 점을 각 자세의 base 좌표로
        by = -sn * dx + c * dy
        sd = rect_sdf(bx, by, fp)
        k = sd.argmin(axis=1)
        out[s:s + chunk] = sd[np.arange(len(p)), k]
        near[s:s + chunk] = w[k]
    return out, near
