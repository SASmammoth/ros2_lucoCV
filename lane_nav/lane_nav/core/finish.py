"""노란 선(End) 확정 (명세 9장). ROS 의존 없음.

바닥 투영한 노란 점에 직선을 맞춰
  - 길이 ≥ min_len (0.4 m)
  - 경로 진행 방향과 min_angle (60°) 이상 벌어짐
  - confirm_frames (5) 프레임 연속
이면 확정. 확정된 뒤에는 관측을 평균해 위치를 다듬는다.
정지: lane_path_node.on_finish 가 정지 평면을 "선에서 (rear + gap) 너머" 로 잡는다 (바퀴 뒤끝이 선을 gap 넘음).
  아래 stop_line() 은 예전 방식(앞끝이 선 gap 앞)으로, 노드에서는 쓰지 않는다.
"""
from dataclasses import dataclass
import math

import numpy as np


@dataclass
class FinishParams:
    min_points: int = 30
    min_len: float = 0.40
    min_angle_deg: float = 60.0
    max_rms: float = 0.03           # 직선에서 벗어난 정도 (m)
    confirm_frames: int = 5
    max_jump: float = 0.15          # 연속 프레임 사이 중점이 이보다 많이 움직이면 다시 셈


def fit_line(xy):
    """주성분으로 직선 맞추기. 반환: (중점, 방향 단위벡터, 길이, rms) 또는 None."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    if len(xy) < 2:
        return None
    c = xy.mean(axis=0)
    _, sv, vt = np.linalg.svd(xy - c, full_matrices=False)
    d = vt[0]
    t = (xy - c) @ d
    lo, hi = np.percentile(t, [2, 98])
    rms = float(sv[1] / math.sqrt(len(xy))) if len(sv) > 1 else 0.0
    mid = c + d * (lo + hi) / 2.0
    return mid, d, float(hi - lo), rms


class FinishDetector:
    def __init__(self, p: FinishParams = None):
        self.p = p or FinishParams()
        self.count = 0
        self.last_mid = None
        self.confirmed = False
        self._acc = []              # 확정 뒤 (중점, 방향) 누적
        self._ends = []             # 확정 뒤 관측한 선 양끝 점 (선 너머 가상 벽 위치, extent())

    def reset(self):
        self.__init__(self.p)

    def update(self, yellow_xy, path_yaw):
        """한 프레임. yellow_xy: odom 노란 점 (N, 2), path_yaw: 지금 경로 진행 방향 (rad). 반환: 확정 여부."""
        p = self.p
        ok = False
        fit = fit_line(yellow_xy) if len(yellow_xy) >= p.min_points else None
        if fit is not None:
            mid, d, length, rms = fit
            h = np.array([math.cos(path_yaw), math.sin(path_yaw)])
            ang = math.degrees(math.acos(min(1.0, abs(d @ h))))
            ok = length >= p.min_len and ang >= p.min_angle_deg and rms <= p.max_rms
            if ok and self.last_mid is not None and np.hypot(*(mid - self.last_mid)) > p.max_jump:
                self.count = 0
        if ok:
            self.count += 1
            self.last_mid = mid
            if self.count >= p.confirm_frames:
                self.confirmed = True
            if self.confirmed:
                ref = self._acc[0][1] if self._acc else d          # 방향 부호를 첫 관측과 맞춤
                self._acc.append((mid, d if d @ ref >= 0 else -d))
                self._ends += [mid - d * length / 2.0, mid + d * length / 2.0]
        elif not self.confirmed:
            self.count = 0
            self.last_mid = None
        return self.confirmed

    def line(self):
        """확정된 선 (중점, 방향). 누적 평균."""
        if not self._acc:
            return None
        mids = np.array([a[0] for a in self._acc])
        dirs = np.array([a[1] for a in self._acc])
        d = dirs.mean(axis=0)
        return mids.mean(axis=0), d / np.linalg.norm(d)

    def extent(self):
        """확정된 선의 양끝 (a, b) odom xy. 지금까지 본 끝점을 평균 선에 투영한 최소 ~ 최대 (합집합).

        한 프레임에는 선 일부만 보일 수 있어서 (pan, 시야 끝) 프레임마다 길이를 평균하지 않고 합친다.
        """
        ln = self.line()
        if ln is None or not self._ends:
            return None
        mid, d = ln
        t = (np.array(self._ends) - mid) @ d
        return mid + d * t.min(), mid + d * t.max()

    def stop_line(self, robot_xy, front, gap):
        """center_path.plan 의 stop_line: (점, 법선). 로봇 중심이 이 평면을 넘지 않으면 앞끝이 선 gap 앞."""
        ln = self.line()
        if ln is None:
            return None
        mid, d = ln
        nv = np.array([-d[1], d[0]])
        if (mid - np.asarray(robot_xy)) @ nv < 0:       # 법선이 로봇 → 선 방향을 향하게
            nv = -nv
        return mid - nv * (front + gap), nv
