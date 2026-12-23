"""경로의 회전량과 그에 맞춘 속도 비율 (RPP 코너 감속, lane_drive). ROS 없음."""
import numpy as np


def path_turn_deg(xy, step=0.05, win=0.10):
    """경로 안에서 진행 방향이 가장 많이 바뀐 양 (deg, 0 이상). win 길이 구간의 방향을 step 마다 잼.

    점 사이 방향 대신 win 구간을 쓰는 이유: 격자 경로의 작은 꺾임(2 cm)을 회전으로 보지 않게.
    """
    p = np.asarray(xy, float).reshape(-1, 2)
    if len(p) < 3:
        return 0.0
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    s, i = np.unique(s, return_index=True)          # 겹친 점 제거
    p = p[i]
    if s[-1] < win + step:
        return 0.0
    q = np.arange(0.0, s[-1] - win + 1e-6, step)

    def at(z):
        return np.column_stack([np.interp(z, s, p[:, 0]), np.interp(z, s, p[:, 1])])
    d = at(q + win) - at(q)
    h = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    return float(np.degrees(h.max() - h.min()))


def turn_speed_pct(turn_deg, lo_deg, hi_deg, min_pct):
    """회전량 → 속도 비율 (%). lo_deg 이하 100, hi_deg 이상 min_pct, 사이는 직선."""
    return float(np.interp(turn_deg, [lo_deg, max(hi_deg, lo_deg + 1e-3)], [100.0, min_pct]))


class TurnSpeed:
    """줄이는 건 바로, 올리는 건 hold 초 기다린 뒤 rise_pct (%/s) 로 천천히.

    코너에서 경로가 잠깐 곧게 보였다가 다시 꺾이는 경우(2026-12-23 bag)에 속도가 되살아나지 않게.
    """

    def __init__(self, lo_deg=15.0, hi_deg=40.0, min_pct=50.0, hold=1.0, rise_pct=50.0):
        self.lo, self.hi, self.min_pct = lo_deg, hi_deg, min_pct
        self.hold, self.rise = hold, rise_pct
        self.reset()

    def reset(self):
        self.pct, self.t, self.low_t = 100.0, None, -1e9

    def update(self, xy, t):
        want = turn_speed_pct(path_turn_deg(xy), self.lo, self.hi, self.min_pct)
        dt = 0.0 if self.t is None else max(t - self.t, 0.0)
        self.t = t
        if want <= self.pct:
            self.pct, self.low_t = want, t
        elif t - self.low_t > self.hold:
            self.pct = min(want, self.pct + self.rise * dt)
        return self.pct
