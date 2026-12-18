"""벽 기억 격자 (명세 7장). ROS 의존 없음.

odom(고정 프레임)에 붙은 격자를 로봇 중심으로 size × size 만 유지한다.
격자는 odom 의 정수 칸 격자 위에 있고, 로봇이 움직이면 "정수 칸 단위로만" 밀어서 보간으로 벽이 번지지 않는다.
  칸 (i, j) ↔ odom 좌표  x = (j0 + j + 0.5)·res,  y = (i0 + i + 0.5)·res   (i = 행 = y, j = 열 = x)
  → nav_msgs/OccupancyGrid 와 같은 배치 (data[i * width + j], origin = (j0·res, i0·res)).

칸마다 저장: 점수 S, 마지막으로 벽을 본 주행거리 s_seen, 본 적 있는지 known 과 그 주행거리 known_s.
"""
from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass
class GridParams:
    size: float = 3.0
    resolution: float = 0.02
    a_hit: float = 2.0
    a_miss: float = 1.0
    s_max: float = 10.0
    s_on: float = 4.0
    s_off: float = 1.0
    # 이만큼 더 달리는 동안 다시 안 보이면 벽 삭제 (식 5). 명세 기본 1.5 m 는 부족: 시야가 좁아 벽이
    # 멀리서(최대 약 1.5 m 앞) 한 번 보이고 옆으로 빠지므로 "처음 보이는 거리 + 로봇 길이" 이상 (sim_track)
    keep_dist: float = 2.5
    k_rot: float = 0.0          # 회전도 거리로 환산 (m/rad). 기본 0
    gap_close: float = 0.10     # 이 이하 틈은 막음 (7.3)
    # 이 프레임 수 이상 보여야 "본 적 있음". 벽이 켜지려면 S_on/a_hit = 2 번 찍혀야 하므로 같게 맞춘다.
    # 1 이면 처음 보인 프레임에 선 너머까지 known 이 되어, 벽이 켜지기 전에 채우기가 선을 넘어 샌다
    known_min: int = 2
    # 따로 떨어진 작은 벽 덩어리 지우기 (빛번짐). 틈 잇기(gap_close) 한 벽에서 8-연결 덩어리의 벽 칸 수가
    # 이보다 적고 이번 프레임에 한 칸도 안 찍혔으면 그 덩어리를 격자에서 지운다 (0 이면 끔).
    # 안 보이는 칸(사각지대)은 miss 로 안 깎여 빛번짐이 keep_dist 만큼 남던 문제. 지금 찍히는 덩어리는
    # 남김 (새 벽이 시야 끝에서 조금씩 들어올 때 지워지지 않게). 가상 벽(add_segments)은 지우지 않음
    min_wall_cells: int = 0


def _shift(a, di, dj, fill):
    """배열을 (di, dj) 칸만큼 밀기: 새 a[i, j] = 옛 a[i + di, j + dj]. 밖에서 들어온 칸은 fill."""
    out = np.full_like(a, fill)
    n0, n1 = a.shape
    if abs(di) >= n0 or abs(dj) >= n1:
        return out
    src_i = slice(max(di, 0), n0 + min(di, 0))
    dst_i = slice(max(-di, 0), n0 + min(-di, 0))
    src_j = slice(max(dj, 0), n1 + min(dj, 0))
    dst_j = slice(max(-dj, 0), n1 + min(-dj, 0))
    out[dst_i, dst_j] = a[src_i, src_j]
    return out


class LaneGrid:
    def __init__(self, p: GridParams = None):
        self.p = p or GridParams()
        self.res = self.p.resolution
        self.n = int(round(self.p.size / self.res))
        n = self.n
        self.i0 = -n // 2
        self.j0 = -n // 2
        self.S = np.zeros((n, n), np.float32)
        self.s_seen = np.full((n, n), -np.inf)
        self.wall = np.zeros((n, n), bool)
        self.known = np.zeros((n, n), bool)
        self.known_s = np.full((n, n), -np.inf)
        self.known_n = np.zeros((n, n), np.int16)     # 보인 프레임 수 (known_min 까지만 셈)
        self.pinned = np.zeros((n, n), bool)          # 가상 벽 칸 (작은 덩어리 지우기에서 제외)
        self.s = 0.0                # 누적 주행거리 (식 5)
        self._centers = None

    # ---------- 좌표 ----------
    @property
    def origin(self):
        """격자 왼쪽 아래 모서리의 odom 좌표 (OccupancyGrid.info.origin)."""
        return self.j0 * self.res, self.i0 * self.res

    def to_ij(self, xy):
        """odom xy (N, 2) → 칸 번호 (i, j) 와 격자 안인지."""
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        j = np.floor(xy[:, 0] / self.res).astype(np.int64) - self.j0
        i = np.floor(xy[:, 1] / self.res).astype(np.int64) - self.i0
        ok = (i >= 0) & (i < self.n) & (j >= 0) & (j < self.n)
        return i, j, ok

    def cell_centers(self):
        """모든 칸 중심의 odom xy, (n, n, 2). 격자가 밀리지 않으면 다시 계산하지 않음."""
        key = (self.i0, self.j0)
        if self._centers is None or self._centers[0] != key:
            k = np.arange(self.n)
            xs = (self.j0 + k + 0.5) * self.res
            ys = (self.i0 + k + 0.5) * self.res
            gx, gy = np.meshgrid(xs, ys)
            self._centers = (key, np.stack([gx, gy], axis=-1))
        return self._centers[1]

    def recenter(self, x, y):
        """로봇(odom x, y)이 가운데 오도록 정수 칸 단위로 격자를 민다."""
        new_j0 = int(math.floor(x / self.res)) - self.n // 2
        new_i0 = int(math.floor(y / self.res)) - self.n // 2
        di, dj = new_i0 - self.i0, new_j0 - self.j0
        if di == 0 and dj == 0:
            return
        self.S = _shift(self.S, di, dj, 0.0)
        self.s_seen = _shift(self.s_seen, di, dj, -np.inf)
        self.wall = _shift(self.wall, di, dj, False)
        self.known = _shift(self.known, di, dj, False)
        self.known_s = _shift(self.known_s, di, dj, -np.inf)
        self.known_n = _shift(self.known_n, di, dj, 0)
        self.pinned = _shift(self.pinned, di, dj, False)
        self.i0, self.j0 = new_i0, new_j0

    # ---------- 갱신 ----------
    def advance(self, dist, dtheta=0.0):
        """식 (5): s ← s + ‖Δp‖ (+ k_rot·|Δθ|)."""
        self.s += abs(dist) + self.p.k_rot * abs(dtheta)

    def update(self, hit_xy, visible):
        """한 프레임 관측 반영.

        hit_xy: 이번에 찍힌 벽(흰 선) 점, odom xy (N, 2)
        visible: (n, n) bool, 이번 프레임에 "보이는" 칸 (명세 7.1, ground.visible_floor 로 계산)

        식 (4)  벽 점이 찍힌 칸        S ← min(S + a_hit, S_max)
                보이는데 벽이 없는 칸  S ← max(S − a_miss, 0)
                안 보이는 칸           그대로
                벽 켜짐 S ≥ S_on, 꺼짐 S ≤ S_off (히스테리시스)
        """
        p = self.p
        hit = np.zeros((self.n, self.n), bool)
        if len(hit_xy):
            i, j, ok = self.to_ij(hit_xy)
            hit[i[ok], j[ok]] = True
        # 1칸 떨림 때문에 벽이 깎이지 않도록, 찍힌 벽을 1칸 부풀린 곳에는 miss 를 주지 않는다
        near = cv2.dilate(hit.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        self.S[hit] = np.minimum(self.S[hit] + p.a_hit, p.s_max)
        self.s_seen[hit] = self.s
        miss = visible & ~near
        self.S[miss] = np.maximum(self.S[miss] - p.a_miss, 0.0)
        self.known_n[visible] = np.minimum(self.known_n[visible] + 1, self.p.known_min)
        self.known_s[visible] = self.s
        self._forget()
        self._drop_small(hit)

    def _drop_small(self, hit):
        """벽 칸이 min_wall_cells 개 미만인 덩어리 중 이번에 안 찍히고 가상 벽도 없는 것을 지운다."""
        k = self.p.min_wall_cells
        if k <= 0 or not self.wall.any():
            return
        n, lab = cv2.connectedComponents(self.walls(closed=True).astype(np.uint8), connectivity=8)
        if n <= 1:
            return
        own = lab[self.wall]                                  # 실제 벽 칸만 셈 (틈 잇기로 생긴 칸 제외)
        cnt = np.bincount(own, minlength=n)
        keep = cnt >= k
        keep[np.unique(lab[hit & self.wall])] = True
        keep[np.unique(lab[self.pinned])] = True
        keep[0] = True
        drop = ~keep[lab] & self.wall
        if drop.any():
            self.S[drop] = 0.0
            self.s_seen[drop] = -np.inf
            self.wall[drop] = False

    def _forget(self):
        """식 (5): s − s_seen > keep_dist 이면 S = 0. 시간으로는 지우지 않는다 (멈춰 있으면 그대로)."""
        p = self.p
        old = (self.s - self.s_seen) > p.keep_dist
        self.S[old] = 0.0
        self.known_n[(self.s - self.known_s) > p.keep_dist] = 0
        self.known = self.known_n >= p.known_min
        self.wall = (self.S >= p.s_on) | (self.wall & (self.S > p.s_off))
        self.pinned &= self.wall

    def segments_mask(self, segs_xy):
        """odom 선분 [(x0, y0, x1, y1), ...] 을 1칸 두께로 그린 (n, n) bool. 격자 상태는 안 바꿈."""
        img = np.zeros((self.n, self.n), np.uint8)
        for x0, y0, x1, y1 in segs_xy:
            i0, j0, _ = self.to_ij([[x0, y0]])
            i1, j1, _ = self.to_ij([[x1, y1]])
            cv2.line(img, (int(j0[0]), int(i0[0])), (int(j1[0]), int(i1[0])), 1, 1)
        return img.astype(bool)

    def add_segments(self, segs_xy):
        """가상 벽 (7.4): odom 선분 [(x0, y0, x1, y1), ...] 을 점수 S_max 벽으로 그린다. 7.2 규칙으로 사라짐."""
        m = self.segments_mask(segs_xy)
        self.S[m] = self.p.s_max
        self.s_seen[m] = self.s
        self.wall |= m
        self.pinned |= m

    # ---------- 출력 ----------
    def walls(self, closed=True):
        """벽 (n, n) bool. closed 면 gap_close 이하 틈을 막은 것 (7.3, 저장된 상태는 바꾸지 않음)."""
        if not closed or self.p.gap_close <= 0:
            return self.wall.copy()
        k = int(round(self.p.gap_close / self.res)) | 1
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        return cv2.morphologyEx(self.wall.astype(np.uint8), cv2.MORPH_CLOSE, kern).astype(bool)

    def occupancy(self, closed=True):
        """/lane_grid 용 int8 (n, n): 벽 100, 나머지 0. −1 은 쓰지 않는다."""
        return np.where(self.walls(closed), 100, 0).astype(np.int8)

    def known_occupancy(self):
        """/lane/known 용 int8: 본 적 있는 칸 100."""
        return np.where(self.known, 100, 0).astype(np.int8)

    def wall_points(self, closed=True):
        """벽 칸 중심 odom xy (N, 2)."""
        return self.cell_centers()[self.walls(closed)]
