"""차로 중심 경로 (명세 8장). ROS 의존 없음.

1. 로봇이 있는 차로만 채우기 (8.1): 본 적 있는 칸 + 로봇 주변, 벽이 아닌 칸을 로봇 칸에서 4방향 연결로 채움.
   로봇 바로 뒤에 가상 벽을 긋는다 (지나온 벽은 지워지므로 뒤로 새지 않게). 이 벽은 채우기에만 쓴다.
2. 새는지 검사 (8.2): 채운 영역에서 벽까지 거리 D 의 최댓값 > leak_dist 이면 차선이 끊겨 밖으로 샌 것.
3. 경로 (8.3): 칸 비용 c = 1 / max(D, d_floor)^4 로 Dijkstra → 벽에서 먼(가운데) 칸이 싸다.
   목표 = D ≥ d_goal_min 인 칸 중 로봇에서 (차로 안으로) 가장 먼 칸.
   → 가우시안으로 다듬기(양 끝 고정) → path_step 간격으로 다시 나누고 yaw → 외형 검사로 잘라 냄.
"""
from dataclasses import dataclass, field
import math

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .footprint import clearance, clearance_detail, Footprint  # noqa: I101


@dataclass
class PathParams:
    leak_dist: float = 0.50
    d_goal_min: float = 0.25
    d_floor: float = 0.02           # 식 (6) 의 max(D, 0.02)
    smooth_sigma: float = 0.20
    path_step: float = 0.05
    fill_front: float = 0.60        # 로봇 주변으로 채울 수 있는 앞쪽 끝 (카메라가 바닥을 보기 시작하는 곳까지)
    rear_gap: float = 0.02          # 뒤쪽 가상 벽: 로봇 뒤끝에서 이만큼 뒤
    rear_half: float = 1.00         # 뒤쪽 가상 벽 최대 반 길이 (양쪽 벽에 닿으면 거기서 멈춤)
    goal_min_forward: float = 0.20  # 목표 칸은 로봇 앞쪽 이 거리 이상 (base x)
    # 직각 코너 규칙: 위 규칙으로 고른 목표까지가 corner_len 보다 짧으면 (앞이 막힘) 옆으로 꺾인 길도 목표로 본다.
    # 목표는 앞 0.2 m 이상 + 벽 / 못 본 곳에서 d_goal_min 이상이라, 앞쪽 선까지 0.4 m 가 안 되면 고를 칸이 없어
    # no_goal 로 멈췄다 (2026-12-24 bag, 같은 코너 2 번). 노란 선 정지 중(stop_line)에는 안 씀. 0 이면 끔
    corner_len: float = 0.60
    corner_side: float = 0.25       # 옆으로 이만큼 벗어난 칸만 (앞쪽 거리 goal_min_forward 는 안 봄)
    corner_unseen: float = 0.06     # 못 본 곳에서는 이만큼만 떨어지면 됨 (벽에서는 d_goal_min 그대로)
    # 목표까지 벽에서 이만큼 떨어진 칸만 밟고 갈 수 있어야 함 = 폭 2 배(30 cm)보다 좁은 틈 너머는 목표로 안 봄
    # (바퀴 폭 42 cm). 더러워져 끊긴 앞쪽 선의 틈으로 목표가 나가 코너에서 곧장 가던 문제. 0 이면 끔
    goal_pass: float = 0.15
    cost_uses_unknown: bool = True  # 식 (6) 의 D 대신 Db(벽 또는 못 본 칸까지 거리)
    start_stub: float = 0.15        # 로봇 방향으로 이만큼 곧게 나간 점에서 Dijkstra 시작 (출발 꺾임 방지)
    # 외형 보정 (명세에 없음): 외형-벽 여유가 relax_target 보다 작은 자세를 경로 법선 방향으로 밀어냄
    relax_target: float = 0.04      # 벽 칸 중심 기준 (테이프 가장자리 기준으로는 약 1.2 cm 작음)
    relax_iters: int = 15
    relax_step: float = 0.01        # 한 번에 미는 최대 거리 (m)
    relax_sigma: float = 0.15       # 미는 양을 경로 따라 퍼뜨리는 폭 (m)
    check_skip: float = 0.20        # 외형 검사로 자를 때 앞 이 거리는 보지 않음 (출발 직후는 제어기 몫)
    # 작은 벽 덩어리 무시: 8-연결 덩어리의 칸 수가 이보다 적으면. 0 이면 끔. 빛번짐 / 바닥 물체 부스러기가
    # 차로 가운데에 점 벽으로 남아 목표 · 경로를 망가뜨림 (2026-12-16 bag). 처음엔 가로 · 세로 10 cm 기준이었으나
    # 칸 수 기준으로 바꿈 (2026-12-16). 지금 찍히는 덩어리용: 안 찍히는 것은 LaneGrid.min_wall_cells 가 격자에서 지움
    min_wall_cells: int = 0
    footprint: Footprint = field(default_factory=Footprint)


@dataclass
class PathResult:
    ok: bool
    reason: str = ''
    path: np.ndarray = None         # (M, 3) odom [x, y, yaw]
    length: float = 0.0
    leak: bool = False
    max_d: float = 0.0
    min_clear: float = math.inf     # 경로 위 외형 최소 여유 (m)
    region: np.ndarray = None       # 채운 영역 (n, n) bool (디버그)
    goal: tuple = None


_NEIGHBORS = [(0, 1, 1.0), (1, 0, 1.0), (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2))]


def _xy_to_px(xy, origin, res):
    """odom xy → 격자 픽셀 (열 j, 행 i) 실수."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    return np.column_stack([(xy[:, 0] - origin[0]) / res - 0.5,
                            (xy[:, 1] - origin[1]) / res - 0.5])


def _base_to_odom(pose, pts):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    pts = np.asarray(pts, dtype=float).reshape(-1, 2)
    return np.column_stack([x + c * pts[:, 0] - s * pts[:, 1], y + s * pts[:, 0] + c * pts[:, 1]])


def _grid_graph(region, weight):
    """region 칸들 사이 8방향 무방향 그래프. weight(a_idx, b_idx, step) → 간선 비용 배열."""
    n0, n1 = region.shape
    idx = -np.ones(region.shape, np.int64)
    idx[region] = np.arange(int(region.sum()))
    rows, cols, vals = [], [], []
    for di, dj, step in _NEIGHBORS:
        a = region[max(0, -di):n0 - max(0, di), max(0, -dj):n1 - max(0, dj)]
        b = region[max(0, di):n0 + min(0, di) or None, max(0, dj):n1 + min(0, dj) or None]
        both = a & b
        ia = idx[max(0, -di):n0 - max(0, di), max(0, -dj):n1 - max(0, dj)][both]
        ib = idx[max(0, di):n0 + min(0, di) or None, max(0, dj):n1 + min(0, dj) or None][both]
        rows.append(ia)
        cols.append(ib)
        vals.append(weight(ia, ib, step))
    n = int(region.sum())
    ij = (np.concatenate(rows), np.concatenate(cols))
    g = coo_matrix((np.concatenate(vals), ij), shape=(n, n))
    return g.tocsr(), idx


def smooth_polyline(xy, sigma, spacing, start_heading=None):
    """xy 를 spacing 간격으로 다시 나눈 뒤 가우시안(σ = sigma m)으로 다듬는다. 양 끝점은 고정.

    끝점 기준 점대칭(odd reflection)으로 늘려서 필터하면 끝점 값이 그대로 남는다.
    start_heading(rad)을 주면 앞쪽은 점대칭 대신 "로봇 방향 직선"으로 늘린다
    → 다듬은 경로가 로봇이 지금 향한 방향으로 출발한다 (제자리 회전 없이 따라갈 수 있는 모양).
    """
    xy = resample(xy, spacing)
    if len(xy) < 3 or sigma <= 0:
        return xy
    s = sigma / spacing
    m = min(len(xy) - 1, int(math.ceil(3 * s)))
    if start_heading is None:
        head = 2 * xy[0] - xy[1:m + 1][::-1]
    else:
        h = np.array([math.cos(start_heading), math.sin(start_heading)])
        head = xy[0] - (np.arange(m, 0, -1) * spacing)[:, None] * h
    tail = 2 * xy[-1] - xy[-m - 1:-1][::-1]
    ext = np.vstack([head, xy, tail])
    sm = gaussian_filter1d(ext, s, axis=0, mode='nearest')
    out = sm[m:m + len(xy)]
    out[0], out[-1] = xy[0], xy[-1]
    return out


def resample(xy, step):
    """폴리라인을 호 길이 step 간격으로 다시 나눔 (끝점 포함)."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    if len(xy) < 2:
        return xy
    seg = np.hypot(*np.diff(xy, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-9:
        return xy[:1]
    k = max(1, int(math.ceil(s[-1] / step)))
    t = np.linspace(0.0, s[-1], k + 1)
    return np.column_stack([np.interp(t, s, xy[:, 0]), np.interp(t, s, xy[:, 1])])


def with_yaw(xy):
    """폴리라인 (M, 2) → 자세 (M, 3), yaw = 접선 방향."""
    d = np.gradient(xy, axis=0) if len(xy) > 1 else np.array([[1.0, 0.0]])
    return np.column_stack([xy, np.arctan2(d[:, 1], d[:, 0])])


def drop_small_walls(walls, min_cells):
    """칸 수가 min_cells 미만인 8-연결 벽 덩어리를 뺀 사본 (빛번짐 / 바닥 물체 부스러기)."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(walls.astype(np.uint8), connectivity=8)
    if n <= 1:
        return walls
    small = st[:, cv2.CC_STAT_AREA] < min_cells
    small[0] = False
    return walls & ~small[lab]


def plan(walls, known, origin, res, pose, p: PathParams = None, stop_line=None):
    """중심 경로 계획.

    walls: (n, n) bool 벽 (틈 잇기 한 것), known: (n, n) bool 본 적 있는 칸
    origin: 격자 왼쪽 아래 odom 좌표, res: 칸 크기, pose: 로봇 odom (x, y, yaw)
    stop_line: (point_xy, normal_xy) 이면 n·(p − point) ≥ 0 인 곳부터 잘라 냄 (노란 선 정지용)
    """
    p = p or PathParams()
    fp = p.footprint
    n0, n1 = walls.shape
    if p.min_wall_cells > 0:
        walls = drop_small_walls(walls, p.min_wall_cells)

    # ---- 8.1 채울 수 있는 칸 ----
    robot = np.zeros(walls.shape, np.uint8)
    box = np.array([[p.fill_front, fp.half_w + 0.02], [-fp.rear, fp.half_w + 0.02],
                    [-fp.rear, -fp.half_w - 0.02], [p.fill_front, -fp.half_w - 0.02]])
    poly = _xy_to_px(_base_to_odom(pose, box), origin, res)
    cv2.fillPoly(robot, [np.round(poly).astype(np.int32)], 1)
    block = np.zeros(walls.shape, np.uint8)
    xr = -(fp.rear + p.rear_gap)
    # 뒤쪽 가상 벽: 로봇 뒤 점에서 좌우로 뻗어 "처음 만나는 벽"까지 (최대 rear_half).
    # 길이를 고정하면 급한 코너에서 벽 끝과 선 사이 틈으로 지나온 차로로 샌다.
    ends = []
    for side in (-1.0, 1.0):
        ys = side * np.arange(0.0, p.rear_half + 1e-9, res / 2.0)
        pts_b = np.column_stack([np.full(len(ys), xr), ys])
        px = _xy_to_px(_base_to_odom(pose, pts_b), origin, res)
        pj, pi = np.round(px[:, 0]).astype(int), np.round(px[:, 1]).astype(int)
        inside = (pi >= 0) & (pi < n0) & (pj >= 0) & (pj < n1)
        hit = np.zeros(len(ys), bool)
        hit[inside] = walls[pi[inside], pj[inside]]
        k = int(np.argmax(hit | ~inside)) if (hit | ~inside).any() else len(ys) - 1
        k = min(k + 2, len(ys) - 1)                         # 벽 안으로 조금 더 (틈 없게)
        ends.append((pj[k], pi[k]))
    cv2.line(block, ends[0], ends[1], 1, 2)                   # 2칸 두께: 대각선으로 새지 않게
    fillable = (known | robot.astype(bool)) & ~walls & ~block.astype(bool)
    if stop_line is not None:
        # 노란 선 너머는 채우지 않는다. 멀리 보는 카메라에서는 노란 선 너머 빈 바닥이 보여
        # 채우기가 넘어가 "새는 것"으로 멈춘다. (노란 선을 벽으로 넣으면 외형 보정이 경로 끝을 비틀어서 안 씀)
        # stop_line 점은 노란 선에서 (앞끝 + 여유) 앞 → 거기서 front 만큼 더 간 곳부터 막음
        pt, nv = np.asarray(stop_line[0], float), np.asarray(stop_line[1], float)
        cc = np.stack(np.meshgrid(origin[0] + (np.arange(n1) + 0.5) * res,
                                  origin[1] + (np.arange(n0) + 0.5) * res), axis=-1)
        fillable &= ((cc - pt) @ nv) <= fp.front

    sj, si = np.round(_xy_to_px([pose[:2]], origin, res)[0]).astype(int)
    if not (0 <= si < n0 and 0 <= sj < n1) or not fillable[si, sj]:
        return PathResult(False, 'robot_cell_blocked')
    _, lab = cv2.connectedComponents(fillable.astype(np.uint8), connectivity=4)
    region = lab == lab[si, sj]

    # ---- 8.2 새는지 검사 ----
    # D  = 벽까지 거리 (벽만 0)                → 경로 비용 (식 6)
    # Db = 벽 또는 못 본 칸까지 거리            → 새는지 검사, 목표 선택
    # 명세는 max(D) 로 검사하지만, 시야 끝에서 한쪽 선이 아직 안 보이면 그쪽은 벽이 없어 D 가 커진다
    # (실제로 샌 게 아님). 못 본 칸도 경계로 치면 시야 끝은 작아지고, 선 틈으로 새서 선 밖의
    # 넓은 "본 바닥"으로 들어간 경우만 크게 남는다.
    D = cv2.distanceTransform((~walls).astype(np.uint8), cv2.DIST_L2, 5) * res
    free = (known | robot.astype(bool)) & ~walls
    Db = cv2.distanceTransform(free.astype(np.uint8), cv2.DIST_L2, 5) * res
    max_d = float(Db[region].max())
    if max_d > p.leak_dist:
        return PathResult(False, 'leak', leak=True, max_d=max_d, region=region)

    # ---- 8.3 식 (6): c = 1 / max(D, d_floor)^4, Dijkstra ----
    # 비용은 Db(벽 또는 못 본 칸까지)로: 못 본 곳을 빈 공간으로 믿지 않는다 (명세 15장).
    # D(벽만)로 하면 코너에서 아직 안 보인 안쪽 모서리 쪽을 넓다고 보고 너무 일찍 꺾어 모서리를 깎는다.
    dist = Db if p.cost_uses_unknown else D
    c = 1.0 / np.maximum(dist[region], p.d_floor) ** 4
    g_cost, idx = _grid_graph(region, lambda a, b, st: st * res * 0.5 * (c[a] + c[b]))
    g_len, _ = _grid_graph(region, lambda a, b, st: np.full(len(a), st * res))
    seed = idx[si, sj]
    # 로봇 방향으로 start_stub 나간 칸이 영역 안이면 거기서 시작 (경로가 로봇 방향으로 출발)
    stub = None
    if p.start_stub > 0:
        sp = np.array(pose[:2]) + p.start_stub * np.array([math.cos(pose[2]), math.sin(pose[2])])
        tj, ti = np.round(_xy_to_px([sp], origin, res)[0]).astype(int)
        if 0 <= ti < n0 and 0 <= tj < n1 and region[ti, tj]:
            seed, stub = idx[ti, tj], sp
    _, pred = dijkstra(g_cost, directed=False, indices=seed, return_predecessors=True)
    geo = dijkstra(g_len, directed=False, indices=seed)
    # 목표는 Db 기준: 시야 끝(못 본 곳)에서도 d_goal_min 떨어진 칸 → 안 보이는 선 쪽으로 치우친 목표를 피함
    cand = (Db[region] >= p.d_goal_min) & np.isfinite(geo)
    reach = np.isfinite(geo)
    if p.goal_pass > 0:
        rs, cs = np.nonzero(region)
        core = (region & (D >= p.goal_pass)).astype(np.uint8)
        if core[rs[seed], cs[seed]]:                # 로봇이 벽에 붙어 있으면 이 검사는 못 함
            _, cl = cv2.connectedComponents(core, connectivity=4)
            reach &= (cl == cl[rs[seed], cs[seed]])[region]
    cand &= reach
    # 목표는 로봇 앞쪽 칸만: 급한 코너에서는 지나온 차로가 뒤 가상 벽 옆으로 이어질 수 있어
    # "가장 먼 칸"이 뒤쪽이 되면 경로가 되돌아간다
    ii_r, jj_r = np.nonzero(region)
    cx = origin[0] + (jj_r + 0.5) * res - pose[0]
    cy = origin[1] + (ii_r + 0.5) * res - pose[1]
    fwd = cx * math.cos(pose[2]) + cy * math.sin(pose[2])
    cand &= fwd >= p.goal_min_forward
    far = np.where(cand, geo, -1.0)
    if stop_line is None and p.corner_len > 0 and far.max() < p.corner_len:
        # 직각 코너: 출구가 옆에 있고 안쪽 모서리 옆은 아직 못 본 때. 더 먼 칸이 있을 때만 바뀐다
        lat = np.abs(cy * math.cos(pose[2]) - cx * math.sin(pose[2]))
        side = ((D[region] >= p.d_goal_min) & (Db[region] >= p.corner_unseen) & reach
                & (lat >= p.corner_side))
        far = np.maximum(far, np.where(side, geo, -1.0))
    if far.max() < 0:
        return PathResult(False, 'no_goal', max_d=max_d, region=region)
    goal = int(np.argmax(far))

    # 목표 → 로봇으로 거슬러 올라가기 (경로 칸 수만큼만 도는 반복, 칸 전체 반복 아님)
    nodes = [goal]
    while nodes[-1] != seed:
        nodes.append(pred[nodes[-1]])
        if nodes[-1] < 0:
            return PathResult(False, 'trace_failed', max_d=max_d, region=region)
    nodes = np.array(nodes[::-1])
    ii, jj = ii_r, jj_r
    xy = np.column_stack([origin[0] + (jj[nodes] + 0.5) * res,
                          origin[1] + (ii[nodes] + 0.5) * res])
    if stub is None:
        xy[0] = pose[:2]
    else:
        xy = np.vstack([pose[:2], stub, xy[1:]])

    # 다듬기 → 다시 나누기 → yaw
    xy = smooth_polyline(xy, p.smooth_sigma, res, start_heading=pose[2])
    xy = resample(xy, p.path_step)
    path = with_yaw(xy)
    path[0, 2] = pose[2]            # 첫 자세는 로봇의 실제 방향
    wall_xy = np.column_stack([origin[0] + (np.nonzero(walls)[1] + 0.5) * res,
                               origin[1] + (np.nonzero(walls)[0] + 0.5) * res])
    if p.relax_iters > 0:
        path = relax_path(path, wall_xy, fp, p, region, origin, res)

    if stop_line is not None:
        pt, nv = np.asarray(stop_line[0], float), np.asarray(stop_line[1], float)
        sd = (path[:, :2] - pt) @ nv
        past = np.nonzero(sd >= 0)[0]
        if len(past):
            k = past[0]
            if k == 0:
                return PathResult(False, 'at_stop_line', max_d=max_d, region=region)
            # 정지 선과의 교점까지 정확히
            a, b = path[k - 1, :2], path[k, :2]
            t = -sd[k - 1] / (sd[k] - sd[k - 1])
            end = a + t * (b - a)
            path = np.vstack([path[:k], [[end[0], end[1], path[k - 1, 2]]]])

    # 외형 검사: 각 자세에 외형 사각형을 놓고 벽까지 최소 여유. 0 이하 지점부터는 버림
    # (출발 직후 check_skip 안은 보지 않음: 지금 자세와 바로 앞은 제어기(RPP 충돌 검사)가 맡는다)
    clr = clearance(path, wall_xy, fp)
    s_along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(path[:, :2], axis=0).T))])
    bad = np.nonzero((clr <= 0) & (s_along > p.check_skip))[0]
    if len(bad):
        path = path[:bad[0]]
        clr = clr[:bad[0]]
    length = float(np.hypot(*np.diff(path[:, :2], axis=0).T).sum()) if len(path) > 1 else 0.0
    return PathResult(True, 'ok', path=path, length=length, max_d=max_d,
                      min_clear=float(clr.min()) if len(clr) else math.inf, region=region,
                      goal=(float(xy[-1, 0]), float(xy[-1, 1])))


def relax_path(path, wall_xy, fp, p: PathParams, region, origin, res):
    """외형 보정: 여유 < relax_target 인 자세를 "가장 가까운 벽 점 반대쪽"으로 경로 법선 방향으로 민다.

    차로 가운데(식 6)는 원형 로봇에는 좋지만 긴 직사각형은 커브에서 앞·뒤 모서리가 벽에 닿는다.
    미는 양은 경로를 따라 가우시안으로 퍼뜨려 꺾임이 생기지 않게 하고, 첫 자세(로봇)는 고정.
    밀린 점이 채운 영역(region) 밖이면 그 점은 밀지 않는다. 자세 수만큼의 배열 연산을 relax_iters 번.
    """
    P = path.copy()
    if len(P) < 3 or len(wall_xy) == 0:
        return P
    yaw0 = P[0, 2]
    sig = max(p.relax_sigma / p.path_step, 0.5)
    for _ in range(p.relax_iters):
        clr, wp = clearance_detail(P, wall_xy, fp)
        need = np.clip(p.relax_target - clr, 0.0, p.relax_step)
        need[~np.isfinite(need)] = 0.0
        if need.max() < 1e-4:
            break
        nrm = np.column_stack([-np.sin(P[:, 2]), np.cos(P[:, 2])])
        side = np.sign(np.einsum('ij,ij->i', P[:, :2] - np.nan_to_num(wp), nrm))
        disp = (need * side)[:, None] * nrm
        disp[0] = 0.0
        disp = gaussian_filter1d(disp, sig, axis=0, mode='nearest') * 2.0
        disp[0] = 0.0
        new = P[:, :2] + disp
        j = np.round((new[:, 0] - origin[0]) / res - 0.5).astype(int)
        i = np.round((new[:, 1] - origin[1]) / res - 0.5).astype(int)
        inside = (i >= 0) & (i < region.shape[0]) & (j >= 0) & (j < region.shape[1])
        inside[inside] = region[i[inside], j[inside]]
        P[inside, :2] = new[inside]
        P = with_yaw(P[:, :2])
        P[0, 2] = yaw0
    return P
