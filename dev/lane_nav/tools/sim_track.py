#!/usr/bin/env python3
"""폐루프 시뮬레이션 (명세 11.3, ROS 없음).

합성 트랙(test/track_fixture.py)에서 START → 노란 선까지 코어(lane_grid, center_path, finish)로 주행한다.
  - 관측: 실제 자세에서 카메라 시야(영상 안, ROI, d_min~d_max) 안의 테이프 점만 픽셀로 투영 → 식 (1) 로 되돌림
          → 점 노이즈 → "로봇이 믿는 자세(odom)"로 odom 좌표에 넣음 (odom 오차가 벽 위치 오차로 들어감)
  - 제어: Nav2 RPP 를 흉내 낸 pure pursuit (lookahead 고정, 제자리 회전 없음, 임시 목표에서는 감속 없음)
  - 구동: 명령 지연 → luco drive_guard 최소 속도 보정(빠른 바퀴 ≥ 1.5 rad/s, 같은 곡률) → 가감속 제한
          → (선택) 바퀴 문턱: 0.5 rad/s 미만 바퀴는 안 돎 → 스키드 스티어 실효 바퀴 간격 0.735 m
  - 기록: 실제 테이프(안쪽 가장자리)와 로봇 외형 사이 최소 여유. 궤적과 외형을 그림으로 저장

사용 예 (워크스페이스 아무 곳에서나):
  python3 src/dev/lane_nav/tools/sim_track.py                       # 노이즈 없이 1회 (바퀴 외형, pan 켬)
  python3 src/dev/lane_nav/tools/sim_track.py --noise --runs 20     # 노이즈 20회
  python3 src/dev/lane_nav/tools/sim_track.py --full-map            # 트랙 전체를 알 때의 중심선 여유만
  python3 src/dev/lane_nav/tools/sim_track.py --pitch 45 --width 640 --hfov 55   # 지금 카메라 설정
  python3 src/dev/lane_nav/tools/sim_track.py --footprint 0.37 0.31 0.46 --pan off  # 몸체 외형, pan 고정
"""
import argparse
from collections import deque
from dataclasses import dataclass
import math
import os
import sys
import time

import numpy as np  # noqa: I100

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, '..', '..', '..', 'lane_nav')  # 실제 패키지 위치
sys.path.insert(0, PKG)
sys.path.insert(0, os.path.join(PKG, 'test'))

from lane_nav.core import center_path, detect, finish, footprint, ground  # noqa: E402, I100
from lane_nav.core.lane_grid import GridParams, LaneGrid  # noqa: E402
import track_fixture as trk  # noqa: E402


@dataclass
class SimConfig:
    # 카메라 (luco 헤드 D435: base_front 기준 x 0.305, y 0.008, 바닥에서 0.28 m)
    width: int = 848
    height: int = 480
    hfov: float = 69.0
    cam_x: float = 0.305
    cam_y: float = 0.008
    cam_z: float = 0.28
    pitch: float = 45.0             # 지금 장착 각도 유지 (2026-12-15 결정, 해상도만 848x480 으로)
    roi_top_ratio: float = 0.0
    d_min: float = 0.3
    d_max: float = 2.0
    # 로봇
    front: float = 0.292            # 바퀴 외형 (footprint.Footprint 기본값과 같음)
    rear: float = 0.292
    robot_w: float = 0.424
    wheel_r: float = 0.115
    sep_eff: float = 0.35 * 2.1     # diff_drive_controller wheel_separation × multiplier
    min_drive_wheel: float = 1.5    # drive_guard: 0 이 아닌 명령은 빠른 바퀴를 이 속도까지 올림
    wheel_deadband: float = 0.5     # 이 rad/s 미만 바퀴는 안 돎 (calibrate_drive 실측)
    use_deadband: bool = True
    accel_v: float = 1.0
    accel_w: float = 1.0
    # 제어 (RPP 흉내)
    v_des: float = 0.20
    lookahead: float = 0.35
    w_max: float = 1.2
    approach_dist: float = 0.4
    approach_v_min: float = 0.12
    goal_tol: float = 0.05
    # 주기
    dt: float = 0.01
    grid_dt: float = 0.1
    path_dt: float = 0.2
    ctrl_dt: float = 0.05
    # 노이즈
    noise: bool = False
    pt_sigma: float = 0.005
    odom_scale: float = 0.02        # 거리 2%
    odom_rot: float = 0.02          # 회전 2%
    delay: float = 0.15
    # 기타
    start_side_y: float = 0.31
    start_rear_gap: float = 0.05
    start_side_front: float = 0.6
    min_path_len: float = 0.4
    short_path_time: float = 1.0
    leak_frames: int = 5
    timeout: float = 200.0
    keep_dist: float = 2.5
    # 카메라 요(pan): 'off' 고정 / 'goal' 경로 목표점 쪽으로 돌림
    pan_mode: str = 'goal'
    pan_x: float = 0.268            # pan 회전축 (base_front x, URDF camera_pan_joint)
    pan_max: float = 50.0           # deg
    pan_rate: float = 60.0          # deg/s
    pan_look: float = 1.0           # 경로를 따라 이 거리(m) 앞 점을 봄 (경로가 짧으면 끝점)


class World:
    def __init__(self, cfg: SimConfig):
        self.white = trk.tape_points(trk.white_lines(), 0.006)
        self.yellow = trk.tape_points([trk.YELLOW], 0.006)
        # 여유 계산용: 테이프 중심선 점 (여유 = 외형까지 거리 − 테이프 반폭)
        lines = trk.white_lines() + [trk.YELLOW]
        self.truth = np.vstack([trk.sample_polyline(pl, 0.004) for pl in lines])


class Camera:
    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        fx = (cfg.width / 2.0) / math.tan(math.radians(cfg.hfov / 2.0))
        self.K = ground.intrinsics(cfg.width, cfg.height, fx)
        self.v_min = cfg.roi_top_ratio * cfg.height
        self.pan = 0.0
        self.set_pan(0.0)

    def set_pan(self, pan):
        """카메라 요(pan) 관절 각도 (rad, 왼쪽 +). 회전축은 base_front x = pan_x, 카메라는 축에서 앞으로 arm."""
        c = self.cfg
        self.pan = pan
        arm = c.cam_x - c.pan_x
        x = c.pan_x + arm * math.cos(pan)
        y = c.cam_y + arm * math.sin(pan)
        self.R, self.t = ground.camera_pose(x, y, c.cam_z, c.pitch, yaw_deg=math.degrees(pan))

    def observe(self, pts_odom, true_pose):
        """실제 자세에서 보이는 점 → 픽셀(정수) → 식 (1) 로 되돌린 base 좌표 점 (N, 2)."""
        c = self.cfg
        pb = ground.se2_inverse_apply(*true_pose, pts_odom)
        near = np.hypot(pb[:, 0], pb[:, 1]) < c.d_max + 0.5
        pb = np.column_stack([pb[near], np.zeros(near.sum())])
        u, v, front, _ = ground.floor_to_pixel(pb, self.K, self.R, self.t)
        ok = front & (u >= 0) & (u <= c.width - 1) & (v >= self.v_min) & (v <= c.height - 1)
        r = np.hypot(pb[:, 0], pb[:, 1])
        ok &= (r >= c.d_min) & (r <= c.d_max)
        uv = np.unique(np.round(np.column_stack([u[ok], v[ok]])).astype(int), axis=0)   # 한 픽셀 한 점
        if len(uv) == 0:
            return np.zeros((0, 2))
        back, good = ground.project_to_floor(uv[:, 0], uv[:, 1], self.K, self.R, self.t, 0.0)
        return back[good, :2]

    def visible(self, grid: LaneGrid, est_pose):
        c = self.cfg
        cc = grid.cell_centers().reshape(-1, 2)
        pb = ground.se2_inverse_apply(*est_pose, cc)
        pb = np.column_stack([pb, np.zeros(len(pb))])
        vis = ground.visible_floor(pb, self.K, self.R, self.t, c.width, c.height, c.d_min, c.d_max,
                                   margin=10, v_min=self.v_min)
        return vis.reshape(grid.n, grid.n)


def drive_model(cfg: SimConfig, v, w):
    """drive_guard 최소 속도 보정 + 바퀴 문턱 → 실제 (v, w)."""
    h = cfg.sep_eff / 2.0
    wl, wr = (v - w * h) / cfg.wheel_r, (v + w * h) / cfg.wheel_r
    m = max(abs(wl), abs(wr))
    if cfg.min_drive_wheel > 0 and 1e-6 < m < cfg.min_drive_wheel:
        s = cfg.min_drive_wheel / m
        wl, wr = wl * s, wr * s
    if cfg.use_deadband:
        wl = wl if abs(wl) >= cfg.wheel_deadband else 0.0
        wr = wr if abs(wr) >= cfg.wheel_deadband else 0.0
    return cfg.wheel_r * (wl + wr) / 2.0, cfg.wheel_r * (wr - wl) / cfg.sep_eff


def pure_pursuit(cfg: SimConfig, path, pose, finishing):
    """RPP 흉내: 경로에서 로봇 가까운 점 이후 lookahead 거리의 점(carrot)으로 곡률 κ = 2y/L²."""
    if path is None or len(path) < 2:
        return 0.0, 0.0, True
    xy = path[:, :2]
    d = np.hypot(xy[:, 0] - pose[0], xy[:, 1] - pose[1])
    k0 = int(np.argmin(d))
    rest = xy[k0:]
    seg = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(rest, axis=0).T))])
    remain = seg[-1] + d[k0]
    if finishing and np.hypot(*(xy[-1] - pose[:2])) < cfg.goal_tol:
        return 0.0, 0.0, True
    far = np.nonzero(np.hypot(rest[:, 0] - pose[0], rest[:, 1] - pose[1]) >= cfg.lookahead)[0]
    carrot = rest[far[0]] if len(far) else rest[-1]
    c, s = math.cos(pose[2]), math.sin(pose[2])
    dx, dy = carrot[0] - pose[0], carrot[1] - pose[1]
    xb, yb = c * dx + s * dy, -s * dx + c * dy
    L2 = xb * xb + yb * yb
    if L2 < 1e-6:
        return 0.0, 0.0, finishing
    kappa = 2.0 * yb / L2
    v = cfg.v_des
    if finishing and remain < cfg.approach_dist:
        v = max(cfg.approach_v_min, cfg.v_des * remain / cfg.approach_dist)
    if xb < 0:                      # carrot 이 뒤에 있으면 (후진 금지) 정지
        return 0.0, 0.0, False
    w = float(np.clip(v * kappa, -cfg.w_max, cfg.w_max))
    if abs(v * kappa) > cfg.w_max:
        v = cfg.w_max / abs(kappa)
    return v, w, False


def approach(cur, target, step):
    return target if abs(target - cur) <= step else cur + math.copysign(step, target - cur)


def run(cfg: SimConfig, seed=0, keep_trace=True):
    rng = np.random.default_rng(seed)
    world = World(cfg)
    cam = Camera(cfg)
    fp = footprint.Footprint(cfg.front, cfg.rear, cfg.robot_w)
    gp = GridParams(keep_dist=cfg.keep_dist)
    grid = LaneGrid(gp)
    pp = center_path.PathParams(footprint=fp, fill_front=cfg.start_side_front)
    dp = detect.DetectParams()
    fd = finish.FinishDetector()

    true = np.array(trk.START, dtype=float)
    est = true.copy()
    e_s = rng.uniform(-cfg.odom_scale, cfg.odom_scale) if cfg.noise else 0.0
    e_r = rng.uniform(-cfg.odom_rot, cfg.odom_rot) if cfg.noise else 0.0
    delay_n = int(round(cfg.delay / cfg.dt)) if cfg.noise else 0
    cmd_q = deque([(0.0, 0.0)] * (delay_n + 1))

    # 7.4 출발 가상 벽 (base → odom)
    xr = -(fp.rear + cfg.start_rear_gap)
    sy, sf = cfg.start_side_y, cfg.start_side_front
    segs_b = [(xr, -sy, xr, sy), (xr, sy, sf, sy), (xr, -sy, sf, -sy)]
    grid.recenter(est[0], est[1])
    segs = []
    for x0, y0, x1, y1 in segs_b:
        a = ground.se2_apply(*est, [[x0, y0]])[0]
        b = ground.se2_apply(*est, [[x1, y1]])[0]
        segs.append((a[0], a[1], b[0], b[1]))
    grid.add_segments(segs)

    t = 0.0
    path = None
    state = 'RUN'
    reason = ''
    leak_n = 0
    short_t = 0.0
    v_out = w_out = 0.0
    v_cmd = w_cmd = 0.0
    trace, clears, plans = [], [], []
    min_clear, min_where = math.inf, None
    path_ms = []
    next_grid = next_path = next_ctrl = 0.0
    stuck_ref = None
    while t < cfg.timeout:
        if t >= next_grid - 1e-9:
            next_grid += cfg.grid_dt
            if cfg.pan_mode == 'goal':
                target = 0.0
                if path is not None and len(path) > 1:
                    seg = np.hypot(*np.diff(path[:, :2], axis=0).T)
                    sp = np.concatenate([[0.0], np.cumsum(seg)])
                    look = path[min(np.searchsorted(sp, cfg.pan_look), len(path) - 1), :2]
                    lb = ground.se2_inverse_apply(*est, [look])[0]
                    target = math.atan2(lb[1], lb[0] - cfg.pan_x)
                pmax = math.radians(cfg.pan_max)
                target = float(np.clip(target, -pmax, pmax))
                cam.set_pan(approach(cam.pan, target, math.radians(cfg.pan_rate) * cfg.grid_dt))
            obs = cam.observe(world.white, true)
            if len(obs):
                obs = obs[detect.width_filter(obs, dp)]
            if cfg.noise and len(obs):
                obs = obs + rng.normal(0, cfg.pt_sigma, obs.shape)
            hits = ground.se2_apply(*est, obs) if len(obs) else np.zeros((0, 2))
            yob = cam.observe(world.yellow, true)
            if cfg.noise and len(yob):
                yob = yob + rng.normal(0, cfg.pt_sigma, yob.shape)
            yod = ground.se2_apply(*est, yob) if len(yob) else np.zeros((0, 2))
            grid.recenter(est[0], est[1])
            grid.update(hits, cam.visible(grid, est))
            pyaw = path[min(len(path) - 1, 5), 2] if path is not None and len(path) else est[2]
            if fd.update(yod, pyaw) and state == 'RUN':
                state = 'FINISH'
        if t >= next_path - 1e-9 and state in ('RUN', 'FINISH'):
            next_path += cfg.path_dt
            stop = fd.stop_line(est[:2], fp.front, 0.05) if state == 'FINISH' else None
            t0 = time.perf_counter()
            r = center_path.plan(grid.walls(), grid.known, grid.origin, grid.res, tuple(est), pp,
                                 stop_line=stop)
            path_ms.append((time.perf_counter() - t0) * 1000)
            if r.ok:
                leak_n = 0
                path = r.path
                if keep_trace and len(plans) < 2000:
                    plans.append(path.copy())
            elif r.leak:
                leak_n += 1
                if leak_n >= cfg.leak_frames:
                    state, reason = 'STOP', f'leak (maxD {r.max_d:.2f})'
            elif r.reason == 'at_stop_line':
                state = 'DONE'
            if state == 'RUN':
                plen = r.length if r.ok else 0.0
                short_t = short_t + cfg.path_dt if plen < cfg.min_path_len else 0.0
                if short_t >= cfg.short_path_time:
                    state, reason = 'STOP', f'short_path ({plen:.2f} m)'
        if t >= next_ctrl - 1e-9:
            next_ctrl += cfg.ctrl_dt
            if state in ('RUN', 'FINISH'):
                v_cmd, w_cmd, arrived = pure_pursuit(cfg, path, est, state == 'FINISH')
                if arrived and state == 'FINISH':
                    state = 'DONE'
            else:
                v_cmd = w_cmd = 0.0
        if state in ('DONE', 'STOP') and abs(v_out) < 1e-6 and abs(w_out) < 1e-6:
            break
        # 3초 동안 거의 안 움직이면 STOP(stuck) (실제로는 RPP 충돌 검사 → FollowPath 실패)
        if state in ('RUN', 'FINISH'):
            if stuck_ref is None or np.hypot(*(true[:2] - stuck_ref[1])) > 0.03:
                stuck_ref = (t, true[:2].copy())
            elif t - stuck_ref[0] > 3.0:
                state, reason = 'STOP', 'stuck'

        # 구동: 지연 → 가감속 → drive_guard / 바퀴 문턱
        cmd_q.append((v_cmd, w_cmd))
        vd, wd = cmd_q.popleft()
        v_out = approach(v_out, vd, cfg.accel_v * cfg.dt)
        w_out = approach(w_out, wd, cfg.accel_w * cfg.dt)
        if abs(v_out) < 1e-6 and abs(w_out) < 1e-6:
            va = wa = 0.0
        else:
            va, wa = drive_model(cfg, v_out, w_out)
        # 실제 자세 / odom (거리·회전 비율 오차)
        true[2] += wa * cfg.dt
        true[0] += va * math.cos(true[2]) * cfg.dt
        true[1] += va * math.sin(true[2]) * cfg.dt
        ve, we = va * (1 + e_s), wa * (1 + e_r)
        est[2] += we * cfg.dt
        est[0] += ve * math.cos(est[2]) * cfg.dt
        est[1] += ve * math.sin(est[2]) * cfg.dt
        grid.advance(abs(ve) * cfg.dt, we * cfg.dt)

        if int(round(t / cfg.dt)) % 5 == 0:
            cl = footprint.clearance([true], world.truth, fp)[0] - trk.TAPE_W / 2
            clears.append((t, cl))
            if cl < min_clear:
                min_clear, min_where = cl, true.copy()
            if keep_trace:
                trace.append((t, *true, *est, va, wa, v_cmd, w_cmd))
        t += cfg.dt

    if state not in ('DONE', 'STOP'):
        state, reason = 'TIMEOUT', ''
    # 끝 위치: 앞끝과 노란 선(테이프 가까운 가장자리) 사이
    ya, yb = trk.YELLOW
    yd = (yb - ya) / np.linalg.norm(yb - ya)
    yn = np.array([-yd[1], yd[0]])
    tip = ground.se2_apply(*true, [[fp.front, 0.0]])[0]
    to_yellow = abs((tip - ya) @ yn)
    same_side = (true[:2] - ya) @ yn * ((tip - ya) @ yn) > 0     # 앞끝이 아직 선을 안 넘음
    to_yellow = to_yellow - trk.TAPE_W / 2 if same_side else -to_yellow
    return {
        'seed': seed, 'state': state, 'reason': reason, 'time': t, 'min_clear': min_clear,
        'min_where': min_where, 'tip_to_yellow': to_yellow, 'e_s': e_s, 'e_r': e_r,
        'path_ms': (float(np.mean(path_ms)), float(np.max(path_ms))) if path_ms else (0, 0),
        'trace': np.array(trace), 'clears': np.array(clears), 'plans': plans, 'grid': grid,
        'fp': fp, 'final_true': true.copy(), 'final_est': est.copy(),
    }


def full_map(cfg: SimConfig):
    """트랙 전체를 아는 상태의 중심선과 최소 여유 (보이는 부분만 쓰는 방식과 비교용)."""
    fp = footprint.Footprint(cfg.front, cfg.rear, cfg.robot_w)
    g = LaneGrid(GridParams(size=5.0, keep_dist=1e9))
    g.recenter(1.66, 2.2)
    pts = trk.tape_points(trk.white_lines() + [trk.YELLOW], 0.008)
    allv = np.ones((g.n, g.n), bool)
    for _ in range(3):
        g.update(pts, allv)
    pp = center_path.PathParams(footprint=fp, fill_front=cfg.start_side_front, leak_dist=0.6)
    r = center_path.plan(g.walls(), g.known, g.origin, g.res, trk.START, pp)
    if not r.ok:
        return r, None
    truth = np.vstack([trk.sample_polyline(pl, 0.004) for pl in trk.white_lines() + [trk.YELLOW]])
    cl = footprint.clearance(r.path, truth, fp) - trk.TAPE_W / 2
    # 경로 맨 끝 0.3 m 는 빼고 본다: 노란 선 앞 목표 칸이 옆으로 치우쳐 생기는 꺾임 (실제로는 정지 평면에서 자름)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(r.path[:, :2], axis=0).T))])
    cl[s > s[-1] - 0.3] = np.inf
    return r, cl


def plot_run(res, out_png, title=''):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    fig, ax = plt.subplots(1, 2, figsize=(15, 7.5), gridspec_kw={'width_ratios': [1.25, 1]})
    a = ax[0]
    for pl in trk.white_lines():
        a.plot(pl[:, 0], pl[:, 1], '-', color='0.3', lw=2.5, solid_capstyle='butt')
    a.plot(trk.YELLOW[:, 0], trk.YELLOW[:, 1], '-', color='gold', lw=3)
    tr = res['trace']
    fp = res['fp']
    if len(tr):
        cl = res['clears']
        for k in range(0, len(tr), 10):
            c = cl[min(k, len(cl) - 1), 1]
            col = 'tab:red' if c < 0 else ('tab:orange' if c < 0.02 else 'tab:blue')
            a.add_patch(Polygon(fp.corners(*tr[k, 1:4]), closed=True, fill=False, ec=col, lw=0.5,
                                alpha=0.5))
        a.plot(tr[:, 1], tr[:, 2], '-', color='tab:green', lw=1.2, label='실제 궤적')
        a.plot(tr[:, 4], tr[:, 5], ':', color='tab:purple', lw=1.0, label='odom 추정')
    if res['min_where'] is not None:
        a.add_patch(Polygon(fp.corners(*res['min_where']), closed=True, fill=False, ec='red', lw=2,
                            label=f"최소 여유 {res['min_clear'] * 100:.1f} cm"))
    a.set_aspect('equal')
    a.legend(loc='upper right', fontsize=8)
    a.set_title(title or f"{res['state']} {res['reason']}")
    a.grid(alpha=0.3)
    b = ax[1]
    if len(res['clears']):
        b.plot(res['clears'][:, 0], res['clears'][:, 1] * 100, '-')
        b.axhline(0, color='r', lw=1)
        b.axhline(2, color='orange', lw=1, ls='--')
    b.set_xlabel('시간 (s)')
    b.set_ylabel('외형 ↔ 테이프 여유 (cm)')
    b.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def plot_full(r, cl, cfg, out_png):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    fp = footprint.Footprint(cfg.front, cfg.rear, cfg.robot_w)
    fig, a = plt.subplots(figsize=(8, 8))
    for pl in trk.white_lines():
        a.plot(pl[:, 0], pl[:, 1], '-', color='0.3', lw=2.5)
    a.plot(trk.YELLOW[:, 0], trk.YELLOW[:, 1], '-', color='gold', lw=3)
    a.plot(r.path[:, 0], r.path[:, 1], 'g-')
    for k in range(0, len(r.path), 3):
        col = 'tab:red' if cl[k] < 0 else ('tab:orange' if cl[k] < 0.02 else 'tab:blue')
        a.add_patch(Polygon(fp.corners(*r.path[k]), closed=True, fill=False, ec=col, lw=0.6,
                            alpha=0.6))
    k = int(np.argmin(cl))
    a.add_patch(Polygon(fp.corners(*r.path[k]), closed=True, fill=False, ec='red', lw=2))
    a.set_aspect('equal')
    a.set_title(f'전체 지도 중심선: 외형 {fp.length:.2f}×{fp.width:.2f} m, 최소 여유 {cl.min() * 100:.1f} cm')
    a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def setup_font():
    import matplotlib
    from matplotlib import font_manager
    for name in ('NanumGothic', 'Noto Sans CJK KR', 'Noto Sans KR', 'UnDotum'):
        if any(name in f.name for f in font_manager.fontManager.ttflist):
            matplotlib.rcParams['font.family'] = name
            break
    matplotlib.rcParams['axes.unicode_minus'] = False


def main():
    ap = argparse.ArgumentParser(description='lane_nav 폐루프 시뮬레이션 (ROS 없음)')
    ap.add_argument('--runs', type=int, default=1)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--noise', action='store_true', help='점 노이즈 0.5cm, odom 2%%, 명령 지연 0.15s')
    ap.add_argument('--no-deadband', action='store_true', help='바퀴 문턱(0.5 rad/s) 모델 끄기')
    ap.add_argument('--pitch', type=float, default=45.0)
    ap.add_argument('--width', type=int, default=848)
    ap.add_argument('--height', type=int, default=480)
    ap.add_argument('--hfov', type=float, default=69.0)
    ap.add_argument('--speed', type=float, default=0.20)
    ap.add_argument('--lookahead', type=float, default=0.35)
    ap.add_argument('--footprint', type=float, nargs=3, metavar=('FRONT', 'REAR', 'WIDTH'),
                    default=(0.292, 0.292, 0.424),
                    help='기본 = 바퀴 외형. 몸체(접은 팔 포함)는 0.37 0.31 0.46')
    ap.add_argument('--keep-dist', type=float, default=2.5)
    ap.add_argument('--pan', choices=['off', 'goal'], default='goal',
                    help='카메라 요(pan): goal = 경로 목표점 쪽으로 돌림 (기본), off = 고정')
    ap.add_argument('--pan-max', type=float, default=50.0)
    ap.add_argument('--full-map', action='store_true', help='트랙 전체를 알 때의 중심선 여유만 계산')
    ap.add_argument('--out', default=os.path.expanduser('~/ros2_lucoCV/lane_sim_out'))
    ap.add_argument('--tag', default='')
    a = ap.parse_args()

    cfg = SimConfig(width=a.width, height=a.height, hfov=a.hfov, pitch=a.pitch, noise=a.noise,
                    use_deadband=not a.no_deadband, v_des=a.speed, lookahead=a.lookahead,
                    front=a.footprint[0], rear=a.footprint[1], robot_w=a.footprint[2],
                    keep_dist=a.keep_dist, pan_mode=a.pan, pan_max=a.pan_max)
    os.makedirs(a.out, exist_ok=True)
    setup_font()
    tag = a.tag or (f'p{a.pitch:g}_w{a.width}_fp{cfg.front + cfg.rear:.2f}x{cfg.robot_w:.2f}'
                    + ('_nopan' if a.pan == 'off' else ''))

    if a.full_map:
        r, cl = full_map(cfg)
        if cl is None:
            print('전체 지도 경로 실패:', r.reason)
            return 1
        k = int(np.argmin(cl))
        print(f'[전체 지도] 외형 {cfg.front + cfg.rear:.2f}×{cfg.robot_w:.2f}  경로 {r.length:.2f} m  '
              f'최소 여유 {cl.min() * 100:.1f} cm @ ({r.path[k, 0]:.2f}, {r.path[k, 1]:.2f})')
        png = os.path.join(a.out, f'full_{tag}.png')
        plot_full(r, cl, cfg, png)
        print('그림:', png)
        return 0

    results = []
    for k in range(a.runs):
        res = run(cfg, seed=a.seed + k, keep_trace=True)
        results.append(res)
        print(f"run {k:2d} seed {res['seed']:3d}: {res['state']:7s} {res['reason']:22s} "
              f"t {res['time']:5.1f}s  최소 여유 {res['min_clear'] * 100:5.1f} cm  "
              f"노란선까지 {res['tip_to_yellow'] * 100:5.1f} cm  odom 오차 s{res['e_s'] * 100:+.1f}% "
              f"r{res['e_r'] * 100:+.1f}%  경로계산 평균 {res['path_ms'][0]:.0f}"
              f" / 최대 {res['path_ms'][1]:.0f} ms")
    worst = min(results, key=lambda r: (r['state'] == 'DONE', r['min_clear']))
    png = os.path.join(a.out, f"run_{tag}{'_noise' if a.noise else ''}.png")
    plot_run(worst, png, f"{tag}{' noise' if a.noise else ''} seed {worst['seed']}: "
                         f"{worst['state']} {worst['reason']}")
    ok = sum(r['state'] == 'DONE' and r['min_clear'] > 0 for r in results)
    print(f'성공(노란 선 도착 + 선 안 밟음) {ok}/{len(results)},  최악 여유 '
          f"{min(r['min_clear'] for r in results) * 100:.1f} cm")
    print('그림:', png)
    return 0


if __name__ == '__main__':
    sys.exit(main())
