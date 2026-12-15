"""코어 단위 테스트 (명세 11.2). ROS 없이 python3 -m pytest src/lane_nav/test/test_core.py 로 실행."""
import math
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from lane_nav.core import center_path, detect, finish, footprint, ground  # noqa: E402, I100
from lane_nav.core.lane_grid import GridParams, LaneGrid  # noqa: E402
import track_fixture as trk  # noqa: E402

W, H = 848, 480
K = ground.intrinsics(W, H, 615.0)
R_BC, T_BC = ground.camera_pose(0.305, 0.008, 0.28, pitch_deg=45.0)


def visible_cells(grid, pose):
    """시험용: 지금 자세에서 보이는 칸 (깊이 검사 없음)."""
    cc = grid.cell_centers().reshape(-1, 2)
    pb = ground.se2_inverse_apply(*pose, cc)
    pb = np.column_stack([pb, np.zeros(len(pb))])
    return ground.visible_floor(pb, K, R_BC, T_BC, W, H, 0.3, 2.0).reshape(grid.n, grid.n)


# ---------- 1. 투영 ----------
def test_projection_roundtrip():
    rng = np.random.default_rng(0)
    pts = np.column_stack([rng.uniform(0.5, 1.6, 500), rng.uniform(-0.5, 0.5, 500), np.zeros(500)])
    u, v, front, _ = ground.floor_to_pixel(pts, K, R_BC, T_BC)
    assert front.all()
    back, ok = ground.project_to_floor(u, v, K, R_BC, T_BC, 0.0)
    assert ok.all()
    assert np.abs(back - pts).max() < 1e-3


def test_projection_with_distortion():
    dist = np.array([0.05, -0.02, 0.001, 0.0005, 0.0])
    pts = np.array([[0.8, 0.2, 0.0], [1.2, -0.3, 0.0]])
    pc = (pts - T_BC) @ R_BC
    img, _ = cv2.projectPoints(pc, np.zeros(3), np.zeros(3), K, dist)
    img = img.reshape(-1, 2)
    back, ok = ground.project_to_floor(img[:, 0], img[:, 1], K, R_BC, T_BC, 0.0, dist=dist)
    assert ok.all() and np.abs(back - pts).max() < 1e-3


def test_height_check_rejects_object():
    floor = np.array([[1.0, 0.0, 0.0]])
    box_top = np.array([[1.0, 0.0, 0.15]])          # 바닥 위 15cm 물체
    for p, expect in ((floor, True), (box_top, False)):
        u, v, _, z = ground.floor_to_pixel(p, K, R_BC, T_BC)
        assert ground.height_keep(u, v, z, K, R_BC, T_BC)[0] == expect
    u, v, _, _ = ground.floor_to_pixel(box_top, K, R_BC, T_BC)
    assert ground.height_keep(u, v, [0.0], K, R_BC, T_BC)[0]     # 깊이 없음 → 버리지 않음


def test_fit_floor_plane_pitch():
    rng = np.random.default_rng(1)
    pts = np.column_stack([rng.uniform(0.5, 1.5, 300), rng.uniform(-0.4, 0.4, 300), np.zeros(300)])
    pc = (pts - T_BC) @ R_BC
    r = ground.fit_floor_plane(pc)
    assert abs(r['pitch_deg'] - 45.0) < 0.1
    assert abs(r['height'] - 0.28) < 1e-3


# ---------- 검출 모양 필터 ----------
def test_width_filter():
    p = detect.DetectParams()
    yy = np.arange(0, 0.6, 0.005)
    tape = np.array([[x, y] for y in yy for x in np.arange(0, 0.024, 0.005)])
    blob = np.array([[x, y] for y in np.arange(0, 0.3, 0.005) for x in np.arange(0.5, 0.7, 0.005)])
    keep = detect.width_filter(np.vstack([tape, blob]), p)
    assert keep[:len(tape)].all()
    assert not keep[len(tape):].any()


# ---------- 2. 점수 ----------
def test_score_visible_clears_blind_stays():
    g = LaneGrid(GridParams())
    pose = (0.0, 0.0, 0.0)
    vis = visible_cells(g, pose)
    seen_wall = np.array([[0.7, y] for y in np.arange(-0.1, 0.1, 0.01)])  # 45°: 0.43~0.93 m 보임
    for _ in range(5):
        g.update(seen_wall, vis)
    blind = [(-0.5, 0.0, -0.5, 0.0)]       # 로봇 뒤 (사각지대)
    g.add_segments([(-0.5, -0.3, -0.5, 0.3)])
    assert g.walls(False)[g.to_ij([[0.7, 0.0]])[0][0], g.to_ij([[0.7, 0.0]])[1][0]]
    for _ in range(1000):                   # 벽이 사라짐 + 멈춘 채로 1000 프레임
        g.update(np.zeros((0, 2)), vis)
    i, j, _ = g.to_ij([[0.7, 0.0], [-0.5, 0.0]])
    w = g.walls(False)
    assert not w[i[0], j[0]], '보이는 곳의 벽은 지워져야 함'
    assert w[i[1], j[1]], '사각지대 벽은 멈춰 있으면 남아야 함'
    del blind


# ---------- 3. 이동 거리로 삭제 ----------
def test_distance_forget():
    g = LaneGrid(GridParams(keep_dist=1.5))
    g.add_segments([(-0.5, -0.3, -0.5, 0.3)])
    none = np.zeros((g.n, g.n), bool)
    g.advance(1.4)
    g.update(np.zeros((0, 2)), none)
    i, j, _ = g.to_ij([[-0.5, 0.0]])
    assert g.walls(False)[i[0], j[0]]
    g.advance(0.2)
    g.update(np.zeros((0, 2)), none)
    assert not g.walls(False)[i[0], j[0]]


# ---------- 4. 격자 이동 ----------
def test_grid_shift_keeps_odom_position():
    g = LaneGrid(GridParams(keep_dist=100.0))
    g.add_segments([(0.4, -0.5, 0.4, 0.5)])
    before = g.wall_points(False)
    for x in list(np.linspace(0, 1.0, 37)) + list(np.linspace(1.0, -0.3, 41)):
        g.recenter(x, 0.37 * x)
    after = g.wall_points(False)
    a = {tuple(np.round(p, 4)) for p in before}
    b = {tuple(np.round(p, 4)) for p in after}
    assert a == b


# ---------- 5. 채우기 ----------
def full_track_grid(hole=None):
    """트랙 전체를 아는 격자 (START 중심). hole=(x0, x1) 이면 그 x 범위의 B 경계 아래쪽 직선을 지움."""
    g = LaneGrid(GridParams(keep_dist=100.0))
    g.recenter(*trk.START[:2])
    pts = trk.tape_points(trk.white_lines(), 0.01)
    if hole is not None:
        x0, x1 = hole
        cut = (pts[:, 0] > x0) & (pts[:, 0] < x1) & (np.abs(pts[:, 1] - 2.85) < 0.05)
        pts = pts[~cut]
    allv = np.ones((g.n, g.n), bool)
    for _ in range(3):
        g.update(pts, allv)
    return g


def inside_lane(xy):
    poly = trk.lane_polygon().astype(np.float32).reshape(-1, 1, 2)
    return np.array([cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0 for x, y in xy])


def test_fill_stays_in_own_lane():
    g = full_track_grid()
    r = center_path.plan(g.walls(), g.known, g.origin, g.res, trk.START)
    assert r.ok, r.reason
    other = [(0.40, 2.15)]          # 접힌 트랙의 아래쪽 차로 (직선 거리로는 가까움)
    i, j, _ = g.to_ij(other)
    assert not r.region[i[0], j[0]]
    assert inside_lane(r.path[:, :2]).all()
    assert r.min_clear > 0
    body = center_path.PathParams(footprint=footprint.BODY_FOOTPRINT)
    assert center_path.plan(g.walls(), g.known, g.origin, g.res, trk.START, body).ok


def test_fill_hole_leaks_or_stays_inside():
    g = full_track_grid(hole=(0.30, 0.50))
    r = center_path.plan(g.walls(), g.known, g.origin, g.res, trk.START)
    assert (not r.ok and r.leak) or inside_lane(r.path[:, :2]).all()


# ---------- 외형 / 노란 선 ----------
def test_clearance_rect():
    fp = footprint.Footprint(front=0.37, rear=0.31, width=0.46)
    walls = np.array([[0.0, 0.33], [0.47, 0.0]])
    c = footprint.clearance([[0.0, 0.0, 0.0]], walls, fp)
    assert abs(c[0] - 0.10) < 1e-9
    c = footprint.clearance([[0.0, 0.0, math.pi / 2]], walls, fp)
    assert abs(c[0] - (0.33 - 0.37)) < 1e-9        # 앞끝(0.37)이 벽(0.33)을 넘어 안쪽 → 음수


def test_finish_detector():
    fd = finish.FinishDetector()
    line = np.column_stack([np.linspace(-0.3, 0.3, 60), np.full(60, 1.0)])
    results = [fd.update(line, math.pi / 2) for _ in range(5)]
    assert results == [False] * 4 + [True]
    pt, nv = fd.stop_line((0.0, 0.0), 0.37, 0.05)
    assert abs(pt[1] - (1.0 - 0.42)) < 1e-6 and nv[1] > 0
    fd2 = finish.FinishDetector()
    along = np.column_stack([np.full(60, 0.0), np.linspace(0.5, 1.1, 60)])     # 진행 방향과 평행 → 아님
    assert not any(fd2.update(along, math.pi / 2) for _ in range(10))


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
