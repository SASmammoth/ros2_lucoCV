"""명세 11.2 단위 테스트. 상자 치수는 시험용 값 (실제 치수 아님)."""
import numpy as np
import pytest
from box_pose.box_fit import (BoxSpec, FitParams, corners, fit_box, huber_weights,
                              levenberg_marquardt, residuals, sdf_model)
from box_pose.symmetry import combine, normalize
from synth_cloud import cloud, FLOOR_Z, head_camera, look_at

CLOSED = BoxSpec('closed', 0.12, 0.09, 0.08)
SQUARE = BoxSpec('square', 0.10, 0.10, 0.10)
OPEN = BoxSpec('open', 0.20, 0.14, 0.08, open=True)
PARAMS = FitParams(floor_z=FLOOR_Z)
BETA = np.array([-0.55, 0.03, np.deg2rad(25)])
T = head_camera()


def error(beta, truth, order=2):
    return (np.linalg.norm(beta[:2] - truth[:2]),
            abs(np.rad2deg(normalize(beta[2] - truth[2], order))))


@pytest.mark.parametrize('q, expected', [
    ([0.06, 0, 0], 0.0), ([0.07, 0, 0], 0.01), ([0.05, 0, 0], -0.01),
    ([0.07, 0.055, 0], np.hypot(0.01, 0.01)),
    ([0.07, 0.055, 0.05], np.sqrt(3) * 0.01)])
def test_sdf_closed(q, expected):
    assert sdf_model(np.array([q], float), CLOSED)[0][0] == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize('q, expected', [
    ([0.10, 0, 0], 0.0),                # 바깥 벽
    ([0.095, 0, 0], 0.0),               # 안쪽 벽
    ([0.0, 0.0, -0.035], 0.0),          # 안쪽 바닥
    ([0.0975, 0, 0.04], 0.0),           # 윗면 테두리
    ([0.11, 0, 0], 0.01),
    ([0.0, 0.0, -0.025], 0.01),         # 안쪽 빈 공간 (바닥에서 1cm)
    ([0.0975, 0, 0], -0.0025)])         # 벽 속
def test_sdf_open(q, expected):
    assert sdf_model(np.array([q], float), OPEN)[0][0] == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize('spec', [CLOSED, OPEN])
def test_jacobian_matches_numeric(spec):
    rng = np.random.default_rng(1)
    pts = rng.uniform(-0.15, 0.15, (500, 3)) + [BETA[0], BETA[1], 0]
    r, jac = residuals(pts, BETA, spec, FLOOR_Z)
    eps = 1e-6
    num = np.stack([(residuals(pts, BETA + eps * e, spec, FLOOR_Z)[0]
                     - residuals(pts, BETA - eps * e, spec, FLOOR_Z)[0]) / (2 * eps)
                    for e in np.eye(3)], axis=1)
    bad = np.abs(jac - num).max(axis=1) > 1e-5
    assert bad.mean() < 0.01            # 면 경계에 걸친 점만 다를 수 있음


@pytest.mark.parametrize('spec, dx, dy, dth', [
    (CLOSED, 0.03, -0.03, 20), (CLOSED, -0.03, 0.03, -20),
    (SQUARE, 0.03, -0.03, 20), (SQUARE, -0.03, 0.03, -20),
    (OPEN, -0.03, 0.03, -20),
    pytest.param(OPEN, 0.03, -0.03, 20, marks=pytest.mark.xfail(
        reason='얇은 벽(5mm) 국소 최솟값: LM 한 번은 1.2° 남음. fit_box(멀티스타트)는 통과'))])
def test_converges_from_wrong_start(spec, dx, dy, dth):
    res = levenberg_marquardt(cloud(spec, BETA, T), BETA + [dx, dy, np.deg2rad(dth)],
                              spec, PARAMS)
    pos, ang = error(res.beta, BETA, 4 if spec is SQUARE else 2)
    assert pos < 0.003 and ang < 1.0


def test_first_step_reduces_cost():
    history = []
    levenberg_marquardt(cloud(CLOSED, BETA, T), BETA + [0.02, 0.02, 0.2], CLOSED, PARAMS,
                        history)
    assert history and history[0][1] < history[0][0]


@pytest.mark.parametrize('spec', [CLOSED, SQUARE, OPEN])
@pytest.mark.parametrize('yaw', [-70, -35, 0, 10, 45, 80])
@pytest.mark.parametrize('pan', [0, 25])
def test_fit_box_end_to_end(spec, yaw, pan):
    Tc = head_camera(pan)
    a = np.deg2rad(pan)                 # 팬을 돌리면 카메라 앞에 있게 상자도 옮김
    eye = Tc[:2, 3]
    xy = eye + 0.24 * np.array([-np.cos(a), np.sin(a)])
    truth = np.array([xy[0], xy[1], np.deg2rad(yaw)])
    res = fit_box(cloud(spec, truth, Tc), eye, spec, PARAMS)
    pos, ang = error(res.beta, truth, 4 if spec is SQUARE else 2)
    assert res.ok, res.reason
    assert pos < 0.006 and ang < 2.5


def test_multistart_recovers_large_yaw_error():
    pts = cloud(CLOSED, BETA, T)
    res = fit_box(pts, T[:2, 3], CLOSED, PARAMS)
    pos, ang = error(res.beta, BETA)
    assert pos < 0.003 and ang < 1.0


@pytest.mark.parametrize('yaw', [0, 25, 60])
def test_open_box_with_contents(yaw):
    truth = np.array([BETA[0], BETA[1], np.deg2rad(yaw)])
    Tc = look_at([-0.35, 0.0, 0.35], [truth[0], truth[1], FLOOR_Z])
    pts = cloud(OPEN, truth, Tc, content=0.5, outliers=0.05)
    res = fit_box(pts, Tc[:2, 3], OPEN, PARAMS)
    assert error(res.beta, truth)[0] < 0.005


def test_huber():
    assert huber_weights(np.array([0.005, -0.02]), 0.01) == pytest.approx([1.0, 0.5])


def test_too_few_points():
    assert fit_box(np.zeros((10, 3)), [0, 0], CLOSED, PARAMS) is None


def test_corners():
    c = corners(np.array([1.0, 2.0, np.pi / 2]), CLOSED, 0.0)
    assert c.shape == (8, 3)
    assert c.mean(axis=0) == pytest.approx([1.0, 2.0, 0.04])
    assert np.ptp(c, axis=0) == pytest.approx([0.09, 0.12, 0.08])


def test_combine_across_boundary():
    th = np.deg2rad([89, -89, 88, -88, 90])
    beta, _, std = combine([[0, 0, t] for t in th], 2)
    assert abs(np.rad2deg(normalize(beta[2] - np.pi / 2, 2))) < 1.5
    assert np.rad2deg(std) < 2


def test_matches_scipy():
    scipy_opt = pytest.importorskip('scipy.optimize')
    pts = cloud(CLOSED, BETA, T, outliers=0.05)
    ours = levenberg_marquardt(pts, BETA + [0.02, -0.01, 0.1], CLOSED,
                               FitParams(floor_z=FLOOR_Z, max_iter=100))
    ref = scipy_opt.least_squares(
        lambda b: residuals(pts, b, CLOSED, FLOOR_Z)[0], BETA + [0.02, -0.01, 0.1],
        jac=lambda b: residuals(pts, b, CLOSED, FLOOR_Z)[1], loss='huber',
        f_scale=PARAMS.huber_k, xtol=1e-12, ftol=1e-12)
    pos, ang = error(ours.beta, ref.x)
    assert pos < 0.001 and ang < 0.5
