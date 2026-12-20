"""
상자 자세 β = (x, y, θ) 추정 코어. ROS 의존 없음, numpy + OpenCV(minAreaRect)만 사용.

입력은 base_link 좌표의 N×3 점, 출력은 FitResult.
상자는 바닥(z = floor_z)에 놓여 있다고 보고 roll = pitch = 0, z = floor_z + H/2 로 고정.
식 번호는 구현 명세 7장과 같음.
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class BoxSpec:
    name: str
    L: float                    # 상자 x 방향 바깥 치수 (m)
    W: float                    # 상자 y 방향
    H: float                    # 높이
    open: bool = False          # 뚜껑 없는 상자
    wall_t: float = 0.005
    floor_t: float = 0.005
    top_cut: float = 0.0        # 윗면에서 이만큼 아래까지의 점은 버림 (헤진 윗부분, m). top_cut 인 카메라만
    divider_h: float = 0.0      # 열린 상자 안 가운데 열십자 칸막이 높이 (안쪽 바닥부터, m). 0 = 없음
    divider_t: float = 0.005    # 칸막이 두께


@dataclass
class FitParams:
    floor_z: float = 0.0        # base 좌표에서 바닥 높이
    huber_k: float = 0.01
    max_iter: int = 30
    lambda0: float = 0.01
    sym90_tol: float = 0.10
    min_points: int = 150
    max_rms: float = 0.012
    inlier_dist: float = 0.02
    min_inlier_ratio: float = 0.6
    open_box_drop_inner: bool = True
    drop_margin: float = 0.008  # 벽·바닥에서 이만큼 떨어진 안쪽 점은 내용물로 봄


@dataclass
class FitResult:
    beta: np.ndarray            # (x, y, θ)
    rms: float
    inlier_ratio: float
    n_points: int
    n_iter: int
    converged: bool
    cost: float
    std: np.ndarray             # (x, y, θ) 표준편차 추정, 크면 잘 안 정해진 변수
    ok: bool = False
    reason: str = ''


def wrap(theta):
    """각도를 (−π, π] 로."""
    return np.pi - np.mod(np.pi - theta, 2 * np.pi)


def is_square(spec, tol):
    """L ≈ W 이면 90° 돌려도 구분할 수 없음."""
    return abs(spec.L - spec.W) / max(spec.L, spec.W) < tol


def to_local(points, beta, spec, floor_z):
    """식 (3): q = Rz(θ)ᵀ (p − t), t = (x, y, floor_z + H/2)."""
    x, y, th = beta
    c, s = np.cos(th), np.sin(th)
    v = points - np.array([x, y, floor_z + spec.H / 2])
    return np.stack([c * v[:, 0] + s * v[:, 1],
                     -s * v[:, 0] + c * v[:, 1],
                     v[:, 2]], axis=1)


def sdf_box(q, h):
    """식 (4), (4'): 반길이 h 인 직육면체의 SDF 와 기울기 n. 밖 +, 안 −, 표면 0."""
    d = np.abs(q) - h
    dp = np.maximum(d, 0.0)
    out_len = np.linalg.norm(dp, axis=1)
    sdf = out_len + np.minimum(d.max(axis=1), 0.0)
    sign = np.where(q >= 0, 1.0, -1.0)
    # 안쪽(표면 포함): 가장 가까운 면의 법선
    k = np.argmax(d, axis=1)
    idx = np.arange(len(q))
    n = np.zeros_like(q)
    n[idx, k] = sign[idx, k]
    # 바깥: 가장 가까운 표면점에서 점을 향하는 단위 벡터
    out = out_len > 1e-12
    n[out] = dp[out] / out_len[out, None] * sign[out]
    return sdf, n


def sdf_divider(q, spec):
    """
    열십자 칸막이(x 방향 판 ∪ y 방향 판)의 SDF 와 기울기. 칸막이가 없으면 None.

    판은 안쪽 벽에서 벽까지 이어지고, 안쪽 바닥에서 divider_h 높이까지.
    """
    if not (spec.open and spec.divider_h > 0):
        return None
    t, h = spec.divider_t / 2, spec.divider_h / 2
    center = np.array([0.0, 0.0, -spec.H / 2 + spec.floor_t + h])
    sdf_x, n_x = sdf_box(q - center, np.array([spec.L / 2 - spec.wall_t, t, h]))
    sdf_y, n_y = sdf_box(q - center, np.array([t, spec.W / 2 - spec.wall_t, h]))
    x_wins = sdf_x < sdf_y
    return np.where(x_wins, sdf_x, sdf_y), np.where(x_wins[:, None], n_x, n_y)


def sdf_model(q, spec):
    """식 (4), (4o): 닫힌 상자 또는 열린 상자(바깥 − 안쪽, 칸막이 있으면 ∪ 칸막이)의 SDF 와 기울기."""
    half = np.array([spec.L, spec.W, spec.H]) / 2
    sdf, n = sdf_box(q, half)
    if not spec.open:
        return sdf, n
    # 안쪽 상자: 바닥 두께 위에서 시작해 위로 뚫림
    big = spec.H
    h_in = np.array([spec.L / 2 - spec.wall_t, spec.W / 2 - spec.wall_t, big])
    z_center = -spec.H / 2 + spec.floor_t + big
    sdf_in, n_in = sdf_box(q - np.array([0.0, 0.0, z_center]), h_in)
    inner_wins = -sdf_in > sdf
    sdf = np.where(inner_wins, -sdf_in, sdf)
    n = np.where(inner_wins[:, None], -n_in, n)
    div = sdf_divider(q, spec)
    if div is None:
        return sdf, n
    div_wins = div[0] < sdf                     # 합집합: 더 가까운 쪽
    return np.where(div_wins, div[0], sdf), np.where(div_wins[:, None], div[1], n)


def residuals(points, beta, spec, floor_z):
    """식 (5): 잔차 r = sdf(q) 와 자코비안 J (N×3)."""
    q = to_local(points, beta, spec, floor_z)
    r, n = sdf_model(q, spec)
    c, s = np.cos(beta[2]), np.sin(beta[2])
    nx, ny = n[:, 0], n[:, 1]
    # 식 (5): J = n · ∂q/∂β
    jac = np.stack([-nx * c + ny * s,
                    -nx * s - ny * c,
                    nx * q[:, 1] - ny * q[:, 0]], axis=1)
    return r, jac


def huber_weights(r, k):
    """식 (6): |r| ≤ k 이면 1, 아니면 k/|r|."""
    a = np.abs(r)
    return np.where(a <= k, 1.0, k / np.maximum(a, 1e-12))


def levenberg_marquardt(points, beta0, spec, params, history=None):
    """식 (6): Huber 가중 LM. history 리스트를 주면 수락한 (이전 비용, 새 비용)을 기록."""
    beta = np.array(beta0, float)
    lam = params.lambda0
    converged = False
    it = 0
    for it in range(1, params.max_iter + 1):
        r, jac = residuals(points, beta, spec, params.floor_z)
        w = huber_weights(r, params.huber_k)     # 이 반복 동안 고정
        a = jac.T @ (jac * w[:, None])
        b = jac.T @ (w * r)
        cost = np.sum(w * r * r)
        step = None
        while lam < 1e10:
            damp = lam * np.diag(np.maximum(np.diag(a), 1e-6))
            delta = np.linalg.solve(a + damp, -b)    # 식 (6): (A + λ diag A) Δ = −b
            trial = beta + delta
            trial[2] = wrap(trial[2])
            r_new, _ = residuals(points, trial, spec, params.floor_z)
            cost_new = np.sum(w * r_new * r_new)
            if cost_new < cost:
                step = delta
                break
            lam *= 10
        if step is None:                          # 더 줄일 수 없음
            converged = True
            break
        beta = trial
        lam /= 3
        if history is not None:
            history.append((cost, cost_new))
        if np.linalg.norm(step) < 1e-6 or (cost - cost_new) < 1e-6 * cost:
            converged = True
            break

    r, jac = residuals(points, beta, spec, params.floor_z)
    w = huber_weights(r, params.huber_k)
    cost = float(np.sum(w * r * r))
    rms = float(np.sqrt(cost / np.sum(w)))
    # 공분산 σ² (JᵀWJ)⁻¹
    info = jac.T @ (jac * w[:, None]) + 1e-9 * np.eye(3)
    std = np.sqrt(np.abs(np.diag(np.linalg.inv(info)))) * rms
    inlier = float(np.mean(np.abs(r) < params.inlier_dist))
    return FitResult(beta, rms, inlier, len(points), it, converged, cost, std)


def initial_guesses(points, camera_xy, spec, params):
    """명세 6장: 바닥 투영 minAreaRect → 카메라 쪽 치우침 보정 → 여러 θ 시작점."""
    xy = points[:, :2].astype(np.float32)
    center, _, angle = cv2.minAreaRect(xy)
    center = np.array(center, float)
    th0 = np.deg2rad(angle)
    turns = (0, 1, 2, 3) if is_square(spec, params.sym90_tol) else (0, 1)

    d = center - np.asarray(camera_xy, float)
    d /= max(np.linalg.norm(d), 1e-9)
    along = (xy - center) @ d
    mid, half_seen = (along.max() + along.min()) / 2, (along.max() - along.min()) / 2

    guesses = []
    for k in turns:
        th = wrap(th0 + k * np.pi / 2)
        a = np.arctan2(d[1], d[0]) - th
        half_box = (spec.L * abs(np.cos(a)) + spec.W * abs(np.sin(a))) / 2
        # 보이는 폭이 상자보다 좁으면 그만큼 카메라 반대쪽으로 밀기
        c = center + d * (mid + max(0.0, half_box - half_seen))
        guesses.append(np.array([c[0], c[1], th]))
    return guesses


def inner_content(points, beta, spec, params):
    """열린 상자 안 내용물로 보이는 점 (벽·바닥·윗면·칸막이에서 떨어진 안쪽)."""
    q = to_local(points, beta, spec, params.floor_z)
    m = params.drop_margin
    div = sdf_divider(q, spec)
    off_divider = True if div is None else div[0] > m
    return (off_divider
            & (np.abs(q[:, 0]) < spec.L / 2 - spec.wall_t - m)
            & (np.abs(q[:, 1]) < spec.W / 2 - spec.wall_t - m)
            & (q[:, 2] > -spec.H / 2 + spec.floor_t + m)
            & (q[:, 2] < spec.H / 2 - m))


def corners(beta, spec, floor_z):
    """식 (7): 꼭짓점 8개 (아래 4개 → 위 4개, 각각 반시계)."""
    x, y, th = beta
    c, s = np.cos(th), np.sin(th)
    signs = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]])
    local = signs * np.array([spec.L, spec.W]) / 2
    xy = local @ np.array([[c, s], [-s, c]]) + [x, y]
    return np.array([[px, py, z] for z in (floor_z, floor_z + spec.H) for px, py in xy])


def validate(res, params):
    """명세 10장의 단일 프레임 기준. (ok, reason)."""
    if res.n_points < params.min_points:
        return False, f'too few points {res.n_points} < {params.min_points}'
    if res.rms > params.max_rms:
        return False, f'rms {res.rms:.4f} > {params.max_rms}'
    if res.inlier_ratio < params.min_inlier_ratio:
        return False, f'inlier ratio {res.inlier_ratio:.2f} < {params.min_inlier_ratio}'
    if not res.converged:
        return False, 'not converged'
    return True, ''


def fit_box(points, camera_xy, spec, params=FitParams(), seeds=()):
    """
    점 → 자세. 점이 min_points 보다 적으면 None.

    seeds: 추가 시작점 (x, y, θ) 들. 다른 카메라가 이미 찾은 자세를 주면, 점이 적어
    앞 벽 / 뒤 벽을 헷갈리는 경우(손목 카메라가 상자 윗부분만 볼 때)에 맞는 쪽을 고름.
    """
    if len(points) < params.min_points:
        return None
    guesses = initial_guesses(points, camera_xy, spec, params)
    guesses += [np.array(s, float) for s in seeds]
    best = min((levenberg_marquardt(points, g, spec, params) for g in guesses),
               key=lambda res: res.cost)
    if spec.open and params.open_box_drop_inner:
        keep = ~inner_content(points, best.beta, spec, params)
        if params.min_points <= keep.sum() < len(points):
            best = levenberg_marquardt(points[keep], best.beta, spec, params)
    best.ok, best.reason = validate(best, params)
    return best
