"""θ 대칭 정규화와 여러 프레임 결과 합치기 (명세 9장)."""
import numpy as np


def normalize(theta, order):
    """대칭 차수 order(2: 180°, 4: 90°)에 대해 [−π/order, π/order) 로."""
    period = 2 * np.pi / order
    return np.mod(theta + period / 2, period) - period / 2


def combine(betas, order):
    """
    (N, 3) 자세들 → (중앙값 β, 위치 표준편차 m, θ 표준편차 rad).

    θ 는 차수를 곱해 원형 평균을 낸 뒤 그 주변의 중앙값을 사용 (±90° 경계에서 갈라지지 않게).
    """
    betas = np.asarray(betas, float)
    xy = betas[:, :2]
    a = betas[:, 2] * order
    mean = np.arctan2(np.sin(a).mean(), np.cos(a).mean()) / order
    dev = normalize(betas[:, 2] - mean, order)
    theta = normalize(mean + np.median(dev), order)
    pos_std = float(np.sqrt(np.mean(np.sum((xy - xy.mean(axis=0)) ** 2, axis=1))))
    th_std = float(np.sqrt(np.mean(dev ** 2)))
    beta = np.array([*np.median(xy, axis=0), theta])
    return beta, pos_std, th_std
