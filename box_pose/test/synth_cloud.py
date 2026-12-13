"""
합성 깊이·점군 생성기 (명세 11.1).

상자를 직육면체 판들로 보고 픽셀마다 광선을 쏴서 깊이를 만들기 때문에 가림까지 정확함.
"""
import numpy as np

from box_pose.cloud import mask_to_points, transform

FLOOR_Z = -0.0613                       # luco base_link 기준 바닥
K = (600.0, 600.0, 424.0, 240.0)        # 848×480
SIZE = (848, 480)


def look_at(eye, target):
    """optical(x 오른쪽, y 아래, z 앞) → base 의 4×4."""
    z = np.subtract(target, eye).astype(float)
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, np.cross(z, x), z, eye
    return T


def head_camera(pan_deg=0.0):
    """Luco 헤드 카메라 (URDF): 뒤(−x)를 45° 아래로 봄. +pan 은 위에서 볼 때 시계 방향."""
    pivot = np.array([-0.2679, -0.0081, 0.1864])
    a = -np.deg2rad(pan_deg)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    eye = pivot + R @ np.array([-0.036779, 0, 0.032657])
    return look_at(eye, eye + R @ np.array([-1.0, 0, -1.0]))


def slabs(spec):
    """상자를 이루는 직육면체들 [(중심, 반길이)], 상자 좌표계."""
    half = np.array([spec.L, spec.W, spec.H]) / 2
    if not spec.open:
        return [(np.zeros(3), half)]
    a, b, c = half
    t, f = spec.wall_t, spec.floor_t
    return [(np.array([0, 0, -c + f / 2]), np.array([a, b, f / 2])),
            (np.array([a - t / 2, 0, 0]), np.array([t / 2, b, c])),
            (np.array([-a + t / 2, 0, 0]), np.array([t / 2, b, c])),
            (np.array([0, b - t / 2, 0]), np.array([a, t / 2, c])),
            (np.array([0, -b + t / 2, 0]), np.array([a, t / 2, c]))]


def render(spec, beta, T, content=0.0, floor_z=FLOOR_Z):
    """
    깊이(m, float)와 상자 마스크를 만듦.

    content > 0 이면 열린 상자 안에 그 비율 크기의 덩어리(내용물)를 넣음.
    """
    w, h = SIZE
    fx, fy, cx, cy = K
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    rays = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u, float)], -1).reshape(-1, 3)
    d = rays @ T[:3, :3].T              # base 좌표 방향 (파라미터 = optical z)
    o = T[:3, 3]

    x, y, th = beta
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    o_box = R.T @ (o - [x, y, floor_z + spec.H / 2])
    d_box = d @ R

    parts = slabs(spec)
    if content > 0:
        half = np.array([spec.L, spec.W, spec.H]) / 2 * content
        parts.append((np.array([0, 0, -spec.H / 2 + spec.floor_t + half[2]]), half))

    with np.errstate(divide='ignore', invalid='ignore'):
        depth = np.where(d[:, 2] < 0, (floor_z - o[2]) / d[:, 2], 0.0)
        hit_box = np.zeros(len(d), bool)
        for center, half in parts:
            t1 = (center - half - o_box) / d_box
            t2 = (center + half - o_box) / d_box
            near = np.minimum(t1, t2).max(axis=1)
            far = np.maximum(t1, t2).min(axis=1)
            hit = (near <= far) & (near > 0) & ((near < depth) | (depth <= 0))
            depth = np.where(hit, near, depth)
            hit_box |= hit
    return depth.reshape(h, w), hit_box.reshape(h, w)


def cloud(spec, beta, T, noise=0.004, outliers=0.0, content=0.0, seed=0, erode_px=2,
          max_points=2000):
    """상자 점군(base 좌표). noise 는 깊이 방향 σ, outliers 는 흩어진 점 비율."""
    rng = np.random.default_rng(seed)
    depth, mask = render(spec, beta, T, content)
    depth = np.where(mask, depth + rng.normal(0, noise, depth.shape), depth)
    pts = transform(mask_to_points(depth, mask, K, depth_scale=1.0, erode_px=erode_px), T)
    pts = pts[pts[:, 2] > FLOOR_Z + 0.01]
    if len(pts) > max_points:
        pts = pts[rng.choice(len(pts), max_points, replace=False)]
    n_out = int(len(pts) * outliers)
    if n_out:
        pts[:n_out] += rng.uniform(-0.08, 0.08, (n_out, 3))
    return pts
