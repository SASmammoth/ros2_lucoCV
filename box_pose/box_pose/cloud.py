"""깊이 + 마스크 → 점, 전처리, 영상 위 투영 (ROS 의존 없음)."""
import cv2
import numpy as np


def mask_to_points(depth, mask, k, depth_scale=0.001, erode_px=4, max_range=2.0):
    """식 (1): 마스크 안 깊이 픽셀 → 카메라 optical 좌표 점. k = (fx, fy, cx, cy)."""
    mask = mask.astype(np.uint8)
    if erode_px > 0:
        size = 2 * erode_px + 1
        mask = cv2.erode(mask, np.ones((size, size), np.uint8))
    v, u = np.nonzero(mask)
    z = depth[v, u].astype(np.float64) * depth_scale
    ok = (z > 0) & (z <= max_range)
    u, v, z = u[ok], v[ok], z[ok]
    fx, fy, cx, cy = k
    return np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], axis=1)


def transform(points, T):
    """식 (2): p_base = R p_cam + t (4×4 한 번에)."""
    return points @ T[:3, :3].T + T[:3, 3]


def preprocess(points, spec, floor_z=0.0, z_floor=0.015, max_points=2000, seed=0):
    """바닥 점 제거 → 윗부분(top_cut) 제거 → 중앙값에서 상자 최대 치수보다 먼 점 제거 → 다운샘플."""
    points = points[points[:, 2] > floor_z + z_floor]
    if spec.top_cut > 0:
        points = points[points[:, 2] < floor_z + spec.H - spec.top_cut]
    if len(points):
        dist = np.linalg.norm(points - np.median(points, axis=0), axis=1)
        points = points[dist < max(spec.L, spec.W, spec.H)]
    if len(points) > max_points:
        rng = np.random.default_rng(seed)
        points = points[rng.choice(len(points), max_points, replace=False)]
    return points


EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
         (0, 4), (1, 5), (2, 6), (3, 7))


def draw_wireframe(img, corners_base, T, k, color=(0, 255, 0)):
    """base 좌표 꼭짓점 8개를 영상에 투영해 모서리를 그림. 카메라 뒤면 그리지 않음."""
    cam = (corners_base - T[:3, 3]) @ T[:3, :3]
    if np.any(cam[:, 2] < 0.05):
        return img
    fx, fy, cx, cy = k
    px = np.round(np.stack([cam[:, 0] / cam[:, 2] * fx + cx,
                            cam[:, 1] / cam[:, 2] * fy + cy], axis=1)).astype(int)
    for a, b in EDGES:
        cv2.line(img, tuple(int(v) for v in px[a]), tuple(int(v) for v in px[b]), color, 2)
    return img
