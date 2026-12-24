"""프레임 하나 → 상자별 자세, 여러 프레임 → 최종 결과. node.py 가 사용."""
from dataclasses import dataclass, replace

import numpy as np

from .box_fit import BoxSpec, corners, fit_box, FitParams, is_square
from .cloud import mask_to_points, preprocess, transform
from .size_check import check_size
from .symmetry import combine, normalize


@dataclass
class CloudParams:
    depth_scale: float = 0.001
    max_range: float = 2.0
    mask_erode_px: int = 4
    z_floor: float = 0.015
    max_points: int = 2000


@dataclass
class Box:
    class_id: int
    spec: BoxSpec
    score: float
    beta: np.ndarray
    rms: float
    n_points: int
    ok: bool
    reason: str
    points: np.ndarray          # 최적화에 쓴 점 (base)
    camera: str = ''            # 이 결과를 낸 카메라 (head / wrist)
    size_known: bool = True     # False: 화면 끝에서 잘려 크기가 맞는지 확인 못 함 (size_check.py)

    def to_dict(self, floor_z, tol):
        return {
            'class_name': self.spec.name, 'class_id': self.class_id,
            'x': float(self.beta[0]), 'y': float(self.beta[1]),
            'z': floor_z + self.spec.H / 2, 'theta': float(self.beta[2]),
            'corners': corners(self.beta, self.spec, floor_z).round(4).tolist(),
            'rms': float(self.rms), 'n_points': int(self.n_points),
            'score': float(self.score), 'ok': bool(self.ok), 'reason': self.reason,
            'ambiguous_90': bool(is_square(self.spec, tol)), 'camera': self.camera,
            'size_known': bool(self.size_known),
        }


def order_of(spec, tol):
    return 4 if is_square(spec, tol) else 2


def estimate_frame(dets, depth, k, T, specs, cloud_params, fit_params, log=None, top_cut=False,
                   camera='', seeds=None, size_params=None, rejected=None):
    """
    dets: Detector 결과. specs: {class_id: BoxSpec}. T: base ← camera optical (4×4).

    top_cut: True 면 spec.top_cut 만큼 윗부분 점을 버림 (arm 카메라처럼 위에서 내려다볼 때).
    헤드 카메라는 낮아서 키 큰 상자의 위쪽이 안 보이므로 False.
    camera: 결과(Box.camera)에 적을 카메라 이름.
    seeds: {class_id: [(x, y, θ), ...]} 추가 시작점 (앞서 처리한 카메라의 결과).
    size_params: {class_id: SizeParams} 이 상자는 마스크 + 깊이로 잰 크기가 치수와 맞는 검출만 씀.
    rejected: list 를 주면 크기가 안 맞아 뺀 검출 (class_id, score, SizeResult) 를 넣음.
    """
    boxes = []
    for class_id, score, mask in dets:
        spec = specs.get(class_id)
        if spec is None:
            continue
        size_known = True
        if size_params and class_id in size_params:
            size = check_size(depth, mask, k, T, spec, fit_params.floor_z, size_params[class_id],
                              cloud_params.depth_scale, cloud_params.mask_erode_px,
                              cloud_params.z_floor)
            size_known = size.known
            if not size.ok:
                if rejected is not None:
                    rejected.append((class_id, score, size))
                continue
        cam = mask_to_points(depth, mask, k, cloud_params.depth_scale,
                             cloud_params.mask_erode_px, cloud_params.max_range)
        cut_spec = spec if top_cut else replace(spec, top_cut=0.0)
        pts = preprocess(transform(cam, T), cut_spec, fit_params.floor_z,
                         cloud_params.z_floor, cloud_params.max_points)
        res = fit_box(pts, T[:2, 3], spec, fit_params, (seeds or {}).get(class_id, ()))
        if res is None:
            if log:
                log(f'{spec.name}: too few points ({len(pts)})')
            continue
        res.beta[2] = normalize(res.beta[2], order_of(spec, fit_params.sym90_tol))
        boxes.append(Box(class_id, spec, score, res.beta, res.rms, res.n_points,
                         res.ok, res.reason, pts, camera, size_known))
    return boxes


def merge_frames(frames, fit_params, max_pos_std=0.01, max_theta_std_deg=3.0):
    """
    N 프레임 결과(list[list[Box]])를 상자별로 묶어 중앙값.

    같은 클래스이고 가까운(긴 변의 절반 이내) 검출을 같은 상자로 봄.
    """
    groups = []
    for index, boxes in enumerate(frames):
        for box in boxes:
            near = max(box.spec.L, box.spec.W) / 2
            for g in groups:
                last = g[-1][1]
                if (last.class_id == box.class_id and g[-1][0] != index
                        and np.linalg.norm(last.beta[:2] - box.beta[:2]) < near):
                    g.append((index, box))
                    break
            else:
                groups.append([(index, box)])

    out = []
    n = len(frames)
    for g in groups:
        boxes = [b for _, b in g]
        spec = boxes[0].spec
        good = [b for b in boxes if b.ok] or boxes
        beta, pos_std, th_std = combine([b.beta for b in good],
                                        order_of(spec, fit_params.sym90_tol))
        ok_count = sum(b.ok for b in boxes)
        reason = ''
        if ok_count < (n + 1) // 2:
            reason = next((b.reason for b in boxes if b.reason),
                          f'seen in {ok_count}/{n} frames')
        elif pos_std > max_pos_std:
            reason = f'position std {pos_std:.3f} > {max_pos_std}'
        elif np.rad2deg(th_std) > max_theta_std_deg:
            reason = f'theta std {np.rad2deg(th_std):.1f} > {max_theta_std_deg}'
        last = good[-1]
        out.append(Box(last.class_id, spec, float(np.median([b.score for b in good])), beta,
                       float(np.median([b.rms for b in good])),
                       int(np.median([b.n_points for b in good])), not reason, reason,
                       last.points, last.camera, any(b.size_known for b in boxes)))
    return out


def drop_rejected(boxes, rejected, n_frames):
    """
    크기를 모르는 결과(size_known = False, 화면 끝에서 잘림) 중 다른 카메라가 크기로 거른 물체를 버림.

    boxes: 카메라별 merge_frames 결과를 합친 list. rejected: [(카메라, class_id, score, SizeResult)].
    n_frames: {카메라: 추정에 쓴 프레임 수}.
    어느 카메라가 같은 자리(한 변 안)의 물체를 절반 이상의 프레임에서 크기 때문에 걸렀으면 버림.
    반환 (남은 boxes, [(버린 Box, 거른 카메라, 이유), ...]).
    """
    keep, dropped = [], []
    for box in boxes:
        side = max(box.spec.L, box.spec.W)
        if box.size_known:
            keep.append(box)
            continue
        near = {}
        for camera, class_id, _, size in rejected:
            if (class_id == box.class_id and size.decisive
                    and np.linalg.norm(np.subtract(size.center, box.beta[:2])) < side):
                near.setdefault(camera, []).append(size.reason)
        by = next((c for c, r in near.items() if 2 * len(r) >= n_frames.get(c, 1)), None)
        if by is None:
            keep.append(box)
        else:
            dropped.append((box, by, near[by][-1]))
    return keep, dropped


def rejected_spots(rejected, n_frames, radius=0.3):
    """
    크기 때문에 거른 검출을 자리별로 묶음: [{'camera', 'class_id', 'xy', 'count', 'reason', ...}].

    rejected: [(카메라, class_id, score, SizeResult)], n_frames: {카메라: 추정에 쓴 프레임 수}.
    크기가 다른 게 확실하고(decisive) 프레임 절반 이상에서 거른 자리만. 다른 노드(미션)가 이 자리의 물체를
    상자 후보에서 빼는 데 씀.
    """
    groups = []
    for camera, class_id, _, size in rejected:
        if not size.decisive:
            continue
        for g in groups:
            if (g[0][:2] == (camera, class_id)
                    and np.linalg.norm(np.subtract(g[0][2].center, size.center)) < radius):
                g.append((camera, class_id, size))
                break
        else:
            groups.append([(camera, class_id, size)])
    out = []
    for g in groups:
        camera, class_id, last = g[-1]
        if 2 * len(g) >= n_frames.get(camera, 1):
            out.append({'camera': camera, 'class_id': class_id, 'count': len(g),
                        'xy': np.median([s.center for *_, s in g], axis=0),
                        'width': float(np.median([s.width for *_, s in g])),
                        'top': float(np.median([s.top for *_, s in g])), 'reason': last.reason})
    return out


def merge_cameras(boxes, priority=('head', 'wrist')):
    """
    여러 카메라의 결과(각각 merge_frames 한 것)에서 상자 종류마다 하나만 남김.

    경기장에 같은 종류 상자는 하나뿐이라고 보고, 위치가 달라도(한 카메라가 잘못 맞춘 경우) 하나만.
    고르는 순서: ok → 크기를 확인한 것(size_known) → priority 앞쪽 카메라 (헤드가 더 정확하므로
    헤드가 찾으면 헤드, 손목에서만 찾으면 손목) → rms 작은 것 → 점 많은 것.
    priority 에 없는 카메라는 맨 뒤.
    """
    rank = {name: i for i, name in enumerate(priority)}
    out = {}
    for box in sorted(boxes, key=lambda b: (not b.ok, not b.size_known,
                                            rank.get(b.camera, len(rank)), b.rms, -b.n_points)):
        out.setdefault(box.class_id, box)
    return list(out.values())


def seeds_from(boxes):
    """ok 인 결과 → 다음 카메라의 추가 시작점 {class_id: [β, ...]}."""
    seeds = {}
    for box in boxes:
        if box.ok:
            seeds.setdefault(box.class_id, []).append(box.beta.copy())
    return seeds


def select_boxes(boxes, class_name=''):
    """
    class_name 으로 거른 뒤 고르는 순서로 정렬: ok 인 것 → 신뢰도 높은 것 → base 원점에 가까운 것.

    class_name 이 비면 모든 종류. 반환 list 의 첫 번째가 서비스 응답의 box.
    """
    picked = [b for b in boxes if not class_name or b.spec.name == class_name]
    return sorted(picked, key=lambda b: (not b.ok, -b.score, float(np.hypot(*b.beta[:2]))))


__all__ = ['Box', 'BoxSpec', 'CloudParams', 'FitParams', 'drop_rejected', 'estimate_frame',
           'merge_cameras', 'merge_frames', 'rejected_spots', 'seeds_from', 'select_boxes']
