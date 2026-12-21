"""
box_detector_node → box_pose_node(그리고 팀원 노드) 사이의 검출 결과 형식 (ROS 의존 없음).

카메라마다 영상 한 장의 결과를 두 토픽으로 냄 (둘 다 그 영상의 header 와 같은 stamp):
  ~/<cam>/detections  std_msgs/String JSON. 검출이 없어도 매번 냄 (검출 노드가 돌고 있다는 표시)
      {"stamp": 초(float), "sec": int, "nanosec": int, "frame_id": 영상 frame_id,
       "camera": "head" | "wrist", "width": W, "height": H, "mask": 마스크 영상을 냈는지,
       "dets": [{"index": 1.., "class_id": 0, "class_name": "00_supply_box", "score": 0.93,
                 "bbox": [x1, y1, x2, y2], "center": [u, v], "area": 픽셀 수}, ...]}
      dets 는 점수 높은 순. 상자를 찾는 쪽(팔 360° 탐색 등)은 이것만 보면 됨
  ~/<cam>/mask        sensor_msgs/Image mono8, 픽셀 값 = dets 의 index (0 = 없음). 검출이 있을 때만.
      겹치면 점수 높은 쪽. box_pose_node 가 깊이에서 상자 점을 고르는 데 씀
"""
import json

import cv2
import numpy as np


def stamp_key(sec, nanosec):
    return (int(sec), int(nanosec))


def encode(dets, names, camera, sec, nanosec, frame_id, shape):
    """
    Detector 결과 [(class_id, score, bool 마스크)] → (JSON 문자열, 라벨 영상 uint8 또는 None).

    shape: 영상 (H, W). 255 개가 넘는 검출은 버림.
    """
    h, w = shape[:2]
    dets = sorted(dets, key=lambda d: -d[1])[:255]
    label = np.zeros((h, w), np.uint8) if dets else None
    out = []
    for i, (class_id, score, mask) in enumerate(dets, start=1):
        m = mask.astype(bool)
        free = m & (label == 0)                 # 점수 높은 쪽이 먼저 차지
        label[free] = i
        area = int(m.sum())
        if area:
            x, y, bw, bh = cv2.boundingRect(m.astype(np.uint8))
            v, u = np.nonzero(m)
            center = [round(float(u.mean()), 1), round(float(v.mean()), 1)]
        else:
            x = y = bw = bh = 0
            center = [0.0, 0.0]
        out.append({'index': i, 'class_id': int(class_id),
                    'class_name': names.get(int(class_id), str(class_id)),
                    'score': round(float(score), 4), 'bbox': [x, y, x + bw, y + bh],
                    'center': center, 'area': area})
    data = {'stamp': int(sec) + int(nanosec) * 1e-9, 'sec': int(sec), 'nanosec': int(nanosec),
            'frame_id': frame_id, 'camera': camera, 'width': int(w), 'height': int(h),
            'mask': label is not None, 'dets': out}
    return json.dumps(data), label


def decode(meta, label):
    """(JSON dict, 라벨 영상 또는 None) → [(class_id, score, bool 마스크)] (estimate_frame 입력)."""
    if not meta['dets']:
        return []
    if label is None:
        raise ValueError('mask 가 true 인데 라벨 영상이 없음')
    return [(d['class_id'], d['score'], label == d['index']) for d in meta['dets']]


def names_of(meta):
    """JSON → {class_id: class_name} (그림 이름표용)."""
    return {d['class_id']: d['class_name'] for d in meta['dets']}
