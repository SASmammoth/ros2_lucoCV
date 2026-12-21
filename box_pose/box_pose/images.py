"""ROS 영상 메시지 ↔ numpy, 검출 그리기. box_pose_node / box_detector_node 가 같이 씀."""
import cv2
import numpy as np


def color_to_bgr(msg):
    """bgr8 / rgb8 Image → BGR 배열."""
    img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
    img = img[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
    return img[:, :, ::-1].copy() if msg.encoding == 'rgb8' else img.copy()


def depth_to_array(msg):
    """16UC1(mm) Image → uint16 배열 (cv_bridge 는 numpy 2 와 안 맞을 수 있어 직접 변환)."""
    if msg.encoding not in ('16UC1', 'mono16'):
        raise ValueError(f'16UC1 깊이가 필요함: {msg.encoding}')
    a = np.frombuffer(msg.data, np.uint16).reshape(msg.height, msg.step // 2)
    return a[:, :msg.width]


def mono8_to_array(msg):
    """mono8 Image (검출 라벨) → uint8 배열."""
    a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
    return a[:, :msg.width]


def draw_dets(img, dets, names, wanted=None):
    """
    검출: 마스크 윤곽 + 바깥 사각형 + 이름 / 점수.

    wanted: 강조할 class_id 들 (초록, 그 밖은 주황). None 이면 전부 초록.
    """
    for class_id, score, mask in dets:
        color = (0, 200, 0) if wanted is None or class_id in wanted else (0, 140, 255)
        m = mask.astype(np.uint8)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, contours, -1, color, 1)
        x, y, w, h = cv2.boundingRect(m)
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
        label = f'{names.get(class_id, str(class_id))} {score:.2f}'
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y0 = max(th + 4, y)
        cv2.rectangle(img, (x, y0 - th - 4), (x + tw + 4, y0), color, -1)
        cv2.putText(img, label, (x + 2, y0 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return img


def to_jpeg_msg(msg_type, header, img, quality=80):
    """BGR 배열 → CompressedImage (msg_type 은 sensor_msgs.msg.CompressedImage)."""
    msg = msg_type(header=header, format='jpeg')
    msg.data = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()
    return msg
