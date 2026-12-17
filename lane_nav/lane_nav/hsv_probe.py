"""HSV 임계값 맞추기 (명세 5장): 카메라 영상을 보며 클릭한 곳의 HSV 를 보고, 슬라이더로 마스크를 맞춘다.

노트북에서 실행 (화면 필요). 기본은 압축 영상 구독 (와이파이 부담 적음, 색이 조금 다를 수 있음).

    ROS_DOMAIN_ID=79 ros2 run lane_nav hsv_probe
    ros2 run lane_nav hsv_probe --ros-args -p raw:=true      # 압축 안 한 영상 (정확, 유선 권장)

슬라이더 시작값 = 설치된 lane_nav.yaml (params_file 로 바꿀 수 있음).

마우스 왼쪽 클릭: 그 점 주변 5x5 의 HSV 중앙값을 출력 (테이프, 바닥, 바닥 반사를 각각 찍어 볼 것)
키: p = 지금 슬라이더 값을 lane_nav.yaml 형식으로 출력, space = 멈춤/재개, q / ESC = 종료
슬라이더 시작값이 yaml 과 같으므로 처음 화면은 노드와 같은 마스크다.
  local_win (국소 대비 창, local_contrast > 0 일 때만), median_px (top-hat 전 무늬 지우기, 줄인 영상 기준),
  tophat_scale_% (top-hat 계산 해상도 %, 10 미만은 10) 도 슬라이더로 바꿀 수 있다.
오른쪽 화면: 초록 = 흰색, 빨강 = 노란색, 회색 = min_px_area 로 지워진 흰색 덩어리.
정한 값은 실행 중인 노드에 바로 넣어 볼 수 있음: ros2 param set /lane_grid_node <이름> <값>
"""
import dataclasses
import os
import threading

from ament_index_python.packages import get_package_share_directory
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image
import yaml

from .core import detect
from .ros_util import image_to_numpy

WIN = 'hsv_probe'
SLIDERS = [  # (이름, 기본값, 최댓값)
    ('white_s_max', 60, 255), ('white_v_min', 180, 255),
    ('yellow_h_lo', 20, 179), ('yellow_h_hi', 35, 179),
    ('yellow_s_min', 80, 255), ('yellow_v_min', 80, 255),
    ('roi_top_%', 0, 90), ('local_contrast', 15, 80),
    ('tophat_win', 61, 121), ('tophat_min', 30, 100), ('tophat_v_min', 140, 255),
    ('tophat_blob_min', 45, 100), ('min_px_area', 0, 3000),
    ('local_win', 61, 151), ('median_px', 5, 15), ('tophat_scale_%', 50, 100),
]


def yaml_defaults(path):
    """lane_nav.yaml 의 lane_grid_node 값으로 슬라이더 시작값을 만든다 (없으면 코드 기본값)."""
    try:
        with open(path) as f:
            p = yaml.safe_load(f)['lane_grid_node']['ros__parameters']
    except (OSError, KeyError, TypeError, yaml.YAMLError):
        return {}
    keys = ('white_s_max', 'white_v_min', 'yellow_s_min', 'yellow_v_min', 'local_contrast',
            'tophat_win', 'tophat_min', 'tophat_v_min', 'tophat_blob_min', 'min_px_area')
    out = {k: int(p[k]) for k in keys if k in p}
    for k in ('local_win', 'median_px'):
        if k in p:
            out[k] = int(p[k])
    if 'tophat_scale' in p:
        out['tophat_scale_%'] = int(round(float(p['tophat_scale']) * 100))
    if 'yellow_h' in p:
        out['yellow_h_lo'], out['yellow_h_hi'] = (int(v) for v in p['yellow_h'])
    if 'roi_top_ratio' in p:
        out['roi_top_%'] = int(round(float(p['roi_top_ratio']) * 100))
    return out


class Probe(Node):
    def __init__(self):
        super().__init__('hsv_probe')
        raw = self.declare_parameter('raw', False).value
        topic = self.declare_parameter('topic', '/head/camera/color/image_raw').value
        default_yaml = os.path.join(get_package_share_directory('lane_nav'), 'config',
                                    'lane_nav.yaml')
        self.params_file = self.declare_parameter('params_file', default_yaml).value
        self.frame = None
        self.lock = threading.Lock()
        if raw:
            self.create_subscription(Image, topic, self.on_raw, qos_profile_sensor_data)
        else:
            self.create_subscription(CompressedImage, topic + '/compressed', self.on_jpg,
                                     qos_profile_sensor_data)
        self.get_logger().info(f'구독: {topic}{"" if raw else "/compressed"}')

    def on_raw(self, msg):
        with self.lock:
            self.frame = image_to_numpy(msg)

    def on_jpg(self, msg):
        img = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        with self.lock:
            self.frame = img


def main():
    rclpy.init()
    node = Probe()
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    start = yaml_defaults(node.params_file)
    node.get_logger().info(f'슬라이더 시작값: {node.params_file}' if start else
                           '슬라이더 시작값: 코드 기본값 (yaml 을 못 읽음)')
    for name, val, mx in SLIDERS:
        cv2.createTrackbar(name, WIN, start.get(name, val), mx, lambda _: None)
    state = {'img': None, 'paused': False}

    def on_mouse(ev, x, y, flags, _):
        if ev != cv2.EVENT_LBUTTONDOWN or state['img'] is None:
            return
        img = state['img']
        x = min(x, img.shape[1] - 1)          # 오른쪽 절반은 마스크 화면
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        patch = hsv[max(0, y - 2):y + 3, max(0, x - 2):x + 3].reshape(-1, 3)
        h, s, v = np.median(patch, axis=0).astype(int)
        print(f'({x:4d},{y:4d})  H {h:3d}  S {s:3d}  V {v:3d}')
    cv2.setMouseCallback(WIN, on_mouse)

    while rclpy.ok():
        if not state['paused']:
            with node.lock:
                if node.frame is not None:
                    state['img'] = node.frame.copy()
        img = state['img']
        if img is not None:
            g = {n: cv2.getTrackbarPos(n, WIN) for n, _, _ in SLIDERS}
            p = detect.DetectParams(
                roi_top_ratio=g['roi_top_%'] / 100.0, white_s_max=g['white_s_max'],
                white_v_min=g['white_v_min'], yellow_h=(g['yellow_h_lo'], g['yellow_h_hi']),
                yellow_s_min=g['yellow_s_min'], yellow_v_min=g['yellow_v_min'],
                local_contrast=g['local_contrast'], tophat_win=g['tophat_win'],
                tophat_min=g['tophat_min'], tophat_v_min=g['tophat_v_min'],
                tophat_blob_min=g['tophat_blob_min'], min_px_area=g['min_px_area'],
                local_win=max(1, g['local_win']), median_px=g['median_px'],
                tophat_scale=max(10, g['tophat_scale_%']) / 100.0)
            white, yellow = detect.color_masks(img, p)
            view = img.copy()
            if p.min_px_area > 0:      # 면적 필터로 지워진 곳 (필터 끈 마스크 − 켠 마스크) = 회색
                w_all, _ = detect.color_masks(img, dataclasses.replace(p, min_px_area=0))
                view[(w_all > 0) & (white == 0)] = (128, 128, 128)
            view[white > 0] = (0, 255, 0)
            view[yellow > 0] = (0, 0, 255)
            top = int(img.shape[0] * p.roi_top_ratio)
            cv2.line(view, (0, top), (img.shape[1], top), (255, 128, 0), 1)
            cv2.imshow(WIN, np.hstack([img, view]))
        key = cv2.waitKey(30) & 0xFF
        if key in (ord('q'), 27):
            break
        if key == ord(' '):
            state['paused'] = not state['paused']
        if key == ord('p') and img is not None:
            print('# lane_nav.yaml (lane_grid_node)')
            print(f"    roi_top_ratio: {g['roi_top_%'] / 100.0:.2f}")
            print(f"    white_s_max: {g['white_s_max']}\n    white_v_min: {g['white_v_min']}")
            print(f"    yellow_h: [{g['yellow_h_lo']}, {g['yellow_h_hi']}]")
            print(f"    yellow_s_min: {g['yellow_s_min']}\n    yellow_v_min: {g['yellow_v_min']}")
            print(f"    local_contrast: {g['local_contrast']}")
            print(f"    tophat_win: {g['tophat_win']}\n    tophat_min: {g['tophat_min']}")
            print(f"    tophat_v_min: {g['tophat_v_min']}")
            print(f"    tophat_blob_min: {g['tophat_blob_min']}\n    min_px_area: {g['min_px_area']}")
            print(f"    local_win: {max(1, g['local_win'])}\n    median_px: {g['median_px']}")
            print(f"    tophat_scale: {max(10, g['tophat_scale_%']) / 100.0:.2f}")
    cv2.destroyAllWindows()
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
