"""
상자 YOLO 검출 ROS 2 노드 (box_detector_node). 위치 추정(box_pose_node)과 분리한 빠른 검출 전용.

카메라마다(cameras, 기본 head + wrist) 컬러 영상에 OpenVINO YOLO 세그(box_openvino_model)를 돌려
detections.py 형식으로 냄:
  ~/<cam>/detections        std_msgs/String JSON (영상마다, 검출이 없어도). 종류, 점수, bbox, 가운데 픽셀
  ~/<cam>/mask              sensor_msgs/Image mono8 라벨 (검출이 있을 때만). box_pose_node 가 씀
  ~/<cam>/debug/compressed  영상 + 검출 그림 (구독자가 있을 때만)
  ~/state                   라이프사이클 상태 (String, transient local)

필요할 때만 돎: 카메라가 켜져 있고(<cam>_enabled) 그 카메라의 위 토픽 중 하나라도 구독자가 있을 때만
컬러 영상을 구독하고 검출함 (demand_period 마다 확인). 예: 팔을 돌리며 상자를 찾는 노드가
/box_detector_node/wrist/detections 를 구독하면 손목만 돌고, box_pose_node 가 active 면(검출 결과를
구독함) 헤드·손목 모두 돎. 깊이는 안 씀 (depth_switch 가 깊이를 켤 필요 없음).

카메라 켜고 끄기: 파라미터 <cam>_enabled (ros2 param set 가능) 또는 ~/<cam>/enable (std_srvs/SetBool).

라이프사이클 노드: configure 에서 모델 로드, active 일 때만 검출. autostart=true(기본)면 바로 active.
"""
import os
import threading
import time

import rclpy
from rcl_interfaces.msg import SetParametersResult
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.lifecycle import Node, State, TransitionCallbackReturn
from rclpy.qos import DurabilityPolicy, qos_profile_sensor_data, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import String
from std_srvs.srv import SetBool

from .detections import encode
from .detector import Detector
from .images import color_to_bgr, draw_dets, to_jpeg_msg
from .lifecycle_guard import guard_change_state


class Cam:
    """카메라 하나: 토픽, 켜짐, 구독, 발행자."""

    def __init__(self, name, color_topic, enabled):
        self.name = name
        self.color_topic = color_topic
        self.enabled = enabled
        self.sub = None
        self.det_pub = self.mask_pub = self.debug_pub = None
        self.last_run = 0.0                     # 마지막 검출 시각 (monotonic, max_rate 용)
        self.count = 0                          # 검출한 영상 수 (로그용)
        self.group = MutuallyExclusiveCallbackGroup()   # 카메라끼리는 따로 (추론은 infer_lock)

    def demand(self):
        """이 카메라 결과를 받는 구독자 수."""
        return sum(p.get_subscription_count() for p in (self.det_pub, self.mask_pub,
                                                        self.debug_pub) if p is not None)


class BoxDetectorNode(Node):

    def __init__(self):
        super().__init__('box_detector_node')
        guard_change_state(self)            # 잘못된 전환 요청에 죽지 않게
        self.read_params()
        autostart = self.declare_parameter('autostart', True).value
        self.detector = None
        self.cams = {}
        self.pubs = []
        self.timer = None
        self.active = False
        self.infer_lock = threading.Lock()      # OpenVINO 추론 요청은 하나씩
        self.state_pub = self.create_publisher(
            String, '~/state', QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.set_lc('unconfigured')
        self.add_on_set_parameters_callback(self.on_params)
        for name in self.camera_names:          # 서비스는 상태와 상관없이 항상 있음
            self.create_service(SetBool, f'~/{name}/enable',
                                lambda req, res, n=name: self.on_enable(n, req, res))
        if autostart:
            if self.trigger_configure() == TransitionCallbackReturn.SUCCESS:
                self.trigger_activate()
        else:
            self.get_logger().info('unconfigured 로 대기 (configure → activate 하면 검출 시작)')

    def read_params(self):
        def p(name, default):
            if self.has_parameter(name):
                return self.get_parameter(name).value
            return self.declare_parameter(name, default).value

        self.model_dir = p('model_dir', os.path.join(
            os.environ.get('LUCO_MODEL_DIR', '~/luco_ws/model'), 'box_openvino_model'))
        self.device = p('device', 'AUTO')
        self.conf = p('conf', 0.5)
        self.camera_names = [str(c) for c in p('cameras', ['head', 'wrist'])]
        self.max_rate = float(p('max_rate', 0.0))      # 카메라마다 초당 최대 검출 수, 0 = 제한 없음
        self.demand_period = float(p('demand_period', 0.5))
        self.qos = (QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
                    if p('qos_reliable', True) else qos_profile_sensor_data)
        self.camera_params = {}
        for name in self.camera_names:
            ns = '/camera/camera' if name == 'wrist' else f'/{name}/camera'   # 손목: 팀 설정 토픽
            self.camera_params[name] = (p(f'{name}_color_topic', f'{ns}/color/image_raw'),
                                        bool(p(f'{name}_enabled', True)))

    # ---------------- 라이프사이클 ----------------
    def on_configure(self, state: State) -> TransitionCallbackReturn:
        self.read_params()
        try:
            self.detector = Detector(self.model_dir, self.device)
        except (SystemExit, Exception) as e:     # 모델 폴더 없음, openvino 없음 등
            self.get_logger().error(f'모델 로드 실패: {e}')
            return TransitionCallbackReturn.FAILURE
        self.cams = {n: Cam(n, *kw) for n, kw in self.camera_params.items()}
        for cam in self.cams.values():
            cam.det_pub = self.create_publisher(String, f'~/{cam.name}/detections', 5)
            cam.mask_pub = self.create_publisher(Image, f'~/{cam.name}/mask', 5)
            cam.debug_pub = self.create_publisher(CompressedImage,
                                                  f'~/{cam.name}/debug/compressed', 1)
            self.pubs += [cam.det_pub, cam.mask_pub, cam.debug_pub]
        self.set_lc('inactive')
        names = list(self.detector.names.values())
        self.get_logger().info(f'configure: 모델 {self.model_dir} ({names})')
        return TransitionCallbackReturn.SUCCESS

    def on_activate(self, state: State) -> TransitionCallbackReturn:
        self.active = True
        self.timer = self.create_timer(self.demand_period, self.check_demand)
        self.set_lc('active')
        cams = ', '.join(f'{c.name}({c.color_topic}{"" if c.enabled else ", 꺼짐"})'
                         for c in self.cams.values())
        self.get_logger().info(f'활성: {cams}. 결과 구독자가 있는 카메라만 검출')
        self.check_demand()
        return TransitionCallbackReturn.SUCCESS

    def on_deactivate(self, state: State) -> TransitionCallbackReturn:
        self.active = False
        if self.timer is not None:
            self.destroy_timer(self.timer)
            self.timer = None
        for cam in self.cams.values():
            self.unsubscribe(cam)
        self.set_lc('inactive')
        return TransitionCallbackReturn.SUCCESS

    def on_cleanup(self, state: State) -> TransitionCallbackReturn:
        self.release()
        self.set_lc('unconfigured')
        return TransitionCallbackReturn.SUCCESS

    def on_shutdown(self, state: State) -> TransitionCallbackReturn:
        self.active = False
        for cam in self.cams.values():
            self.unsubscribe(cam)
        self.release()
        self.set_lc('finalized')
        return TransitionCallbackReturn.SUCCESS

    def release(self):
        with self.infer_lock:
            self.detector = None
        for pub in self.pubs:
            self.destroy_publisher(pub)
        self.pubs = []
        self.cams = {}

    def set_lc(self, state):
        self.state_pub.publish(String(data=state))

    # ---------------- 켜고 끄기 ----------------
    def on_params(self, params):
        for prm in params:
            for name in self.camera_names:
                if prm.name == f'{name}_enabled':
                    self.set_enabled(name, bool(prm.value))
        return SetParametersResult(successful=True)

    def on_enable(self, name, request, response):
        self.set_parameters([rclpy.parameter.Parameter(f'{name}_enabled', value=request.data)])
        response.success = True
        response.message = f'{name} 검출 {"켬" if request.data else "끔"}'
        return response

    def set_enabled(self, name, enabled):
        params = self.camera_params.get(name)
        if params is not None:
            self.camera_params[name] = (params[0], enabled)
        cam = self.cams.get(name)
        if cam is not None and cam.enabled != enabled:
            cam.enabled = enabled
            self.get_logger().info(f'{name}: 검출 {"켬" if enabled else "끔"}')
            if self.active:
                self.check_demand()

    def check_demand(self):
        """카메라마다: 켜져 있고 결과 구독자가 있으면 컬러 구독, 아니면 끊음 (CPU 쉼)."""
        if not self.active:
            return
        for cam in self.cams.values():
            want = cam.enabled and cam.demand() > 0
            if want and cam.sub is None:
                cam.sub = self.create_subscription(
                    Image, cam.color_topic, lambda msg, c=cam: self.on_image(c, msg), self.qos,
                    callback_group=cam.group)
                self.get_logger().info(f'{cam.name}: 검출 시작 ({cam.color_topic})')
            elif not want and cam.sub is not None:
                self.unsubscribe(cam)
                self.get_logger().info(f'{cam.name}: 검출 쉼 (구독자 없음 또는 꺼짐, '
                                       f'지금까지 {cam.count}장)')

    def unsubscribe(self, cam):
        if cam.sub is not None:
            self.destroy_subscription(cam.sub)
            cam.sub = None

    # ---------------- 검출 ----------------
    def on_image(self, cam, msg):
        if not self.active or not cam.enabled:
            return
        now = time.monotonic()
        if self.max_rate > 0 and now - cam.last_run < 1.0 / self.max_rate:
            return
        cam.last_run = now
        try:
            img = color_to_bgr(msg)
        except ValueError as e:
            self.get_logger().warning(f'{cam.name}: {e}', throttle_duration_sec=10.0)
            return
        with self.infer_lock:
            if self.detector is None:
                return
            dets = self.detector(img, self.conf)
            names = self.detector.names
        cam.count += 1
        text, label = encode(dets, names, cam.name, msg.header.stamp.sec,
                             msg.header.stamp.nanosec, msg.header.frame_id, img.shape)
        cam.det_pub.publish(String(data=text))
        if label is not None:
            h, w = label.shape
            cam.mask_pub.publish(Image(header=msg.header, height=h, width=w, encoding='mono8',
                                       step=w, data=label.tobytes()))
        if cam.debug_pub.get_subscription_count() > 0:
            cam.debug_pub.publish(to_jpeg_msg(CompressedImage, msg.header,
                                              draw_dets(img, dets, names)))


def main(args=None):
    rclpy.init(args=args)
    node = None
    executor = MultiThreadedExecutor(num_threads=3)
    try:
        node = BoxDetectorNode()
        executor.add_node(node)
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.active = False
        executor.shutdown(timeout_sec=1.0)
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
