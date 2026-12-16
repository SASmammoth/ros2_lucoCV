"""카메라 장착 보정을 TF 에 넣는 노드 (camera_calib_tf).

robot_state_publisher 의 robot_description(URDF)에서 카메라 관절 각도를 보정값만큼 돌려 다시 넣는다.
→ RViz 의 로봇 모델 · 점군, lane_grid_node, box_pose, 그 밖의 모든 노드가 보정된 TF 를 본다.
계산은 calib_urdf.py (lane_nav corrected_camera 와 같은 회전).

보정값은 check_camera_pose 가 저장한 보정 파일(calib.py, 기본 ~/.ros/lane_nav/camera_calib.yaml).
파일이 바뀌면 자동으로 다시 넣는다. 실행 중에 켜고 끄거나 각도를 바꿀 수 있다 (파일에는 저장 안 함):

    ros2 param set /camera_calib_tf enable false          # 보정 끔 (원래 URDF)
    ros2 param set /camera_calib_tf mount_correction_deg "[-0.35, -3.10]"
    ros2 param set /camera_calib_tf camera_correction_deg "[-0.68, 0.64]"
    ros2 topic echo /camera_calib/applied                 # 지금 TF 에 들어간 값

지금 TF 에 들어간 보정은 /camera_calib/applied (std_msgs/String JSON, transient local) 로 알린다.
lane_grid_node, box_pose 는 이 값이 enabled 면 자체 보정을 하지 않고 (이중 보정 방지),
check_camera_pose 는 이 보정을 되돌린 자세로 잰다.

보정값 재기 (GUI 버튼용, std_srvs/Trigger). check_camera_pose 를 실행한다:
    ~/calibrate         지금 pan 그대로 카메라 보정만 (pan_node 를 켜지 않음, 이전 동작)
    ~/calibrate_camera  각도: pan_node 를 켜서 pan 을 돌려 재고 카메라 보정만 (pan 축 보정은 그대로)
    ~/calibrate_mount   축 + 각도: pan_node 를 켜서 pan 을 돌려 pan 축 보정과 카메라 보정을 같이
  pan_node 가 이미 떠 있으면(차선 주행 / lane_nav.launch.py pan:=control) 그것을 쓰고 끄지 않는다.
  없으면: [arm_release_service] → pan_node 실행 → 뜨면 잰다 → pan_node 종료(SIGINT: 가운데 + 포트 닫음)
  → [arm_acquire_service] → 그 뒤에 결과. pan_node 와 팔은 같은 U2D2 라 팔 드라이버가 포트를 쥐고 있으면
  pan_node 가 바로 꺼진다 (failed). 고정 pan(LucoPanFixed 등)이 camera_pan_joint 를 같이 내면 TF 가 튀므로
  bringup 은 pan_fixed:=false (lane_drive pan_fixed_publish 는 pan_node 가 있는 동안 알아서 멈춤).
  저장되면 위처럼 바로 TF 에 들어간다. 진행 / 결과는 /camera_calib/status:
    running[: 단계] → ok: ... / saved: ... / not_saved: <이유> / failed: <이유>

    ros2 service call /camera_calib_tf/calibrate_mount std_srvs/srv/Trigger
    ros2 topic echo /camera_calib/status

노드가 끝나면(Ctrl-C) 원래 URDF 로 되돌린다. 보정된 URDF 에는 원래 관절 각도를 주석으로 남겨,
노드가 비정상 종료 뒤 다시 떠도 원래 URDF 를 되찾는다.
"""
import json
import os
import signal
import subprocess
import time

from ament_index_python.packages import get_package_share_directory
from rcl_interfaces.msg import Parameter as ParameterMsg
from rcl_interfaces.msg import ParameterType, ParameterValue, SetParametersResult
from rcl_interfaces.srv import GetParameters, SetParameters
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import String
from std_srvs.srv import Trigger

from . import calib
from .calib_urdf import APPLIED_TOPIC, corrected_urdf, original_urdf, STATUS_TOPIC

KEYS = ('camera_correction_deg', 'mount_correction_deg')
# lane_drive 와 같은 pan_node 실행 (check_camera_pose 가 /lane/pan_target 으로 명령)
PAN_CMD = ['ros2', 'run', 'luco_vision', 'pan_node', '--ros-args',
           '-p', 'target_topic:=/lane/pan_target']
# 서비스 → (check_camera_pose 에 줄 -p, pan_node 를 켤지, 이름)
MODES = {
    'calibrate': (['camera_only:=true'], False, '카메라 보정 (지금 pan)'),
    'calibrate_camera': (['fit:=camera'], True, '각도 보정 (pan 돌림)'),
    'calibrate_mount': (['fit:=both'], True, '축 + 각도 보정 (pan 돌림)'),
}


class CameraCalibTf(Node):
    def __init__(self):
        super().__init__('camera_calib_tf')
        p = self.declare_parameter
        self.calib_file = os.path.expanduser(p('calib_file', calib.default_path()).value)
        default_yaml = os.path.join(get_package_share_directory('lane_nav'), 'config',
                                    'lane_nav.yaml')
        self.params_yaml = p('params_file', default_yaml).value   # 보정 파일이 없을 때 기본값
        self.rsp = p('rsp_node', '/robot_state_publisher').value
        self.joints = dict(mount_joint=p('mount_joint', 'camera_pan_joint').value,
                           camera_joint=p('camera_joint', 'head_camera_joint').value,
                           optical_joint=p('optical_joint', 'head_camera_optical_joint').value,
                           base_link=p('base_link', 'base_link').value,
                           # mount_correction_deg 의 기준(base_front)이 base_link 에서 돈 각도
                           mount_frame_yaw_deg=p('mount_frame_yaw_deg', 180.0).value)
        self.file_stamp = self.file_mtime()
        cur = calib.current(self.params_yaml, self.calib_file)
        self.enable = p('enable', True).value
        self.values = {k: [float(v) for v in p(k, cur[k]).value] for k in KEYS}
        self.add_on_set_parameters_callback(self.on_params)

        self.pub = self.create_publisher(
            String, APPLIED_TOPIC, QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.get_cli = self.create_client(GetParameters, f'{self.rsp}/get_parameters')
        self.set_cli = self.create_client(SetParameters, f'{self.rsp}/set_parameters')
        self.original = None            # 보정 전 URDF
        self.dirty = True               # 다시 넣어야 함
        self.pending = None             # (future, 넣으려는 상태)
        self.applied = None             # 마지막으로 넣은 상태
        self.fetching = None
        self.publish_applied({'enabled': False, **self.values})     # 넣기 전에는 꺼져 있음
        self.create_timer(0.2, self.tick)
        self.create_timer(1.0, self.check_file)

        # ~/calibrate*: check_camera_pose 를 실행하고 결과를 /camera_calib/status 로 전달
        self.check_args = list(p('calibrate_args', ['']).value)    # check_camera_pose 에 더 줄 -p
        self.pan_cmd = list(p('pan_node_cmd', PAN_CMD).value)
        self.pan_node_name = p('pan_node_name', 'pan_node').value
        self.pan_start_timeout = p('pan_start_timeout', 10.0).value
        self.arm_timeout = p('arm_service_timeout', 10.0).value
        arm_rel = p('arm_release_service', '').value
        arm_acq = p('arm_acquire_service', '').value
        self.arm_release = self.create_client(Trigger, arm_rel) if arm_rel else None
        self.arm_acquire = self.create_client(Trigger, arm_acq) if arm_acq else None
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.status_pub = self.create_publisher(String, STATUS_TOPIC, latched)
        self.check_topic = '/camera_calib/check_status'     # check_camera_pose → 여기서 전달
        self.create_subscription(String, self.check_topic, self.on_check_status, latched)
        self.check_proc = None
        self.pan_proc = None            # 우리가 켠 pan_node
        self.arm_released = False
        self.mode = None                # 재는 중인 서비스 이름 (MODES), 아니면 None
        self.step, self.step_t, self.step_fut = '', 0.0, None
        self.result = None              # check_camera_pose 결과 (정리가 끝난 뒤 냄)
        self.last_status = ''
        # 차선 주행 중에는 안 잼 (lane_path_node 가 같은 /lane/pan_target 으로 pan 을 돌리고 로봇이 움직임)
        self.lane_status = ''
        self.create_subscription(String, '/lane_drive/status', self.on_lane_status, latched)
        for name in MODES:
            self.create_service(Trigger, f'~/{name}',
                                lambda req, res, n=name: self.on_calibrate(n, res))
        self.create_timer(0.2, self.tick_calibrate)
        self.get_logger().info(f'보정 파일 {self.calib_file}, {self.describe()}')

    def describe(self):
        return (f'enable={self.enable} camera_correction_deg={self.values[KEYS[0]]} '
                f'mount_correction_deg={self.values[KEYS[1]]}')

    def file_mtime(self):
        try:
            return os.stat(self.calib_file).st_mtime_ns
        except OSError:
            return None

    def on_params(self, params):
        for prm in params:
            if prm.name in KEYS:
                v = list(prm.value or [])
                if len(v) != 2:
                    return SetParametersResult(successful=False, reason='[a, b] 두 값')
                self.values[prm.name] = [float(x) for x in v]
                self.dirty = True
            elif prm.name == 'enable':
                self.enable = bool(prm.value)
                self.dirty = True
        return SetParametersResult(successful=True)

    def check_file(self):
        """check_camera_pose 가 새로 저장하면 그 값으로 (파라미터도 같이 바꿈)."""
        stamp = self.file_mtime()
        if stamp == self.file_stamp:
            return
        self.file_stamp = stamp
        cur = calib.current(self.params_yaml, self.calib_file)
        self.get_logger().info(f'보정 파일 바뀜: {cur}')
        self.set_parameters([Parameter(k, value=[float(v) for v in cur[k]]) for k in KEYS])

    # ---------------- 보정값 재기 (~/calibrate*) ----------------
    def on_lane_status(self, msg):
        self.lane_status = msg.data

    def lane_driving(self):
        s = self.lane_status
        return bool(s) and s != 'waiting_start' and not s.startswith(('succeeded', 'failed'))

    def on_calibrate(self, name, response):
        if self.mode is not None:
            response.success, response.message = False, '이미 재는 중 (/camera_calib/status)'
            return response
        if self.lane_driving():
            response.success = False
            response.message = f'차선 주행 중 ({self.lane_status}): 끝나거나 취소한 뒤에'
            return response
        args, want_pan, title = MODES[name]
        self.mode, self.result = name, None
        self.get_logger().info(f'보정값 재기 시작: {title}')
        if not want_pan:
            self.next_step('check')
        elif self.pan_running():
            self.get_logger().info(f'{self.pan_node_name} 이 이미 떠 있음 → 그대로 씀 (끄지 않음)')
            self.next_step('check')
        elif self.arm_release is not None:
            self.publish_status('running: 팔 U2D2 해제')
            self.next_step('arm_release', self.arm_release.call_async(Trigger.Request()))
        else:
            self.spawn_pan()
        if self.mode is None:                   # 바로 실패 (실행 못 함)
            response.success, response.message = False, self.last_status
            return response
        response.success = True
        response.message = f'{title} 시작 (결과: /camera_calib/status, 약 15~40 초)'
        return response

    def next_step(self, step, fut=None):
        self.step, self.step_t, self.step_fut = step, time.monotonic(), fut
        if step == 'check':
            self.run_check()

    def pan_running(self):
        return self.pan_node_name in [n for n, _ in self.get_node_names_and_namespaces()]

    def spawn_pan(self):
        self.get_logger().info('pan_node 실행: ' + ' '.join(self.pan_cmd))
        try:
            self.pan_proc = subprocess.Popen(self.pan_cmd, start_new_session=True)
        except OSError as e:
            self.finish(f'failed: pan_node 실행 실패 ({e})')
            return
        self.publish_status('running: pan_node 켜는 중')
        self.next_step('pan_wait')

    def run_check(self):
        args = MODES[self.mode][0]
        cmd = ['ros2', 'run', 'lane_nav', 'check_camera_pose', '--ros-args',
               '-p', f'calib_file:={self.calib_file}',
               '-p', f'params_file:={self.params_yaml}',
               '-p', f'status_topic:={self.check_topic}']
        for a in args + self.check_args:
            if a:
                cmd += ['-p', a]
        try:
            self.check_proc = subprocess.Popen(cmd, start_new_session=True)
        except OSError as e:
            self.finish(f'failed: check_camera_pose 실행 실패 ({e})')
            return
        self.publish_status('running: 재는 중')
        self.get_logger().info('check_camera_pose: ' + ' '.join(cmd))

    def on_check_status(self, msg):
        if self.check_proc is not None and not msg.data.startswith('running'):
            self.result = msg.data              # 우리가 실행한 것만, 정리가 끝난 뒤 냄

    def tick_calibrate(self):
        if self.mode is None:
            return
        t = time.monotonic() - self.step_t
        if self.step == 'arm_release':
            ok = self.service_done(t)
            if ok is None:
                return
            if not ok:
                self.finish('failed: 팔 U2D2 해제 실패')
                return
            self.arm_released = True
            self.spawn_pan()
        elif self.step == 'pan_wait':
            if self.pan_proc.poll() is not None:
                self.pan_proc = None
                self.cleanup('failed: pan_node 가 바로 꺼짐 (U2D2 를 팔 드라이버 등이 쓰는지 확인)')
            elif self.pan_running():
                self.next_step('check')
            elif t > self.pan_start_timeout:
                self.cleanup(f'failed: pan_node 가 {self.pan_start_timeout:.0f}초 안에 안 뜸')
        elif self.step == 'check':
            if self.check_proc is not None and self.check_proc.poll() is None:
                if self.pan_proc is not None and self.pan_proc.poll() is not None:
                    self.stop_proc(self.check_proc)
                    self.result = 'failed: 재는 중에 pan_node 가 꺼짐 (U2D2 / 모터 확인)'
                return
            code = self.check_proc.returncode if self.check_proc is not None else None
            self.check_proc = None
            self.cleanup(self.result or
                         f'failed: check_camera_pose 가 결과 없이 끝남 (종료 코드 {code})')
        elif self.step == 'pan_exit':
            if self.pan_proc is not None and self.pan_proc.poll() is None:
                if t > 5.0:
                    self.stop_proc(self.pan_proc, signal.SIGKILL)
                return
            self.pan_proc = None
            if self.arm_released and self.arm_acquire is not None:
                self.publish_status('running: 팔 U2D2 다시 잡기')
                self.next_step('arm_acquire', self.arm_acquire.call_async(Trigger.Request()))
            else:
                self.arm_released = False
                self.finish(self.result)
        elif self.step == 'arm_acquire':
            ok = self.service_done(t)
            if ok is None:
                return
            self.arm_released = False
            self.finish(self.result if ok else 'failed: 팔 U2D2 다시 잡기 실패 (팔 확인). '
                        f'재기 결과: {self.result}')

    def service_done(self, t):
        """Trigger 응답: True / False, 아직이면 None."""
        if self.step_fut.done():
            r = self.step_fut.result()
            return r is not None and r.success
        return False if t > self.arm_timeout else None

    def cleanup(self, result):
        """재기 끝: 우리가 켠 pan_node 를 끄고(가운데로) 팔을 다시 잡은 뒤 결과를 냄."""
        self.result = result
        if self.pan_proc is None and not self.arm_released:
            self.finish(result)
            return
        if self.pan_proc is not None:
            self.publish_status('running: pan 가운데로, pan_node 끄는 중')
            self.stop_proc(self.pan_proc)
        self.next_step('pan_exit')

    def finish(self, result):
        self.mode, self.step = None, ''
        self.publish_status(result)

    def publish_status(self, text):
        self.last_status = text
        self.status_pub.publish(String(data=text))
        if not text.startswith('running'):
            self.get_logger().info(f'보정값 재기: {text}')

    @staticmethod
    def stop_proc(proc, sig=signal.SIGINT):
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                pass

    def stop_check(self):
        """종료할 때: check_camera_pose 와 우리가 켠 pan_node 를 끔 (SIGINT: 가운데 + 포트 닫음)."""
        self.stop_proc(self.check_proc)
        self.stop_proc(self.pan_proc)

    # ---------------- robot_state_publisher ----------------
    def tick(self):
        if self.original is None:
            self.fetch()
            return
        if self.pending is not None:
            fut, state = self.pending
            if not fut.done():
                return
            self.pending = None
            res = fut.result()
            if res is not None and res.results and res.results[0].successful:
                self.applied = state
                self.publish_applied(state)
                self.get_logger().info(f'TF 에 넣음: {self.describe_state(state)}')
            else:
                why = res.results[0].reason if res is not None and res.results else '응답 없음'
                self.get_logger().error(f'robot_description 설정 실패: {why}')
                self.dirty = True
            return
        if self.dirty and self.set_cli.service_is_ready():
            self.dirty = False
            state = {'enabled': self.enable, **{k: list(self.values[k]) for k in KEYS}}
            try:
                xml = (corrected_urdf(self.original, state[KEYS[0]], state[KEYS[1]],
                                      **self.joints) if state['enabled'] else self.original)
            except (KeyError, ValueError) as e:
                self.get_logger().error(f'URDF 보정 실패: {e}', throttle_duration_sec=10.0)
                return
            self.pending = (self.set_cli.call_async(self.request(xml)), state)

    def fetch(self):
        if self.fetching is not None:
            if not self.fetching.done():
                return
            res, self.fetching = self.fetching.result(), None
            text = res.values[0].string_value if res is not None and res.values else ''
            if not text:
                self.get_logger().warn(f'{self.rsp} 의 robot_description 이 비어 있음',
                                       throttle_duration_sec=10.0)
                return
            self.original, was = original_urdf(text)
            self.get_logger().info('robot_description 받음'
                                   + (' (이미 보정돼 있어 원래 각도로 되찾음)' if was else ''))
            return
        if self.get_cli.service_is_ready():
            self.fetching = self.get_cli.call_async(GetParameters.Request(
                names=['robot_description']))
        else:
            self.get_logger().info(f'{self.rsp} 기다리는 중', throttle_duration_sec=10.0)

    @staticmethod
    def request(xml):
        value = ParameterValue(type=ParameterType.PARAMETER_STRING, string_value=xml)
        return SetParameters.Request(parameters=[ParameterMsg(name='robot_description',
                                                              value=value)])

    @staticmethod
    def describe_state(state):
        if not state['enabled']:
            return '끔 (원래 URDF)'
        return f'camera {state[KEYS[0]]}, mount {state[KEYS[1]]}'

    def publish_applied(self, state):
        """지금 TF 에 들어간 보정 (enabled false 면 원래 URDF)."""
        data = {'enabled': bool(state['enabled']), **{k: list(state[k]) for k in KEYS},
                'calib_file': self.calib_file}
        self.pub.publish(String(data=json.dumps(data)))

    def restore(self):
        """끝날 때 원래 URDF 로 (최대 2초)."""
        if self.original is None or not self.set_cli.service_is_ready():
            return
        fut = self.set_cli.call_async(self.request(self.original))
        rclpy.spin_until_future_complete(self, fut, timeout_sec=2.0)
        self.publish_applied({'enabled': False, **self.values})
        self.get_logger().info('원래 URDF 로 되돌림' if fut.done() else '되돌리기 응답 없음')


def main():
    # Ctrl-C 뒤에도 서비스를 부를 수 있게 rclpy 의 신호 처리를 끄고 KeyboardInterrupt 로 받음
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = CameraCalibTf()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.stop_check()
        try:
            node.restore()
        except Exception:               # 종료 중이라 실패해도 그냥 끝냄
            pass
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
