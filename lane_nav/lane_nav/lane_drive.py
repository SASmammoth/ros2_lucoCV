"""lane_drive: 차선 주행 모듈 (4단계). /lane/path 를 전용 제어기(Nav2 controller_server, RPP)로 따라간다.

  drive.launch.py 가 띄움 (lane_nav.launch.py 와 같이).

  태스크 플래너 규약 (luco3dnav mission.py 와 같음)
    /lane_drive/start   (std_srvs/Trigger)  바로 응답. lane_path_node 를 시작(출발 가상 벽)하고 주행
    /lane_drive/cancel  (std_srvs/Trigger)  현재 목표 취소 → 정지, lane_path_node 정지
    /lane_drive/status  (std_msgs/String, 마지막 값 유지)
        waiting_start -> starting -> running | finishing | stopped: <lane_path_node 이유>
        -> succeeded | failed: <이유>

  흐름
    /lane/path (odom, 자세 = 카메라 쪽) → 자세를 180° 돌려 base_footprint 앞(+x, 라이다 쪽) 기준으로
    → FollowPath 액션 (/lane/follow_path, controller_id LaneFollow) 을 send_rate 로 다시 보냄 (새 경로로 교체)
    → controller_server 가 cmd_vel 을 냄 (RPP allow_reversing: 카메라 쪽 = base_footprint 뒤쪽이라 후진으로 달림)
    /lane/state 가
      RUN / FINISH      → 경로를 계속 보냄
      STOP              → 목표 취소(정지)하고 기다림. hold_timeout 넘게 이어지면 실패
      DONE              → 목표 취소, succeeded
    제어기가 목표를 거부/중단하면(충돌 예상, 진행 없음) retry_delay 뒤 다시. 중단이 clear_time 동안 없으면 정상으로 봄.
    중단이 hold_timeout 넘게 이어지면 실패 (장애물이 비키길 기다림)
"""
import re
import time

from action_msgs.msg import GoalStatus
from nav2_msgs.action import FollowPath
from nav_msgs.msg import Path
import rclpy
from rclpy.action import ActionClient
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String
from std_srvs.srv import Trigger

IDLE, STARTING, RUNNING = 'IDLE', 'STARTING', 'RUNNING'


def flip_path(msg):
    """자세를 z 축으로 180° (q * Rz(180)). 위치는 그대로. front_drive.py 의 /front/plan 과 반대 방향."""
    out = Path()
    out.header = msg.header
    for ps in msg.poses:
        q = ps.pose.orientation
        q.x, q.y, q.z, q.w = q.y, -q.x, q.w, -q.z
        out.poses.append(ps)
    return out


class LaneDrive(Node):
    def __init__(self):
        super().__init__('lane_drive')
        p = self.declare_parameter
        self.wait_start = p('wait_start', True).value
        self.action_name = p('follow_action', '/lane/follow_path').value
        self.controller_id = p('controller_id', 'LaneFollow').value
        self.goal_checker_id = p('goal_checker_id', '').value
        self.path_node = p('lane_path_node', 'lane_path_node').value
        self.send_rate = p('send_rate', 2.0).value              # 새 경로로 목표를 바꾸는 주기 (Hz)
        self.path_timeout = p('path_timeout', 1.0).value        # 경로가 이만큼 안 오면 정지
        self.hold_timeout = p('hold_timeout', 15.0).value       # lane STOP 이 이만큼 이어지면 실패
        self.retry_delay = p('retry_delay', 1.0).value
        self.clear_time = p('clear_time', 3.0).value         # 이만큼 중단이 없으면 막힘 풀림
        self.flip = p('flip_yaw', True).value

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.status_pub = self.create_publisher(String, '/lane_drive/status', latched)
        self.create_subscription(Path, '/lane/path', self.on_path, 5)
        self.create_subscription(String, '/lane/state', self.on_state, latched)
        self.create_service(Trigger, '/lane_drive/start', self.on_start)
        self.create_service(Trigger, '/lane_drive/cancel', self.on_cancel)
        self.follow = ActionClient(self, FollowPath, self.action_name)
        self.path_start = self.create_client(Trigger, f'/{self.path_node}/start')
        self.path_stop = self.create_client(Trigger, f'/{self.path_node}/stop')

        self.mode = IDLE
        self.lane_state, self.lane_text = '', ''
        self.path, self.path_t = None, -1e9
        self.goal = None                # 현재 목표 핸들
        self.goal_seq = 0               # 보낸 목표 번호 (오래된 결과 무시용)
        self.cancel_seq = 0             # 이 번호까지의 목표는 취소된 것 (늦게 수락돼도 바로 취소)
        self.last_send = -1e9
        self.hold_since = None
        self.aborts = 0
        self.block_since = None         # 제어기 중단이 이어진 시작 시각
        self.last_abort = -1e9
        self.retry_at = 0.0
        self.start_t = 0.0
        self.last_status = None
        self.create_timer(0.1, self.tick)
        self.status('waiting_start')
        self.get_logger().info(f'{self.action_name} ({self.controller_id}) 로 /lane/path 를 따라감. '
                               f'{"/lane_drive/start 를 기다림" if self.wait_start else "켜자마자 출발"}')

    @staticmethod
    def now():
        return time.monotonic()

    def status(self, s, warn=False):
        if s == self.last_status:
            return
        self.last_status = s
        self.status_pub.publish(String(data=s))
        if warn:        # rclpy: 한 줄에서 로그 등급을 바꿔 부르면 ValueError -> 따로 호출 (mission.py 와 같음)
            self.get_logger().warn(f'status: {s}')
        else:
            self.get_logger().info(f'status: {s}')

    # ---------------- 입력 ----------------
    def on_path(self, msg):
        self.path = msg
        self.path_t = self.now()

    def on_state(self, msg):
        self.lane_text = msg.data
        self.lane_state = msg.data.split(' ', 1)[0] if msg.data else ''

    def on_start(self, req, res):
        if self.mode != IDLE:
            res.success, res.message = False, '이미 실행 중'
            return res
        missing = [n for n, ok in ((self.action_name, self.follow.server_is_ready()),
                                   (self.path_start.srv_name, self.path_start.service_is_ready()))
                   if not ok]
        if missing:
            res.success, res.message = False, f'없음: {", ".join(missing)}'
            self.status(f'failed: {res.message}', warn=True)
            return res
        self.begin()
        res.success, res.message = True, '출발'
        return res

    def on_cancel(self, req, res):
        if self.mode == IDLE:
            res.success, res.message = True, '실행 중 아님'
            return res
        self.end('failed: 취소됨', warn=True)
        res.success, res.message = True, '취소'
        return res

    # ---------------- 상태 ----------------
    def begin(self):
        self.mode = STARTING
        self.start_t = self.now()
        self.path, self.path_t = None, -1e9
        self.hold_since, self.aborts, self.retry_at = None, 0, 0.0
        self.block_since, self.last_abort = None, -1e9
        self.lane_state = ''
        self.status('starting')
        self.path_start.call_async(Trigger.Request())

    def end(self, text, warn=False, stop_path=True):
        self.cancel_goal()
        if stop_path and self.path_stop.service_is_ready():
            self.path_stop.call_async(Trigger.Request())
        self.mode = IDLE
        self.status(text, warn)

    def tick(self):
        t = self.now()
        if self.mode == IDLE:
            if not self.wait_start and self.follow.server_is_ready() \
                    and self.path_start.service_is_ready():
                self.wait_start = True          # 한 번만
                self.begin()
            return
        if self.mode == STARTING:
            if self.lane_state in ('RUN', 'FINISH'):
                self.mode = RUNNING
            elif t - self.start_t > 5.0:
                self.end(f'failed: lane_path_node 가 RUN 이 안 됨 ({self.lane_text or "상태 없음"})',
                         warn=True)
            return

        st = self.lane_state
        if st == 'DONE':
            self.end('succeeded', stop_path=False)
            return
        if st == 'IDLE':
            self.end('failed: lane_path_node 가 멈춤 (IDLE)', warn=True)
            return
        stale = t - self.path_t > self.path_timeout
        empty = self.path is None or not self.path.poses
        if st == 'STOP' or stale or empty:
            self.cancel_goal()
            self.hold_since = self.hold_since or t
            # 상태는 이유만 (lane_path_node 의 '| len ..' 수치는 매번 바뀌어 상태가 계속 갱신됨)
            why = re.sub(r'\s*\(.*?\)', '', self.lane_text.split('|')[0]).strip() if st == 'STOP' \
                else ('경로가 안 옴' if stale else '빈 경로')
            if t - self.hold_since > self.hold_timeout:
                self.end(f'failed: {self.hold_timeout:.0f}초 넘게 멈춤 ({why})', warn=True)
            else:
                self.status(f'stopped: {why}'[:120])
            return
        self.hold_since = None
        if self.block_since is not None and t - self.last_abort > self.clear_time:
            self.block_since, self.aborts = None, 0      # 한동안 중단 없이 달림 → 막힘 풀림
        if t < self.retry_at:
            return
        if t - self.last_send >= 1.0 / self.send_rate:
            self.send_goal()
        self.status('finishing' if st == 'FINISH' else 'running')

    # ---------------- 제어기 ----------------
    def send_goal(self):
        g = FollowPath.Goal()
        g.path = flip_path(self.path) if self.flip else self.path
        g.controller_id = self.controller_id
        g.goal_checker_id = self.goal_checker_id
        self.goal_seq += 1
        seq = self.goal_seq
        self.last_send = self.now()
        fut = self.follow.send_goal_async(g)
        fut.add_done_callback(lambda f: self.on_goal_response(f, seq))

    def on_goal_response(self, fut, seq):
        handle = fut.result()
        if seq <= self.cancel_seq:          # 수락되기 전에 취소함 → 수락됐으면 바로 취소
            if handle.accepted:
                handle.cancel_goal_async()
            return
        if seq != self.goal_seq:            # 그 사이 새 목표를 보냄 (제어기가 새 경로로 교체)
            return
        if not handle.accepted:
            self.on_abort('제어기가 목표를 거부')
            return
        self.goal = handle
        handle.get_result_async().add_done_callback(lambda f: self.on_result(f, seq))

    def on_result(self, fut, seq):
        if seq != self.goal_seq or seq <= self.cancel_seq or self.mode != RUNNING:
            return
        r = fut.result()
        self.goal = None
        if r.status == GoalStatus.STATUS_SUCCEEDED:
            self.aborts = 0                 # 경로 끝 도착: 새 경로가 오면 다시 보냄
        elif r.status == GoalStatus.STATUS_ABORTED:
            res = r.result
            msg = getattr(res, 'error_msg', '') or f'error_code {getattr(res, "error_code", "?")}'
            self.on_abort(f'제어기 중단: {msg}')

    def on_abort(self, why):
        self.goal = None
        t = self.now()
        self.aborts += 1
        self.last_abort = t
        self.block_since = self.block_since or t
        blocked = t - self.block_since
        self.get_logger().warn(f'{why} ({self.aborts}번째, {blocked:.0f}초째 막힘)')
        if blocked > self.hold_timeout:
            self.end(f'failed: {self.hold_timeout:.0f}초 넘게 막힘 ({why})', warn=True)
        else:
            self.retry_at = self.now() + self.retry_delay
            self.status(f'stopped: {why}'[:120])

    def cancel_goal(self):
        self.cancel_seq = self.goal_seq     # 지금까지 보낸 목표는 모두 취소 대상
        self.last_send = -1e9               # 다시 달릴 때 바로 보냄
        if self.goal is not None:
            self.goal.cancel_goal_async()
            self.goal = None


def main():
    rclpy.init()
    node = LaneDrive()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.cancel_goal()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
