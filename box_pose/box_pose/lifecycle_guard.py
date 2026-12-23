"""
잘못된 라이프사이클 전환 요청에 노드가 죽지 않게 하는 보호.

rclpy(Jazzy)는 지금 상태에서 할 수 없는 전환(예: 이미 inactive 인데 configure)이 ~/change_state 로 오면
예외(RCLError)를 내고, 그 예외가 실행기를 끝내 프로세스가 죽음. 부른 쪽은 '응답 없음'만 보게 됨.
요청이 겹치거나 시간 초과 뒤 다시 보내면 생길 수 있으므로, 그런 요청에는 success=false 로 답함.
"""


def guard_change_state(node):
    """~/change_state 가 지금 할 수 없는 전환이면 success=false 로 답하게 함 (생성자에서 한 번)."""
    service = node._service_change_state
    handle = service.callback

    def on_change_state(request, response):
        want = request.transition
        allowed = [(t[0], t[1]) for t in node._state_machine.available_transitions]
        # rclpy 와 같게: label 이 있으면 label, 없으면 id 로 찾음
        if any(want.label == name if want.label else want.id == i for i, name in allowed):
            return handle(request, response)
        node.get_logger().warning(
            f'전환 요청 무시: 지금 {node._state_machine.current_state[1]} 상태라 '
            f'{want.label or want.id} 를 할 수 없음 (가능: {[name for _, name in allowed]})')
        response.success = False
        return response

    service.callback = on_change_state
