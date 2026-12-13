"""
MX-64 카메라 틸트 수동 조작 (Protocol 1.0 / 2.0 자동 판별).

시작 위치를 기준으로 ±LIMIT_DEG 안에서만 움직인다.

    python dxl_tilt.py --port <경로> --baud 57600 --id 1

    w / s : 위 / 아래 (방향은 장착에 따라 반대일 수 있음)
    c     : 시작 위치로
    o     : 토크 OFF 후 종료 (카메라를 손으로 받칠 것)
    q     : 토크 유지한 채 종료
"""

import argparse
import time

from dynamixel_sdk import COMM_SUCCESS, PacketHandler, PortHandler

TICKS_PER_DEG = 4096 / 360
LIMIT_DEG = 30
STEP_DEG = 5


class Tilt:
    """모터 한 개의 위치 제어."""

    def __init__(self, port_name, baud, dxl_id):
        """포트를 열고 프로토콜을 판별한다."""
        self.id = dxl_id
        self.port = PortHandler(port_name)
        if not (self.port.openPort() and self.port.setBaudRate(baud)):
            raise SystemExit('포트 열기 실패')
        for proto in (2.0, 1.0):
            self.packet = PacketHandler(proto)
            _, result, _ = self.packet.ping(self.port, dxl_id)
            if result == COMM_SUCCESS:
                self.proto = proto
                return
        raise SystemExit('모터 응답 없음: dxl_scan.py 로 port/baud/id 확인')

    def _io(self, fn, *args):
        # 패킷이 가끔 깨질 수 있어 재시도 (읽기/같은 값 쓰기라 반복해도 안전)
        for attempt in range(1, 6):
            out = fn(self.port, self.id, *args)
            result, error = out[-2], out[-1]
            if result == COMM_SUCCESS:
                break
            print(f'통신 재시도 {attempt}/5: {self.packet.getTxRxResult(result)}')
            time.sleep(0.02)
        else:
            raise RuntimeError(self.packet.getTxRxResult(result))
        if error:
            print('모터 에러:', self.packet.getRxPacketError(error))
        return out[0]

    def position(self):
        """현재 위치 (tick)."""
        if self.proto == 1.0:
            return self._io(self.packet.read2ByteTxRx, 36)
        pos = self._io(self.packet.read4ByteTxRx, 132)
        return pos - (1 << 32) if pos >= (1 << 31) else pos

    def limits(self):
        """모터에 저장된 (최소, 최대) 위치."""
        if self.proto == 1.0:
            lo = self._io(self.packet.read2ByteTxRx, 6)
            hi = self._io(self.packet.read2ByteTxRx, 8)
        else:
            lo = self._io(self.packet.read4ByteTxRx, 52)
            hi = self._io(self.packet.read4ByteTxRx, 48)
        return lo, hi

    def goto(self, pos):
        """목표 위치 명령."""
        if self.proto == 1.0:
            self._io(self.packet.write2ByteTxRx, 30, pos)
        else:
            self._io(self.packet.write4ByteTxRx, 116, pos)

    def torque(self, on):
        """토크 ON/OFF."""
        self._io(self.packet.write1ByteTxRx, 24 if self.proto == 1.0 else 64, int(on))

    def start(self):
        """느린 속도를 설정하고 현재 위치에서 토크를 건다. 시작 위치를 반환."""
        if self.proto == 1.0:
            lo, hi = self.limits()
            if lo == hi or (lo, hi) == (4095, 4095):
                raise SystemExit(f'관절 모드가 아님 (angle limit {lo}, {hi}): 설정 변경 필요')
            self._io(self.packet.write2ByteTxRx, 32, 60)  # 약 7rpm
        else:
            if self._io(self.packet.read1ByteTxRx, 11) != 3:
                input('위치 제어 모드로 바꿉니다. 카메라를 받치고 Enter ')
                self.torque(False)
                self._io(self.packet.write1ByteTxRx, 11, 3)
            self._io(self.packet.write4ByteTxRx, 112, 30)  # 약 7rpm
        home = self.position()
        self.goto(home)  # 토크를 켤 때 튀지 않도록 목표 = 현재
        self.torque(True)
        return home


def main():
    """키 입력으로 틸트."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', default='/dev/ttyUSB0')
    ap.add_argument('--baud', type=int, default=57600)
    ap.add_argument('--id', type=int, required=True)
    args = ap.parse_args()

    tilt = Tilt(args.port, args.baud, args.id)
    home = tilt.start()
    lo, hi = tilt.limits()
    span = round(LIMIT_DEG * TICKS_PER_DEG)
    lo, hi = max(lo, home - span), min(hi, home + span)
    goal = home
    print(f'protocol {tilt.proto}, 시작 위치 {home}, 범위 {lo}~{hi}')

    step = round(STEP_DEG * TICKS_PER_DEG)
    while True:
        cmd = input('[w/s/c/o/q] + Enter: ').strip().lower()
        if cmd == 'q':
            break
        if cmd == 'o':
            input('카메라를 손으로 받치고 Enter ')
            tilt.torque(False)
            break
        if cmd in ('w', 's', 'c'):
            goal = home if cmd == 'c' else goal + (step if cmd == 'w' else -step)
            goal = max(lo, min(hi, goal))
            tilt.goto(goal)
        print(f'목표 {goal}, 현재 {tilt.position()} '
              f'({(goal - home) / TICKS_PER_DEG:+.1f} deg)')
    tilt.port.closePort()


if __name__ == '__main__':
    main()
