"""
다이나믹셀 검색: 포트 / 통신속도 / 프로토콜 / ID 를 모두 훑어서 찾는다.

모터는 움직이지 않는다. 검색 후 원하면 LED 를 하나씩 켜서 어느 모터인지 확인한다.

    python dxl_scan.py                 # /dev/ttyUSB* 전체
    python dxl_scan.py --port <경로>
"""

import argparse
import glob

from dynamixel_sdk import COMM_SUCCESS, PacketHandler, PortHandler

BAUDS = [57600, 1000000, 115200, 9600, 2000000, 3000000, 4000000]
MODELS = {29: 'MX-28', 30: 'MX-28(2.0)', 310: 'MX-64', 311: 'MX-64(2.0)',
          320: 'MX-106', 321: 'MX-106(2.0)'}
LED_ADDR = {1.0: 25, 2.0: 65}


def scan(port, proto):
    """현재 통신속도에서 응답하는 {id: model} 을 반환."""
    packet = PacketHandler(proto)
    if proto == 2.0:
        data, _ = packet.broadcastPing(port)
        return {i: v[0] for i, v in data.items()}
    found = {}
    for dxl_id in range(253):  # 1.0 은 하나씩 ping
        model, result, _ = packet.ping(port, dxl_id)
        if result == COMM_SUCCESS:
            found[dxl_id] = model
    return found


def main():
    """검색 후 LED 확인."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', help='생략하면 /dev/ttyUSB* 전체')
    args = ap.parse_args()

    ports = [args.port] if args.port else sorted(glob.glob('/dev/ttyUSB*'))
    if not ports:
        raise SystemExit('/dev/ttyUSB* 가 없음: U2D2 USB 연결 확인')

    results = []  # (포트, baud, proto, id, model)
    for name in ports:
        port = PortHandler(name)
        try:
            port.openPort()
        except OSError as e:
            print(f'{name}: 열기 실패 ({e})')
            continue
        for baud in BAUDS:
            port.setBaudRate(baud)
            for proto in (2.0, 1.0):
                print(f'검색 중: {name} {baud}bps protocol {proto}', flush=True)
                for dxl_id, model in scan(port, proto).items():
                    print(f'  >> ID {dxl_id}  {MODELS.get(model, model)}')
                    results.append((name, baud, proto, dxl_id, model))
        port.closePort()

    print('\n=== 결과 ===')
    if not results:
        print('응답 없음: 모터 전원(12V), 케이블(TTL/RS485 포트), ID 중복을 확인')
        return
    for name, baud, proto, dxl_id, model in results:
        print(f'port={name} baud={baud} protocol={proto} id={dxl_id} '
              f'model={MODELS.get(model, model)}')

    if input('\nLED 로 위치를 확인할까요? [y/N] ').strip().lower() != 'y':
        return
    for name, baud, proto, dxl_id, _ in results:
        port = PortHandler(name)
        port.openPort()
        port.setBaudRate(baud)
        packet = PacketHandler(proto)
        packet.write1ByteTxRx(port, dxl_id, LED_ADDR[proto], 1)
        input(f'ID {dxl_id} LED 켜짐. 확인 후 Enter ')
        packet.write1ByteTxRx(port, dxl_id, LED_ADDR[proto], 0)
        port.closePort()


if __name__ == '__main__':
    main()
