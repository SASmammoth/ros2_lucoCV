# luco_vision

구조 로봇의 비전 미션 코드입니다. Intel RealSense D435 컬러 영상(1920×1080)으로
아래 네 가지를 판정합니다.

| 미션 | 하는 일 | 모델 | 코드 |
|---|---|---|---|
| 원형 표적 (Concentric Cs) | 링마다 뚫린 방향을 8방향으로 판정 | 세그 | `ring_lib.py` |
| 회전 원판 | 원판이 시계(CW) / 반시계(CCW) 중 어느 쪽으로 도는지 판정 | 세그 | `rot_lib.py` |
| QR | 스티커 위 QR 판독 | 세그 + WeChat QR | `qr_lib.py` |
| 하즈맷 표지판 | 표지판 15종 분류 | detect | `hazmat_lib.py` |

YOLO 세그 모델로 대상의 위치(폴리곤)를 찾고, 실제 판정은 OpenCV로 합니다.
한 프레임 결과는 흔들릴 수 있어서 미션마다 여러 프레임을 모아 확정합니다
(다수결, 회전은 각도 추세).

상자 모델(`box_openvino_model`, supply_box / victim_box)은 모델 묶음에 들어 있지만
판정 코드는 아직 없습니다.

## 설치

ROS 2 Jazzy 워크스페이스(예: `~/luco_ws`)의 `src` 안에 폴더를 하나 만들어 받습니다.

```bash
cd ~/luco_ws/src
git clone https://github.com/SASmammoth/ros2_lucoCV.git lucoCV
cd ~/luco_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-select luco_vision
```

Python 패키지: `ultralytics`, `openvino`, `opencv-contrib-python`, `pyrealsense2`, `numpy`
(OpenCV는 `opencv-contrib-python` 하나만 설치해야 WeChat QR을 쓸 수 있습니다)

## 모델 받기

모델은 저장소에 넣지 않고 [Releases](https://github.com/SASmammoth/ros2_lucoCV/releases/latest)에
`luco_model.zip` 하나로 올려 둡니다. `~/luco_ws`에 풀면 코드가 기본으로 찾는 위치에 들어갑니다.

```bash
cd ~/luco_ws
wget https://github.com/SASmammoth/ros2_lucoCV/releases/latest/download/luco_model.zip
unzip -o luco_model.zip     # → ~/luco_ws/model/
```

```
~/luco_ws/model/
├── seg_openvino_model/      세그: 원형 표적 / 회전 원판 / QR
├── hazmat_openvino_model/   하즈맷 detect
├── box_openvino_model/      세그: 상자 (supply_box / victim_box)
└── wechat/                  WeChat QR 판독 모델
```

다른 위치에 두었다면 `export LUCO_MODEL_DIR=/경로/model` 로 바꾸거나 실행할 때
`--weights` 옵션으로 직접 지정합니다. 경로는 `luco_vision/tools/paths.py` 한 곳에서 관리합니다.

## 실행

```bash
cd ~/luco_ws/src/lucoCV/luco_vision/tools

python all_live.py --source cam                 # 네 미션 동시에 (D435 실시간)
python all_live.py --source cam --only ring,qr  # 일부만
python ring_live.py --source 사진.jpg           # 미션 하나만, 사진 한 장
python hazmat_live.py --source 폴더/            # 폴더 (라벨이 있으면 채점까지)
```

`ring_live.py`, `rot_live.py`, `qr_live.py`, `hazmat_live.py`도 같은 방식입니다.
스크립트는 `tools/` 안에서 실행해야 합니다 (같은 폴더의 `*_lib.py`를 바로 import).

| 키 | 동작 |
|---|---|
| `q` / `ESC` | 종료 |
| `space` | 일시정지 / 재개 |
| `r` | 다수결·추적 초기화 |
| `s` | 현재 프레임과 결과 저장 |
| `n` / `p` | 사진 모드에서 다음 / 이전 |
| `1` `2` `3` `4` | (all_live) 원형 표적 / 회전 원판 / QR / 하즈맷 켜기·끄기 |
| `m` | 원형 표적 방향 기준 전환 (이미지 ↔ 탭) |

각도는 이미지 기준입니다: 0° = 오른쪽, 시계방향이 +.

## 탐지 미션 노드 (victim_box_node)

`all_live.py`를 ROS 2 라이프사이클 노드로 옮긴 것입니다. 판정 코드(`AllJudge`)와 화면(`compose`)은
`all_live.py`를 그대로 불러 쓰므로 결과가 같고, 입력만 카메라 직접 대신 영상 토픽입니다.

ultralytics가 들어 있는 venv python으로 실행합니다 (launch가 `~/venvs/vision` → `~/venvs/yolo_train`
순서로 찾음, 다른 곳이면 `python:=<경로>`). venv는 `--system-site-packages`가 아니어도 됩니다
(ROS `setup.bash`를 source 한 터미널이면 rclpy는 `PYTHONPATH`로 보임).

```bash
ros2 launch luco_vision victim_box.launch.py                       # 바로 계속 판정 (all_live 처럼)
ros2 launch luco_vision victim_box.launch.py autostart:=inactive   # 모델만 올리고 /victim_box/start 대기
ros2 launch luco_vision victim_box.launch.py missions:=ring,qr image_topic:=/head/camera/color/image_raw
```

- 라이프사이클: configure = 모델 로드 (약 3초), activate = 영상 구독 + 판정, deactivate = 구독 끊음.
  `ros2 lifecycle set /victim_box_node activate` 등으로 직접 바꿔도 됩니다.
- 화면: `/victim_box/debug/image/compressed` (all_live 화면, 구독자가 있을 때만). 모니터(luco_monitor)
  큰 칸 `VIEW` → `VISION`, `AUTO`면 노드가 active일 때 자동으로 바뀜. `show:=true`면 그 PC에 cv2 창도.
- 결과: 노드 로그 (`RING 확정: L1:U L2:UL L3:R` 등), `/victim_box/result` (한 줄), 모니터 로그 칸.
- 파라미터: `config/victim_box.yaml` (all_live 옵션과 같은 이름).
- 해상도: 노드가 active인 동안만 `depth_switch_node`가 손목 카메라 컬러를 1920x1080x15로 올리고, 비활성이 되면
  3초 뒤 원래 해상도로 되돌립니다 (전환 때 영상이 1~3초 끊김). 노드는 폭이 `want_width`(1920)인 영상이 올 때까지
  판정을 미루고, `want_width_wait`(8초)가 지나면 경고 후 그대로 진행합니다. 1080p 영상이 7초 안에 안 오면
  원래 해상도로 되돌립니다. 카메라의 `enable_color`를 손으로 껐다 바로 켜지 마세요 (드라이버가 멈출 수 있음). 웹캠·헤드 카메라·bag으로 돌릴 때는
  `want_width: 0`. `depth_switch_node`는 `lane_nav` / `box_pose` launch가 손목 카메라와 함께 띄웁니다.

### 태스크 플래너 연동

`luco_taskplanner` `Job` 규약 (`lane_drive`와 같음). 시작하면 비활성이어도 스스로 활성으로 바꾸고,
끝나면(성공 / 실패 / 취소) 다시 비활성으로 돌아갑니다.

| 이름 | 종류 | 내용 |
|---|---|---|
| `/victim_box/start` | Trigger | `missions` 파라미터의 미션 전부 |
| `/victim_box/<ring\|rot\|qr\|hazmat>/start` | Trigger | 그 미션 하나만 |
| `/victim_box/cancel` | Trigger | 지금 작업 취소 |
| `/victim_box/reset` | Trigger | 다수결 · 트래커 초기화 (all_live의 `r` 키) |
| `/victim_box/status` | String (마지막 값 유지) | `waiting_start` → `starting` → `running: ...` → `succeeded: RING L1:U ... \| QR '...'` / `failed: <이유>` |
| `/victim_box_node/state` | String (마지막 값 유지) | 라이프사이클 상태 (모니터용) |

확정 기준: 원형 표적 = 다수결 창(`vote`)이 차고 level마다 득표율 ≥ `ring_ratio`, 회전 = `RotTracker` DONE
(TIMEOUT이면 실패), QR = `QRVoter` 확정, 하즈맷 = 확정 목록이 `hazmat_settle`초 동안 그대로.
`timeout`초 안에 다 못 하면 `failed` (확정된 것은 같이 적음). 플래너 단계 이름은 `planner_stage`
(기본 `VICTIM_BOX`, 이 단계를 나가면 작업을 끝냄). `luco_taskplanner`의 `VICTIM_BOX` 단계가 이미
같은 이름을 쓰므로 플래너를 고치지 않아도 연결됩니다:

```python
'VICTIM_BOX': [Job('/victim_box/start', '/victim_box/status', '/victim_box/cancel', 180.0)],
```

## 테스트용 카메라 노드

realsense-ros 없이 웹캠이나 동영상 파일을 `/camera/camera/color/image_raw`로 발행합니다
(빌드 후 `source install/setup.bash` 필요). realsense-ros와 토픽 이름이 같으므로 동시에 켜지 마세요.

```bash
ros2 run luco_vision camera_node                                     # /dev/video0
ros2 run luco_vision camera_node --ros-args -p source:=/경로/영상.mp4
ros2 run rqt_image_view rqt_image_view                               # 영상 보기
```

`width`, `height`, `fps`, `topic`, `frame_id` 파라미터도 바꿀 수 있습니다.

## 폴더 구성

```
luco_vision/
├── tools/
│   ├── *_lib.py        미션별 판정 로직
│   ├── *_live.py       카메라·사진 테스트 도구
│   ├── paths.py        모델 경로
│   (explore_*.py 개발용 노트북은 ../dev/ 로 분리)
└── luco_vision/        ROS 2 패키지 (camera_node.py: 테스트용 카메라 노드)
intrinsics_1920x1080.txt   D435 컬러 카메라 내부 파라미터
```
