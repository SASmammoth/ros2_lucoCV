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

## 테스트용 카메라 노드

realsense-ros 없이 웹캠이나 동영상 파일을 `/camera/camera/color/image_raw`로 발행합니다
(빌드 후 `source install/setup.bash` 필요). realsense-ros와 토픽 이름이 같으므로 동시에 켜지 마세요.

```bash
ros2 run luco_vision camera_node                                     # /dev/video0
ros2 run luco_vision camera_node --ros-args -p source:=/경로/영상.mp4
ros2 run rqt_image_view rqt_image_view                               # 영상 보기
```

`width`, `height`, `fps`, `topic`, `frame_id` 파라미터도 바꿀 수 있습니다.

## 로봇 PC(luco)와 원격 통신

로봇 PC와 개발 PC **양쪽 터미널에서** `luco_net.sh`를 `source`합니다
(CycloneDDS, `ROS_DOMAIN_ID=79`). 기본 IP는 로봇 `192.168.0.68`, 개발 PC `192.168.0.102`이고,
다르면 `LUCO_ROBOT_IP`, `LUCO_PC_IP`를 먼저 `export`합니다.

```bash
source /opt/ros/jazzy/setup.bash
source ~/luco_ws/src/lucoCV/luco_vision/scripts/luco_net.sh   # 경로는 받은 위치에 맞게

# 로봇 PC
ros2 launch realsense2_camera rs_launch.py enable_depth:=false rgb_camera.color_profile:=640x480x15
# 개발 PC (목록에서 compressed 토픽 선택)
ros2 run rqt_image_view rqt_image_view
```

## 폴더 구성

```
luco_vision/
├── tools/
│   ├── *_lib.py        미션별 판정 로직
│   ├── *_live.py       카메라·사진 테스트 도구
│   ├── paths.py        모델 경로
│   └── explore_*.py    알고리즘 개발용 셀 노트북 (VS Code # %%)
├── scripts/luco_net.sh 로봇 PC 원격 통신 환경 설정
├── config/dds/         CycloneDDS 설정
└── luco_vision/        ROS 2 패키지 (camera_node.py: 테스트용 카메라 노드)
intrinsics_1920x1080.txt   D435 컬러 카메라 내부 파라미터
```
