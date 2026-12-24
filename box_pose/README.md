# box_pose

YOLO 세그 마스크 + 정렬 깊이 + TF 로 바닥 위 상자의 (x, y, θ)와 꼭짓점 8개를 `base_link` 기준으로 추정.

노드 두 개:

| 노드 | 하는 일 |
|---|---|
| `box_detector_node` | YOLO 검출만 (빠름). 카메라마다 결과 구독자가 있을 때만 돎. 상자 찾기(팔 360° 탐색 등)에 그대로 씀 |
| `box_pose_node` | 위치 추정. 모델을 안 읽고 `box_detector_node` 의 마스크 + 같은 시각의 깊이로 맞춤 |

## 검출 노드 `box_detector_node`

카메라(`cameras`, 기본 `head`, `wrist`)마다:

| 토픽 | 형식 | 뜻 |
|---|---|---|
| `/box_detector_node/<cam>/detections` | `std_msgs/String` JSON | 영상마다 (검출이 없어도). 종류, 점수, bbox, 가운데 픽셀, 넓이 |
| `/box_detector_node/<cam>/mask` | `sensor_msgs/Image` mono8 | 픽셀 값 = `dets[].index` (0 = 없음). 검출이 있을 때만 |
| `/box_detector_node/<cam>/debug/compressed` | JPEG | 영상 + 검출 그림 (구독자가 있을 때만) |

```json
{"stamp": 1797839378.25, "sec": 1797839378, "nanosec": 253919145, "frame_id": "wrist_d435_color_optical_frame",
 "camera": "wrist", "width": 640, "height": 480, "mask": true,
 "dets": [{"index": 1, "class_id": 1, "class_name": "01_victim_box", "score": 0.96,
           "bbox": [296, 42, 610, 470], "center": [452.1, 251.3], "area": 108741}]}
```

- **필요할 때만 검출**: 카메라가 켜져 있고 그 카메라의 위 토픽 중 하나라도 구독자가 있을 때만 컬러를 구독하고
  YOLO 를 돌림 (`demand_period` 마다 확인). 상자를 찾는 노드가 `/box_detector_node/wrist/detections` 를
  구독하면 손목만 돌고, `box_pose_node` 가 active 면 헤드·손목 모두 돎. 깊이는 안 씀.
- 카메라 켜고 끄기: `ros2 service call /box_detector_node/wrist/enable std_srvs/srv/SetBool "{data: false}"`
  또는 `ros2 param set /box_detector_node wrist_enabled false`
- `max_rate`: 카메라마다 초당 최대 검출 수 (0 = 영상마다)
- 라이프사이클 노드, `autostart` 기본 true (configure 에서 모델 로드, 바로 active. 구독자가 없으면 쉼)
- `box_pose_node` 는 `detector_ns`(기본 `/box_detector_node`) 아래 결과를 구독. 검출 노드가 꺼져 있거나
  그 카메라가 꺼져 있으면 상자 추정은 `영상·검출 결과 ... 안 들어옴` 으로 실패 (`estimate_top` 은 YOLO 를 안 써서 됨)

## 빌드 (미니PC)

```bash
cd ~/luco_ws && colcon build --symlink-install --packages-up-to box_pose
```

`luco_interfaces`(메시지·서비스 정의, ament_cmake)와 `luco_vision` 도 같이 빌드됨.

openvino 는 venv 에 설치: `python3 -m venv --system-site-packages ~/venvs/vision` 후
`~/venvs/vision/bin/pip install openvino`. 모델은 `~/luco_ws/model/box_openvino_model`.
openvino 는 `box_detector_node` 만 씀.

## 실행

로봇에서는 팀 `luco_bringup` 이 `box_pose_node` 를 **unconfigured** 로 띄움 (아래 bringup 통합).
태스크 플래너나 `ros2 lifecycle set` 으로 configure → activate 하면 추정 시작.

`box_pose.launch.py` 는 단독 시험용 (카메라 + 팬 + robot_state_publisher + 노드, 바로 active):

```bash
source ~/luco_ws/install/setup.bash
ros2 launch box_pose box_pose.launch.py
```

- 결과: `/box_pose_node/boxes` (JSON), `/box_pose_node/markers`, `/box_pose_node/debug/compressed`
- 모니터(luco_monitor) 용: `/box_pose_node/state` (라이프사이클 상태 String, transient local. `active` 면 모니터가
  큰 칸을 RViz `BOX` 로, 헤드 칸을 디버그 영상으로 바꿈), `/box_pose_node/cloud` (추정에 쓴 프레임의 컬러 점군,
  PointCloud2 xyz+rgb, `base_link`, `cloud_stride` 픽셀 간격, 구독자가 있을 때만)
- 디버그 영상: 검출(마스크 윤곽 + 사각형 + 이름 / 점수, 추정하는 상자 = 초록, 그 밖 = 주황) + 상자 와이어프레임.
  active 이고 구독자가 있으면 `debug_period`(기본 0.5 초)마다 최신 영상으로도 냄 (추정 중엔 쉼, 0 이면 추정할 때만)
- 한 번만 추정: `ros2 service call /box_pose_node/estimate std_srvs/srv/Trigger`
- 설정(상자 치수, 카메라 오프셋 등): `config/box_pose.yaml`

## 크기 검사 (합판 배경 오검출 거르기)

YOLO 가 합판(벽, 선 안쪽 바닥)이나 크기가 다른 하얀 통을 victim box 로 잘못 보는 것을 위치 추정 전에 거름 (`size_check.py`).
검출마다 마스크 안 깊이 점을 `base_link` 로 옮겨 실제 크기를 재고, 상자 치수와 다르면 그 검출은 안 씀.

| 거르는 경우 | victim box (30 cm) 기준 |
|---|---|
| 너무 넓음 / 높음 | 44 cm 보다 큼 (`size_tol`, `size_margin`) |
| 윗면이 너무 위 | 바닥에서 40 cm 보다 위 (`size_top_margin`) |
| 바닥 / 납작함 | 바닥보다 높은 점이 거의 없거나, 윗면 높이·위아래 길이가 6 cm 보다 작음 |
| 너무 작음 | 폭이 25.5 cm 보다 작음 (`size_min_ratio`). 폭의 끝이 화면 끝에서 잘렸을 때만 검사 안 함 |
| 너무 낮음 | 윗면이 25.5 cm 보다 낮음 (`size_min_height_ratio`). 윗면이 화면 끝에서 잘렸을 때만 검사 안 함 |

- 옆이 화면 끝에서 잘리면 폭을 알 수 없어 높이만 보고 통과시키고, `~/boxes` 의 `size_known: false` 와
  로그·`~/get_pose` 메시지의 `크기 확인 못 함` 으로 알림. 이때는 상자가 다 보이게 움직여 다시 재는 것이 안전
- 2 m 보다 멀면 작다·낮다고 거르지 않음 (작게 재짐). `size_known: false` 로 통과
- 카메라 하나만: `/box_pose_node/wrist/estimate`, `/box_pose_node/head/estimate` (Trigger, 응답 JSON 은 `~/estimate` 와 같음).
  `rejected_spots` = 프레임 절반 이상에서 크기가 다르다고 거른 자리 (`xy_map`: map 좌표). `luco3dnav` 미션의 VICTIM 단계가
  이걸로 다른 물체를 후보에서 뺌 (미션이 이 노드를 켜고 끔)
- 카메라끼리 판단이 다를 때: 크기를 확인한 결과가 크기를 모르는 결과보다 먼저 (헤드가 잘려 보이면 손목).
  둘 다 확인했거나 둘 다 모르면 전처럼 헤드가 먼저. 한 카메라가 프레임 절반 이상에서 크기 때문에 거른 물체는
  다른 카메라가 같은 자리에서 낸 크기를 모르는 결과도 버림 (`estimator.py` `drop_rejected`)
- 2026-12-24 bag 기준: 폭 약 20 cm 하얀 통은 19~23.6 cm 로 재짐. 합성 30 cm 상자는 28~33 cm.
  합판 구조물은 윗면 21~23 cm, 종이 victim box 는 27~31 cm (손목, 바닥 보정 뒤).
  피팅(`ok`)은 앞면 하나만 맞아도 통과라 작은 통을 못 거름
- 켜고 끄기: `box0_size_check`(기본 false), `box1_size_check`(기본 true). 바꾼 뒤 cleanup → configure
- 뺀 검출은 로그 `크기가 안 맞아 뺀 검출: ...`, `~/boxes` JSON 의 `rejected`(잰 크기, 이유),
  `~/get_pose` 의 `검출 없음 (크기가 안 맞아 뺌: ...)` 에 나옴
- `box_pose_node` 만 거름. `/box_detector_node/<cam>/detections` 와 디버그 영상에는 YOLO 결과가 그대로 나옴
- 상자와 크기가 비슷한 합판 조각이 바닥에 서 있으면 크기로는 구분 못 함

## 카메라 TF

상자 점은 **영상 `header.frame_id`(드라이버 컬러 optical 프레임)** 의 TF 로 `base_link` 로 옮김 (`optical_frame` 이
비어 있을 때, 기본). 렌즈 오프셋을 노드에서 따로 더하지 않음.

```
base_link → … → camera_pan_link → head_camera_link (URDF, D435 본체 앞쪽 가운데)
   → head_d435_link (정적 TF, 깊이 원점 = 왼쪽 IR: x -2.3 mm, y +17.5 mm)
      → head_d435_color_frame → head_d435_color_optical_frame (드라이버 공장 보정)
```

- 정적 TF 값과 프레임 이름: `luco_vision/luco_vision/camera_frames.py` (헤드·손목). `lane_nav.launch.py`
  (bringup) 와 `box_pose.launch.py` 가 카메라와 같이 띄움. 따로: `ros2 launch luco_vision camera_tf.launch.py`
- 드라이버 `camera_name` 은 `head_d435` / `wrist_d435`. URDF 링크 이름(`head_camera_link`)과 같으면 드라이버
  루트가 URDF 링크로 합쳐져 17.5 mm 가 빠짐 (예전 문제)
- `camera_calib_tf` 보정은 `head_camera_joint` / `camera_pan_joint` 에 들어가므로 이 프레임들에도 적용됨
- 예전 방식(URDF `head_camera_optical_frame` + `camera_offset [-0.0325, 0, -0.0023]`)도 파라미터로 가능

## 카메라 장착 보정 (lane_nav 와 같은 값)

`lane_nav` 의 `check_camera_pose` 가 저장한 보정 파일(`~/.ros/lane_nav/camera_calib.yaml`)을 같이 씀.
lane_grid_node 와 같은 카메라 자세로 상자를 계산함. 계산은 lane_nav 함수를 그대로 사용 (`camera_calib.py`).

- configure 할 때 읽고, 추정할 때마다 파일이 바뀌었는지 확인해 바뀌었으면 다시 읽음.
  `check_camera_pose` 가 새로 저장하면 노드를 다시 켜지 않아도 다음 추정부터 적용됨 (로그 `카메라 장착 보정 다시 읽음`).
- 파일이 없으면 `lane_nav.yaml` 의 `camera_correction_deg` / `mount_correction_deg` 값.
- `mount_correction_deg` 는 lane_nav 의 `base_front` 기준이라 TF 로 `base_link` 로 돌려서 적용 (`calib_frame`).
- lane_nav `camera_calib_tf` 가 보정을 TF 에 넣고 있으면(`/camera_calib/applied`) 자체 보정은 하지 않음
  (TF 가 이미 보정됨). 이때 RViz 점군과 상자 마커가 같은 보정된 TF 를 씀. 위 설명은 TF 보정이 없을 때.

| 파라미터 | 기본 | 뜻 |
|---|---|---|
| `camera_calib` | true | false 면 보정 없이 카메라 TF 만 |
| `calib_file` | `~/.ros/lane_nav/camera_calib.yaml` | 보정 파일 (`LANE_NAV_CALIB` 환경 변수와 같음) |
| `calib_frame` | `base_front` | `mount_correction_deg` 의 기준 프레임 |

```bash
ros2 run lane_nav check_camera_pose     # 재고 저장 → box_pose 는 다음 추정부터 자동 적용
```

## 라이프사이클 (켜고 끄기)

`box_pose_node` 는 라이프사이클 노드. 상자 단계에서만 카메라를 처리하도록 켜고 끌 수 있음.

| 상태 | 하는 일 | 서비스 응답 |
|---|---|---|
| unconfigured | 파라미터만 선언 | `success=false` (`비활성 (unconfigured)`) |
| inactive | 상자 치수 읽음, 카메라·TF·검출 결과 구독 안 함 (CPU 쉼) | `success=false` (`비활성 (inactive)`) |
| active | 카메라·TF·검출 결과 구독 (→ 검출 노드가 검출 시작), `auto_period` 타이머로 추정 | 정상 동작 |

| 전환 | 하는 일 |
|---|---|
| `configure` | 파라미터 다시 읽기, 상자 치수 확인. 실패하면 unconfigured 로 남음 |
| `activate` | 카메라·TF 구독 시작, 이전 결과 버림 |
| `deactivate` | 구독 끊음. 진행 중인 추정은 실패로 끝남 |
| `cleanup` | 발행자 해제 (파라미터를 바꾼 뒤 다시 `configure` 하면 반영) |

- 파라미터 `autostart`: `false` 면 unconfigured 로 대기 (bringup), `true`(단독 launch 기본)면
  뜨자마자 configure → activate.
- 서비스(`~/get_pose`, `~/estimate`)는 상태와 상관없이 항상 있어서 부르는 쪽이 멈추지 않음.
- 모델은 검출 노드가 미리 읽어 두므로 configure 는 바로 끝남. 단계 시작에 activate, 끝에 deactivate.

```bash
ros2 lifecycle get /box_pose_node              # unconfigured (bringup 직후)
ros2 lifecycle set /box_pose_node configure    # → inactive
ros2 lifecycle set /box_pose_node activate     # 상자 단계 시작 → active
ros2 lifecycle set /box_pose_node deactivate   # 상자 단계 끝 → inactive
```

태스크 플래너(Python)에서는 `lifecycle_msgs/srv/ChangeState` 를 `/box_pose_node/change_state` 로
호출 (`transition.id`: `TRANSITION_CONFIGURE` = 1, `TRANSITION_ACTIVATE` = 3,
`TRANSITION_DEACTIVATE` = 4).

### 팀 bringup 통합

팀 `luco_bringup` 에 `with_box` 를 넣는 패치: `ros2_lucoCV/docs/patches/with_box.patch`
(`pan_fixed.patch`, `with_lane.patch` 적용 뒤). bringup 이 `box_pose_node` 를 unconfigured 로 띄움.
2026-12-21: 검출 노드 분리로 `box_detector_node` 도 같이 띄워야 함 (`box_pose_node` 바로 앞에 같은 조건으로).

| bringup 인자 | 기본 | 뜻 |
|---|---|---|
| `with_box` | true | `box_detector_node`(바로 active, 구독자 없으면 쉼) + `box_pose_node`(unconfigured) 실행 |
| `box_auto_period` | 3.0 | active 일 때 자동 추정 주기 (초). 0 이면 `get_pose` 의 `refresh` 로만 |

- 카메라는 `with_lane` 이 띄우는 헤드 D435 (`/head/camera/...`, 정렬 깊이 포함)를 구독.
  `with_lane:=false` 면 헤드 깊이가 없어 추정 안 됨.
- TF: URDF 부분은 bringup 의 robot_state_publisher, 카메라 부분은 `with_lane` 의 realsense + 정적 TF (위 "카메라 TF").
- `~/venvs/vision/bin/python` 이 있으면 그 python 으로 실행 (openvino).

```bash
ros2 launch luco_bringup luco.launch.py                    # box_pose_node 는 unconfigured
ros2 launch luco_bringup luco.launch.py with_box:=false    # 안 띄움
```

## 서비스 `~/get_pose` (태스크 플래너·팔 용)

`/box_pose_node/get_pose` (`luco_interfaces/srv/GetBoxPose`) 로 상자 자세를 필드로 받음.
정의 보기: `ros2 interface show luco_interfaces/srv/GetBoxPose`

| 요청 | 뜻 |
|---|---|
| `class_name` | 이 상자만 (`00_supply_box`, `01_victim_box`). 비우면 모든 종류 |
| `refresh` | `true`: 새 프레임 `n_frames` 장으로 지금 추정 (수 초). `false`: 최근 결과를 바로 응답 |
| `max_age` | 최근 결과가 이보다 오래되면(초) `success=false`. `0` 이면 제한 없음 |

| 응답 | 뜻 |
|---|---|
| `success` | 고른 상자가 있고 검증 통과(`box.ok`)면 `true` |
| `message` | 요약 또는 실패 이유 (결과 없음, 오래됨, 검출 없음, 검증 실패 이유) |
| `header` | `frame_id`(= `base_frame`, 기본 `base_link`), `stamp`(추정에 쓴 마지막 영상 시각) |
| `age`, `n_frames` | 결과의 나이(초), 추정에 쓴 프레임 수 (여러 프레임 중앙값) |
| `box` | 고른 상자 하나: ok → 신뢰도 높은 것 → base 원점에 가까운 것 순 |
| `boxes` | `class_name` 으로 거른 모든 상자 (`box` 와 같은 순서) |

`box`(`luco_interfaces/msg/BoxPose`): `class_name`, `class_id`, `x`, `y`, `z`(m), `th`(yaw, rad,
반시계 +), `ambiguous_90`(정사각형이라 90° 단위 구분 불가), `size`(L, W, H), `corners`(꼭짓점 8개),
`score`(검출 신뢰도), `rms`, `n_points`, `ok`, `reason`.
`th` 범위는 상자 대칭 때문에 정사각형이면 [-45°, 45°), 아니면 [-90°, 90°).

```bash
# 최근 결과 (launch 기본 auto_period:=3.0 이면 3초마다 갱신됨)
ros2 service call /box_pose_node/get_pose luco_interfaces/srv/GetBoxPose \
  "{class_name: 00_supply_box, max_age: 5.0}"
# 지금 새로 추정 (auto_period:=0.0 으로 띄웠을 때)
ros2 service call /box_pose_node/get_pose luco_interfaces/srv/GetBoxPose \
  "{class_name: 00_supply_box, refresh: true}"
```

Python 클라이언트에서는 `from luco_interfaces.srv import GetBoxPose` 후
`res.success` 를 확인하고 `res.box.x, res.box.y, res.box.th` 를 사용.

## 시험

```bash
cd ~/ros2_lucoCV/src/dev/box_pose && python3 -m pytest -q test
```
