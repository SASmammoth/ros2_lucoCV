# box_pose

YOLO 세그 마스크 + 정렬 깊이 + TF 로 바닥 위 상자의 (x, y, θ)와 꼭짓점 8개를 `base_link` 기준으로 추정.

## 빌드 (미니PC)

```bash
cd ~/luco_ws && colcon build --symlink-install --packages-up-to box_pose
```

`luco_interfaces`(메시지·서비스 정의, ament_cmake)와 `luco_vision` 도 같이 빌드됨.

openvino 는 venv 에 설치: `python3 -m venv --system-site-packages ~/venvs/vision` 후
`~/venvs/vision/bin/pip install openvino`. 모델은 `~/luco_ws/model/box_openvino_model`.

## 실행

```bash
source ~/luco_ws/install/setup.bash
ros2 launch box_pose box_pose.launch.py
```

- 결과: `/box_pose_node/boxes` (JSON), `/box_pose_node/markers`, `/box_pose_node/debug/compressed`
- 한 번만 추정: `ros2 service call /box_pose_node/estimate std_srvs/srv/Trigger`
- 설정(상자 치수, 카메라 오프셋 등): `config/box_pose.yaml`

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
