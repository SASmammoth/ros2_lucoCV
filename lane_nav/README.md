# lane_nav — D435 차선 경계 주행

흰 차선을 "넘으면 안 되는 벽"으로 격자(`/lane_grid`)에 넣고, 차로 중심선을 따라 노란 선까지 주행한다.
명세: `lane_nav_spec.md` (명세와 달라진 점은 코드 주석과 아래 "명세와 다른 점").

| 단계 | 내용 | 상태 |
|---|---|---|
| 1 | ROS 없는 코어(`lane_nav/core/`) + 합성 트랙 시뮬레이션(`dev/lane_nav/tools/sim_track.py`) | 완료 |
| 2 | `lane_grid_node`: 로봇을 천천히 움직이며 rviz 로 차선 위치 확인 (자율 주행 없음) | 로봇 확인 (bag 재생으로 튜닝 중) |
| 3 | `lane_path_node` + `pan_node`(luco_vision): 중심 경로·카메라 pan, rviz 확인 (자율 주행 없음) | 로봇 확인 (조이스틱 주행 bag) |
| 4-1 | `lane_drive` + 전용 RPP 제어기 (`drive.launch.py`), `/lane_drive/start·status·cancel` | 로봇 자율 주행 확인 (2026-12-16) |
| 4-2 | 충돌 방지: 지역 지도(라이다 옆·뒤 + 헤드 깊이 정면) + 전용 collision_monitor | 로봇 확인 (2026-12-16) |
| 4-5 | 팀 bringup 통합(`with_lane`) + 태스크 플래너 `LANE_DRIVE`, 팬은 차선 주행 때만 | 노트북 시험, 로봇 전 |

## 로봇 구성 (팀원 코드 기준, 2026-12-15)

- 정면 = 카메라 쪽 = `base_front` (+x). `front_drive` 가 `base_footprint` 를 yaw 180° 로 발행.
- 헤드 D435: 바닥에서 약 0.28 m, **피치 40°** (2026-12-24, 예전 45°), 컬러 **848x480** (16:9, 가로 화각 69°) + 정렬 깊이.
  바닥은 로봇 중심에서 약 0.46 ~ 1.20 m 보인다 (화면 전체가 바닥 → `roi_top_ratio: 0`).
- 카메라 TF: realsense frame_id 는 URDF 와 안 이어짐 → URDF `head_camera_optical_frame` + 렌즈 오프셋(`camera_offset`).
  pan 관절 각도는 `pan_node`(또는 `pan_state_node`, luco_vision)가 발행해야 TF 가 이어진다.
- 외형: 대회 기준 "바퀴가 선에 닿으면" → 바퀴 외형 0.584 x 0.424 m (`core/footprint.py`).
- 카메라 pan: `pan_node` 가 가운데 기준 ±55° 로 자름 (모터 Position Limit 도 같은 값). `lane_path_node` 가 경로 1 m 앞 점 쪽을
  `/lane/pan_target` 으로 30 Hz (`pan_hz`, 경로는 5 Hz 그대로) 로 보냄 (135° 코너에서 다음 차로를 보려면 필요, sim_track). U2D2 는 한 프로그램만 쓸 수 있음.

## 2단계 실행 (로봇 PC 명령은 직접 실행)

### 0. 코드 받기 / 빌드 (로봇 PC)

```bash
cd ~/luco_ws/src/lucoCV && git pull
cd ~/luco_ws && colcon build --symlink-install --packages-select lane_nav && source install/setup.bash
```

### 1. 실행 (로봇 PC, 터미널 2개)

헤드 카메라를 우리 설정으로 띄우므로 bringup 은 카메라 없이 켠다 (손목 카메라는 lane_nav.launch.py 가 팀원 설정으로 같이 띄움).

```bash
ros2 launch luco_bringup luco.launch.py with_cameras:=false
```

```bash
ros2 launch lane_nav lane_nav.launch.py
```

- pan: 기본 `pan:=control` (pan_node, 모터를 돌림). 고정하고 각도만 읽으려면 `pan:=state`,
  다른 노드가 이미 U2D2 를 쓰고 있으면 `pan:=none`. 모터가 위치 제어 모드가 아니면 pan_node 가 멈춤.
- 주행 없이 2단계만: `path:=false pan:=state`.
- 노출 / 화이트밸런스 고정 (값은 hsv_probe 로 정한 뒤): `auto_exposure:=false exposure:=<값> auto_wb:=false white_balance:=<값>`
- 정상이면 2초마다 `frames .. hits .. walls .. ms avg ..` 로그. `TF 실패` 가 나오면 `base_front` / pan TF 확인.

### 2. 보기 (노트북)

```bash
rviz2
```

### 카메라 장착 보정 (TF)

`camera_calib_tf` 가 보정 파일의 값을 robot_state_publisher 의 URDF 카메라 관절에 넣는다
(`camera_pan_joint` ← `mount_correction_deg`, `head_camera_joint` ← `camera_correction_deg`).
그래서 RViz 의 로봇 모델 · 점군, `lane_grid_node`, `box_pose` 등 모든 노드가 같은 보정된 TF 를 본다.
`lane_nav.launch.py` / `lane_stack.launch.py` 가 같이 띄운다 (`calib_tf:=false` 로 끔).

- 보정 파일이 바뀌면(`check_camera_pose` 저장) 1초 안에 TF 에 반영. 다시 켤 필요 없음.
- 지금 TF 에 들어간 값: `/camera_calib/applied` (String JSON, transient local).
  `lane_grid_node`, `box_pose` 는 이 값이 켜져 있으면 자체 보정을 하지 않고(이중 보정 방지),
  `check_camera_pose` 는 이 보정을 되돌린 자세(보정 전 URDF)로 잰다.
- 노드를 끄면(Ctrl-C) 원래 URDF 로 되돌리고, 다른 노드는 자체 보정(launch 때 읽은 값)으로 돌아간다.
- 회전은 `ros_util.corrected_camera` 와 같고, 위치는 관절 원점 기준으로 돌아서 수 mm 다르다.
- controller_manager 는 URDF 를 다시 받아도 무시한다 (로그 `Ignoring attempt to reload`).

```bash
ros2 topic echo /camera_calib/applied
ros2 param set /camera_calib_tf enable false                        # 보정 끔 (원래 URDF)
ros2 param set /camera_calib_tf enable true
ros2 param set /camera_calib_tf mount_correction_deg "[-0.35, -3.10]"   # 손으로 (파일엔 저장 안 함)
```

**보정값 재기 (GUI 버튼용, luco_monitor `CAM CALIB`)**: `camera_calib_tf` 의 Trigger 서비스가 `check_camera_pose` 를 실행한다.
로봇을 평평한 바닥에 두고 카메라 앞 1 m 를 비운 뒤 부를 것. 저장되면 바로 TF 에 들어간다.

| 서비스 | GUI 버튼 | 하는 일 |
|---|---|---|
| `~/calibrate_camera` | `ANGLE` | pan_node 를 켜서 pan −35/0/+35° 로 재고 **카메라 각도만** (pan 축 보정은 그대로, `fit:=camera`) |
| `~/calibrate_mount` | `AXIS+ANGLE` | pan_node 를 켜서 돌려 재고 **pan 축 + 카메라 각도** 둘 다 (`fit:=both`) |
| `~/calibrate` | `ANGLE (PAN FIXED)` | pan_node 없이 지금 pan 으로 카메라 각도만 (`camera_only:=true`, 이전 동작) |

- pan_node 가 이미 떠 있으면 그것을 쓰고 끄지 않는다. 없으면 `[arm_release_service]` → pan_node 실행 → 재기 →
  pan_node 종료(가운데 + 포트 닫음) → `[arm_acquire_service]` → 그 뒤에 결과 (`lane_drive` 의 `pan_mode:=node` 와 같은 순서).
- pan_node 와 팔은 같은 U2D2: 팔 드라이버가 포트를 쥐고 있으면 pan_node 가 바로 꺼져 `failed` (그때는 `ANGLE (PAN FIXED)`).
- 고정 pan(`LucoPanFixed`)이 `camera_pan_joint` 를 같이 내면 TF 가 튐 → bringup `pan_fixed:=false`
  (`lane_drive` 의 `pan_fixed_publish` 는 다른 pan_node 가 떠 있으면 알아서 쉼).
- 차선 주행 중(`/lane_drive/status` 가 진행 중)에는 거절한다.
- 파라미터: `pan_node_cmd`, `pan_node_name`, `pan_start_timeout`(10 초), `arm_release_service`, `arm_acquire_service`, `arm_service_timeout`.

| `/camera_calib/status` | 뜻 |
|---|---|
| `running`, `running: <단계>` | 재는 중 (15~40 초. 단계: 팔 U2D2 해제 / pan_node 켜는 중 / 재는 중 / pan 가운데로) |
| `ok: ...` | 지금 보정이 맞음 (저장 안 함) |
| `saved: ...` | 새 보정값 저장 → TF 에 바로 적용 |
| `not_saved: <이유>` | 저장 안 함 (바닥이 평평하지 않음, 바뀐 양이 `max_change_deg` 2° 초과 등) |
| `failed: <이유>` | 깊이 영상 / TF 없음 (`timeout` 60 초) |

```bash
ros2 service call /camera_calib_tf/calibrate_mount std_srvs/srv/Trigger   # 이미 재는 중이면 success=false
ros2 topic echo /camera_calib/status
```

### 3. 확인 순서 (명세 11.4)

1. **카메라 장착 확인** (로봇을 평평한 바닥에, 화면 아래쪽이 바닥만 보이게):
   `ros2 run lane_nav check_camera_pose` → 측정 높이·피치·롤과 URDF 값 차이. 높이 ±10 mm, 피치·롤 ±0.5° 안이면 OK.
   벗어나면 보정값을 계산해 `~/.ros/lane_nav/camera_calib.yaml` 에 저장한다 (피치 0.5° = 1 m 앞에서 약 3 cm).
   `camera_calib_tf` 가 떠 있으면 저장하자마자 TF 에 들어간다 (아래 "카메라 장착 보정 (TF)").
2. **색 임계값** (노트북): `ros2 run lane_nav hsv_probe` → 테이프 / 바닥 / 바닥 반사를 클릭해 HSV 확인,
   슬라이더로 마스크를 맞추고 `p` 로 출력한 값을 `config/lane_nav.yaml` 에.
3. **정지 상태 정확도**: rviz 의 차선과 줄자 실측 비교 → 1 m 에서 ≤ 2 cm.
4. **이동**: 조이스틱으로 아주 천천히 3 m (감속비 28.75 라 손으로 밀기 어려움) → 벽이 두 줄로 겹치지 않는지 (≤ 2 cm).
5. **회전**: 트랙 밖에서 좌우 30° → 벽이 번지지 않는지.
6. 서비스: `ros2 service call /lane_grid_node/start_walls std_srvs/srv/Trigger` (출발 가상 벽),
   `ros2 service call /lane_grid_node/reset std_srvs/srv/Trigger` (비우기).

### 3단계: 경로 · pan 확인 (명세 11.4 의 4번, 자율 주행 없음)

1. 로봇을 출발 자리(흰 선으로 막힌 쪽, 차로 가운데, 똑바로)에 두고 시작:
   `ros2 service call /lane_path_node/start std_srvs/srv/Trigger` → 출발 가상 벽을 그리고 `RUN`.
2. rviz 에서 초록 경로(`/lane/path`)를 보며 **조이스틱으로 천천히** 경로를 따라 트랙 한 바퀴.
   (`bringup_luco` 는 조이스틱이 Nav2 보다 우선. 정면 = 카메라 쪽)
3. 확인: 경로가 차로를 벗어나지 않는지, 코너에서 카메라가 꺾이는 쪽을 보는지, `/lane/state` 가 주로 `RUN` 인지,
   노란 선에서 `FINISH` → 정지 위치에서 `DONE` 이 되는지.
   `ros2 topic echo /lane/state` — `STOP` 이면 뒤에 이유가 붙는다 (새는 것 / 경로가 짧음 / 격자가 안 옴 / TF).
4. 멈추기: `ros2 service call /lane_path_node/stop std_srvs/srv/Trigger`

### 4단계: 주행 연결 (4-1 제어, 4-2 충돌 방지, 로봇 PC)

```
/lane/path ─► lane_drive ─FollowPath─► /lane/controller_server (RPP LaneFollow) ─cmd_vel─► /drive_guard/cmd_vel
              /lane_drive/start·status·cancel (태스크 플래너 규약, mission.py 와 같음)
```

- 팀 Nav2 와 겹치지 않게 `/lane` 네임스페이스에 제어기를 따로 띄운다.
- 주행 모드 (`lane_drive` 의 `drive_mode`). 두 제어기를 같이 띄워 두고(비활성) 출발할 때 고른 쪽만 활성:
  | 모드 | 제어기 | 장애물 | 지역 지도 |
  |---|---|---|---|
  | `rpp` | `/lane/controller_server` RPP 20 Hz | 멈춤 (RPP 충돌 예상 + collision_monitor) | 헤드 깊이 [+ 라이다] |
  | `mppi` | `/lane_mppi/controller_server` MPPI 10 Hz | 비용이 높은 쪽을 피할 수 있음, 정지는 collision_monitor | 헤드 깊이 [+ 라이다] (12-18 지도) |
  | `mppi_lane` (기본) | `/lane_mppi_lane/controller_server` MPPI 10 Hz | 회피 없음, 정지는 collision_monitor 만 | 흰 선 벽 (`/lane_grid`, 바퀴 외형) |
  | `mppi_1218` | `/lane_mppi_1218/controller_server` MPPI 10 Hz | 12-18 처음 MPPI 그대로 (크리틱 · 지도, 비교용) | 헤드 깊이 [+ 라이다] |

  바꾸기 (다음 출발부터, 주행 중에는 거절): luco_monitor `2D DRIVE` 칸, 또는
  `ros2 param set /lane_drive drive_mode mppi_lane`. 지금 값: `/lane_drive/drive_mode`. 처음 값: `drive.launch.py controller:=`
  (bringup 패치 `lane_controller:=`). MPPI 모드는 collision_monitor 가 꺼져 있으면 출발 거절.
  MPPI 크리틱은 모드마다 따로, 실행 중에 바꿈:
  `ros2 param set /lane_mppi/controller_server LaneFollow.PathAlignCritic.cost_weight 25.0` (`mppi`),
  `/lane_mppi_lane/controller_server` (`mppi_lane`)
- 설정 파일 (luco3dnav 의 `params/nav2.yaml` 처럼 Nav2 설정 파일을 통째로 주입):
  | 파일 | launch 인자 | 내용 |
  |---|---|---|
  | `config/nav2_rpp.yaml` | `rpp_params:=` | `/lane/controller_server` (RPP) + `/lane/local_costmap` |
  | `config/nav2_mppi.yaml` | `mppi_params:=` | `/lane_mppi/controller_server` (MPPI) + 장애물 지역 지도 |
  | `config/nav2_mppi_lane.yaml` | `mppi_lane_params:=` | `/lane_mppi_lane/controller_server` (MPPI) + 차선 지역 지도 |
  | `config/nav2_mppi_1218.yaml` | `mppi_1218_params:=` | `/lane_mppi_1218/controller_server` (12-18 MPPI 그대로) |
  | `config/lane_drive.yaml` | `params:=` | lane_drive + `/lane/collision_monitor` (모드 공통) |
- 정면 = 카메라 쪽 = `base_footprint` 뒤쪽 → RPP `allow_reversing: true` (제어기 입장에선 후진), 제자리 회전 끔.
  `lane_drive` 가 경로 자세를 180° 돌려서 보낸다. 명령은 `base_footprint` 기준이라 `front_drive` 를 거치지 않고 `drive_guard` 로.
- 처음엔 저속 (0.15 m/s). 조이스틱을 손에 쥐고 시작: 스틱을 움직이면 항상 조이스틱이 우선 (`drive_guard`).
- 충돌 방지 (4-2, 실제 물체만. 차선은 경로가 피함):
  - 헤드 깊이: `lane_grid_node` 가 바닥 위 6 cm ~ 70 cm 점을 `/lane/obstacles` 로 (몸체 상자 안 제외).
    카메라가 40° 아래를 봐서 로봇 중심 약 0.46 ~ 0.9 m 앞 물체의 아랫부분만 보인다.
  - 라이다: **기본으로 안 씀** (`use_lidar` 기본 `false`). 켜면(`use_lidar:=true`, bringup `with_nav:=true` 필요)
    팀 `/fastlio2/body_cloud_nav` 를 옆 · 뒤 감시에 쓴다 (카메라 쪽 약 60° 는 팔에 가려 안 보임).
    2026-12-16 bag: FAST-LIO 가 밀려 점군이 1 초 넘게 늦으면 collision_monitor 가 `invalid source` 로 멈춤
    (188 초에 84 번, 제어기는 0.35 m/s 를 내는데 바퀴는 0 → `error_code 105`). 그래서 끔.
  - 지역 지도(STVL, 1 초 뒤 사라짐) → RPP 가 충돌 예상 시 멈춤. `/lane/collision_monitor` 가 1.2 초 안에 닿을 것
    같으면 감속 · 정지. 막히면 `lane_drive` 는 `stopped:` 로 기다리고, 15 초 넘게 막히면 `failed`.
  - bag + 가짜 고정 장애물: 로봇 앞면 약 15 cm 앞에서 정지, 지나간 뒤 다시 출발.
- 제어기가 error_code 104(갈 수 있는 궤적 없음, 주로 MPPI 차선 지도 모드 코너)로 멈추면 `lane_drive` 가
  `lane_path_node` `~/scan` 으로 카메라 팬을 좌우 끝까지 한 번 훑게 하고(약 4.5 초) 다시 출발한다 (막힐 때마다 2 번까지,
  `lane_drive.yaml` `rescan_codes` / `rescan_max` / `rescan_wait`, `lane_nav.yaml` `pan_rescan_time`).
  훑는 동안 지나온 차로 중심선을 따라 `backup_dist`(10 cm) 후진: 주행 중 모아 둔 중심선 점(`/lane/path` 의 0.4 m 앞 점)
  중 로봇 뒤쪽 점을 `lane_drive` 가 직접 따라감 (0.17 m/s, 차로 방향 + 중심선 쪽으로 최대 0.25 rad/s 만 돎 — 크게 돌면
  외형 모서리가 선을 쓸고 지나감). 제어기에 맡기지 않는 이유: 104 는 지금 자세에서 모든 궤적이 선에 닿는다고 본 것이라
  후진 경로도 거부함. 명령은 제어기와 같은 토픽이라 collision_monitor 를 거침. 라이다를 안 쓰면 뒤쪽 장애물은 못 봄 —
  지나온 길이라 비어 있다고 봄. **기본은 끔** (`backup_dist: 0.0`, 12-21 실차에서 선을 넘음). 켜려면 0.10.
- 막힘은 중단 없이 `clear_time`(3 초) 지나고 **실제로 5 cm 또는 10° 넘게 움직였을 때만** 풀린 것으로 봄 (`clear_dist` /
  `clear_yaw_deg`, 12-23). 시간만 보면 제자리에 낀 채로 막힘 시간이 처음부터 다시 세어져 아래 RPP 전환이 늦었음.
- RPP 모드 회전 감속 (`turn_slow`, 12-23): `/lane/path` 가 15° 넘게 꺾이면 줄이기 시작해 40° 이상이면 50 %(0.2 m/s).
  `lane_drive` 가 `/lane/speed_limit`(nav2_msgs/SpeedLimit, %)으로 보냄. MPPI 모드와 아래 2 초 RPP 에는 안 씀.
  lookahead 도 속도에 비례해 곡선에서 0.35 -> 0.25 m 로 짧아짐 (`nav2_rpp.yaml` `use_velocity_scaled_lookahead_dist`).
- MPPI 모드에서 104 막힘이 `rpp_assist_after`(5 초, 12-24 30 -> 10 -> 5)를 넘으면 RPP 제어기를 켜고 `rpp_assist_time`(2 초)
  동안 RPP 로 경로를 따라간 뒤 MPPI 로 돌아옴 (막힘 시간 처음부터). 한 주행에 `rpp_assist_max`(3) 번까지,
  다 쓴 뒤에는 `rescan_hold_timeout`(30 초)을 넘으면 실패.
- 격자 / 경로 좌표: `lane_nav.launch.py` / `lane_stack.launch.py` 기본 `odom_frame` = `lio_world` (빈 값도) → FAST-LIO
  (라이다 + IMU) 위치 · 회전으로 격자를 쌓음 (회전할 때 휠 yaw 오차로 차선이 두꺼워지던 문제, 12-21). FAST-LIO 가
  `lio_world -> odom` TF 를 내야 함 (`ros2 run tf2_ros tf2_echo lio_world odom`). 휠로: `odom_frame:=odom`.
  `replay.launch.py` 는 기본 `odom` (bag 에 FAST-LIO TF 가 없을 수 있음). 모니터 차선 겹침도
  `luco_monitor --ros-args -p odom_frame:=lio_world`. 끼임 후진(`backup_dist`)은 `odom` 좌표 기준이라 이때는 쓰지 말 것.

```bash
ros2 launch luco_bringup luco.launch.py with_cameras:=false use_mock_arm:=true pan_fixed:=false
ros2 launch lane_nav lane_nav.launch.py
ros2 launch lane_nav drive.launch.py                           # 처음 모드 mppi_lane (기본), RPP 는 controller:=rpp, 라이다도: use_lidar:=true
ros2 service call /lane_drive/start std_srvs/srv/Trigger       # 출발 (lane_path_node 도 같이 시작)
ros2 topic echo /lane_drive/status                             # starting -> running | finishing | stopped: .. -> succeeded | failed: ..
ros2 service call /lane_drive/cancel std_srvs/srv/Trigger      # 정지
```

노트북 bag 재생으로 명령만 확인 (바퀴와 상관없는 토픽으로, 로봇 도메인 없이):

```bash
ros2 launch lane_nav replay.launch.py bag:=<bag> compressed:=true
ros2 launch lane_nav drive.launch.py use_sim_time:=true cmd_out:=/lane/cmd_test
```

### 라이프사이클 (켜고 끄기)

`lane_grid_node`, `lane_path_node` 는 라이프사이클 노드다. `lane_drive` 가 `/lane/controller_server`,
`/lane/collision_monitor` 와 함께 관리한다 (nav2 `lifecycle_manager` 는 안 씀).

| 때 | 노드 상태 | CPU |
|---|---|---|
| `lane_drive` 가 뜬 뒤 (대기) | 비활성 (configure 만) | 영상 처리 · 지역 지도 · 제어기 쉼 |
| `/lane_drive/start` (태스크 플래너 `LANE_DRIVE`) | 활성 → 출발 준비 | 사용 |
| `succeeded` / `failed` / `/lane_drive/cancel` / 플래너가 `LANE_DRIVE` 를 나감 | 다시 비활성 | 쉼 |

- 헤드 카메라 드라이버는 계속 켜져 있다 (GUI 영상, 다른 단계).
- `lane_nav.launch.py` 를 혼자 띄우면(`autostart:=true` 기본) 바로 활성 (bag 재생 / 검출 확인).
  `lane_drive` 가 같이 떠 있으면 대기 중엔 비활성으로 돌려놓는다. 건드리지 않으려면 `drive.launch.py manage_lane_nodes:=false`.
- 손으로 확인: `ros2 lifecycle get /lane_grid_node`, `ros2 lifecycle set /lane_grid_node activate`

### 팀 bringup 통합 · 태스크 플래너 (4-5)

팀 `luco_bringup` 에 `with_lane` 을 넣는 패치: `ros2_lucoCV/docs/patches/with_lane.patch` (`pan_fixed.patch` 적용 뒤).
bringup 이 `lane_stack.launch.py` (카메라 + 격자 + 경로 + 제어기 + `lane_drive`) 를 대기 상태로 띄우고,
태스크 플래너가 `LANE_DRIVE` 단계에서 `/lane_drive/start` 를 부른다 (3D 의 `mission.py` 와 같은 방식).

| bringup 인자 | 기본 | 뜻 |
|---|---|---|
| `with_lane` | true | 차선 주행을 대기 상태로. 헤드(깊이 포함) + 손목 카메라도 이쪽이 띄움 (`with_cameras` 대신) |
| `lane_pan` | none | `none`: 팬 0° 고정 (팔과 같이 씀) / `node`: 차선 주행 때만 `pan_node` |
| `lane_calib_tf` | true | 카메라 장착 보정을 TF 에 넣음 (`camera_calib_tf`). 패치 `docs/patches/lane_calib_tf.patch` (`with_box.patch` 뒤) |
| `lane_arm_release_service`, `lane_arm_acquire_service` | 비움 | `lane_pan:=node` 에서 팔 U2D2 를 풀고 다시 잡는 서비스 (팀 팔 드라이버에 생기면) |

`lane_pan:=node` 의 순서 (`lane_drive`): 출발 → [팔 해제] → `pan_node` 실행 → 주행 → 끝 / 취소 → 팬 가운데 →
`pan_node` 종료 → [팔 다시 잡기] → 그 뒤에 `succeeded` / `failed` (다음 단계가 팔을 쓸 수 있게).
`pan_node` 가 없는 동안은 `lane_drive` 가 `camera_pan_joint = 0` 을 발행 (bringup 이 `LucoPanFixed` 를 뺌).
팔 드라이버는 실행 중에 U2D2 를 놓지 못하므로 (포트를 소멸자에서만 닫음), 팔 실물과 같이 쓰려면 팀 쪽 기능이 필요:

- 팔 U2D2 해제 서비스 (Trigger): 팔 컨트롤러 / 하드웨어를 멈추고 **포트를 닫는다** (팔은 home 자세로 몸체에 얹힌 상태)
- 팔 U2D2 다시 잡기 서비스 (Trigger): 포트를 다시 열고 팔 하드웨어 / 컨트롤러를 켠다
- 해제 동안 `joint_state_broadcaster` 가 멈추지 않을 것 (바퀴 TF 가 끊기면 안 됨)

```bash
ros2 launch luco_bringup luco.launch.py                                   # 기본: 차선 주행 대기, 팬 고정
ros2 launch luco_bringup luco.launch.py use_mock_arm:=true lane_pan:=node   # 팔 mock + 팬 사용
ros2 service call /task_planner/step/lane_drive std_srvs/srv/Trigger       # 플래너로 차선 단계만
ros2 topic echo /task_planner/state
ros2 topic echo /lane_drive/status   # preparing -> starting -> running ... -> stopping -> succeeded | failed: ..
```

### rosbag (이후 튜닝용)

로봇 PC 에서 **압축 영상 토픽**으로 녹화한다. 원본 컬러 + 깊이를 한 녹화기로 받으면 깊이를 거의 놓친다
(2026-12-16: 67 초에 깊이 1 장). 압축이면 20 초에 약 8 MB (원본은 약 200 MB).

```bash
cd ~ && ros2 bag record -s mcap -o lane_$(date +%m%d_%H%M) /head/camera/color/image_raw/compressed /head/camera/aligned_depth_to_color/image_raw/compressedDepth /head/camera/color/camera_info /diff_drive_controller/odom /joint_states /tf /tf_static /lane/path /lane/state /lane/pan_target
```

- 녹화 전에 `ros2 topic list | grep compressedDepth` 로 깊이 압축 토픽이 있는지 확인.
- 10 초 먼저 찍고 `ros2 bag info` 로 깊이 / 컬러 개수 확인 (초당 13 / 9 정도면 정상).
- 자동 노출이 어두우면 컬러가 9 fps 로 떨어지고 흔들림이 커짐 → `auto_exposure:=false exposure:=<값> gain:=<값>`.

노트북에서 재생 (로봇 도메인 `lucoon` 없이). 녹화된 `/lane/*` 는 재생하지 않고 다시 계산한다.

```bash
ros2 launch lane_nav replay.launch.py bag:=~/bags/lane_XXXX compressed:=true
ros2 launch lane_nav replay.launch.py bag:=~/bags/lane_XXXX_main use_depth:=false        # 깊이 없는 bag
ros2 launch lane_nav replay.launch.py bag:=~/bags/a,~/bags/b                              # bag 여러 개
```

인자: `rate` (재생 속도), `start` (건너뛸 초), `path:=false` (격자만), `calib:=<보정 파일>`.

## 노트북에서 시험 (ROS 없이 / 로봇 없이)

```bash
cd ~/ros2_lucoCV/src/dev/lane_nav && python3 -m pytest test/test_core.py -q
python3 tools/sim_track.py --noise --runs 20      # 폐루프 시뮬레이션, 그림은 ~/ros2_lucoCV/lane_sim_out/
```


## 명세와 다른 점 (시뮬레이션·시험으로 정함)

| 항목 | 명세 | 지금 | 이유 |
|---|---|---|---|
| `keep_dist` | 1.5 m | 2.5 m | 시야가 좁아 벽이 멀리서 한 번 보이고 빠짐 → 코너 전에 지워짐 |
| 새는지 검사 · 경로 비용 | 벽까지 거리 D | 벽 또는 못 본 칸까지 거리 | 시야 끝을 "샜다"고 오판, 안 보인 코너 안쪽으로 일찍 꺾음 |
| known | 한 번 보이면 | 2 프레임 | 벽(S_on = 2번)보다 먼저 known 이 되어 선 너머로 샘 |
| 뒤쪽 가상 벽 | ±0.6 m 고정 | 양쪽 벽까지 | 급한 코너에서 틈으로 지나온 차로로 샘. 목표 칸도 로봇 앞쪽만 |
| 경로 | 가운데 + 가우시안 | + 시작 방향 고정, 외형 보정 | 출발 꺾임, 긴 직사각형이 커브에서 모서리를 깎음 |
| 노란 선 확정 뒤 | — | 정지 평면 + 바퀴 앞끝 너머 칸은 채우지 않음. 정지는 바퀴 뒤끝이 선을 `finish_gap` 넘은 곳 | 멀리 보는 각도에서 노란 선 너머로 샘 |
| 노란 선 너머 | — | 선 양끝에서 앞으로 가상 벽 (`finish_walls`, `/lane_grid` 에만 겹침) | 선 너머가 넓은 바닥이면 leak 으로 멈추고 목표가 옆으로 빠짐 |
| `roi_top_ratio` | 0.3 | 0 | 피치 40° 는 화면 전체가 바닥, 0.3 이면 양쪽 선이 잘림 |
| 영상 구독 QoS | sensor_data | reliable | realsense 발행과 같게, best effort 로는 큰 영상이 안 넘어옴 |
| 카메라 pan | — | 경로 1 m 앞 쪽으로 돌림 (`pan_node`, ±55°) | 135° 코너에서 다음 차로가 화각 밖 |
| 정지 판정 | — | 남은 경로 < `finish_tol` (5 cm) 이면 DONE | 정지 평면 직전에 멈추면 FINISH 에 머묾 |
| 제어 | MPPI | Nav2 RPP (4단계) | NUC 에서 MPPI 가 10 Hz 도 안 나옴 (팀원 기록) |
