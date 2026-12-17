# 카메라 팬(pan) 다이나믹셀을 팔 ros2_control 에 통합

작성 2026-12-17. 코드 작성 + 노트북 mock 시험 완료, **로봇 시험 전**.

- 팀 패키지(luco_description, luco_bringup) 변경: [`patches/pan_dxl.patch`](patches/pan_dxl.patch)
- 우리 패키지 변경: `luco_vision/pan_node.py` (`backend:=controller` 추가), `luco_vision/package.xml` (std_msgs)

## 1. 왜 통합하나

- 팬 모터(ID 0)와 팔·그리퍼 모터(ID 1~6)는 **같은 U2D2**
  (FTDI 시리얼 FT2N06S5 = `/dev/mani_luco` = `/dev/serial/by-id/...FT2N06S5...`).
- U2D2 포트는 한 프로세스만 열 수 있음. 팔 드라이버(`ros2_control_node` 안의 `dynamixel_hardware_interface`)가
  포트를 쥐고 있으면 `pan_node` / `pan_state_node` 를 못 띄움 → 지금은 팬을 0° 로 고정(`LucoPanFixed`)하거나,
  팔을 풀고(`lane_pan:=node`, 팔 해제 서비스는 아직 없음) 써야 했음.
- 팬을 `LucoArmSystem` 의 7번째 모터로 넣으면 한 프로세스가 7개를 같이 Sync Read/Write → 팔과 팬을 **동시에** 씀.

## 2. 바뀐 뒤 구조 (`pan_dxl:=true`)

```
lane_path_node ──/lane/pan_target (Float64, rad)──▶ pan_node (backend:=controller, bringup 이 띄움)
                                                      │ ±43° 로 자르기, 1 s 끊기면 0°, deadband 0.3°, 1 s 마다 재전송
                                                      ▼
                                       /pan_controller/commands (Float64MultiArray)
ros2_control_node ─ controller_manager (100 Hz)       ▼
  ├─ arm_controller / gripper_controller        pan_controller (position_controllers/JointGroupPositionController)
  ├─ joint_state_broadcaster ──▶ /joint_states (camera_pan_joint 포함) ──▶ robot_state_publisher ──▶ TF
  └─ LucoArmSystem (dynamixel_hardware_interface)
        관절 6 (arm_joint1~4, gripper_left_joint1, camera_pan_joint)
        모터 7 (dxl1~6, dxl0)  ── U2D2 ── ID 0~6
```

## 3. 변경 내용

### 3-1. `luco_description/ros2_control/luco_arm.ros2_control.xacro`
- xacro 인자 `with_pan` (기본 false = 예전과 같음).
- `with_pan:=true` 면 `camera_pan_joint` 관절(맨 끝)과 모터 `dxl0` (ID 0, 맨 끝) 추가. mock 이면 모터는 빠짐.
  - Operating Mode 3, Min/Max Position Limit **1536 / 2560** (±45°, 아래 4-2 확인 필요),
    Return Delay 공통값(250), Profile Velocity 44 (≈ 60°/s), Profile Acceleration 20.
- 관절/모터 수 6 / 7, 행렬에 팬 칸 추가. **부호 -1** (URDF 는 위에서 볼 때 시계 방향 +, 모터는 반시계 +,
  pan_node 의 `direction=-1` 과 같음). 0 rad = raw 2048 = pan_node `zero_tick`.

### 3-2. `luco_description/ros2_control/luco.ros2_control.xacro`
- 인자 `with_pan` 선언. `with_arm` 과 `with_pan` 이 둘 다 true 면 `LucoPanFixed` 를 `pan_fixed` 와 상관없이 뺌
  (/joint_states 의 팬 값이 둘이 안 되게). launch 의 `pan_fixed` 계산 블록은 건드리지 않음.

### 3-3. `luco_bringup`
- `config/arm_controllers.yaml`: `pan_controller` (JointGroupPositionController, `camera_pan_joint`).
- `launch/luco.launch.py`: 인자 **`pan_dxl`** (기본 true, 2026-12-17 로봇 첫 실행 뒤 바꿈. false 면 예전처럼 0° 고정).
  - xacro 에 `with_pan:=<pan_dxl>` 을 넘김 (LucoPanFixed 를 빼는 것은 3-2 의 xacro 가 함).
  - `pan_dxl:=true` 이고 `with_arm:=true` 일 때만 적용 (팔 mock 이면 팬도 mock).
  - `pan_controller` spawner + `pan_node` (`backend:=controller`, `target_topic:=/lane/pan_target`) 실행.

### 3-4. `luco_vision/pan_node.py`
- 파라미터 `backend`: `dxl` (기본, 예전 그대로) / `controller` / `mock` (`mock:=true` 도 그대로 됨).
- `controller`: 포트를 안 열고 `command_topic` (기본 `/pan_controller/commands`) 으로 보냄.
  `/joint_states` 는 안 냄 (broadcaster 가 냄). 같은 목표도 `resend_period`(1 s) 마다 다시 보냄
  (컨트롤러가 늦게 켜지거나 다시 켜질 때 대비).
- 와치독 (`fallback_timeout`, 기본 0.5 s, 0 이면 끔): `/joint_states` 에 `camera_pan_joint` 가 그 시간 넘게 안 오면
  (팔 하드웨어가 꺼지거나 ERROR 로 joint_state_broadcaster 가 팬을 못 낼 때) 마지막으로 받은 각도를 30 Hz 로 대신 발행
  → 카메라 TF 가 끊기지 않음. broadcaster 가 다시 내면 바로 멈춤. 대신 낸 메시지는 `frame_id: pan_node_fallback`.
  대신 내는 동안 팬 명령은 모터에 안 감 (각도는 모터가 마지막 목표를 잡고 있다고 보고 낸 값).
- 끝날 때 0° 를 보내고 종료. 이를 위해 rclpy 의 SIGINT 처리를 끔 (`SignalHandlerOptions.NO`):
  Ctrl-C 뒤에도 ROS 가 살아 있어서 보낼 수 있음.

### 3-5. lane_nav / box_pose — 코드 변경 없음
- bringup 의 어댑터 노드 이름이 `pan_node` 라서:
  - `lane_drive` (`lane_pan:=none`): 아무것도 안 띄우고, lane_path_node 의 `/lane/pan_target` 을 어댑터가 받음.
    주행이 끝나 목표가 끊기면 1 s 뒤 가운데로.
  - 보정 버튼 (`camera_calib_tf`): "pan_node 가 이미 떠 있으면 그것을 쓰고 끄지 않음" → 그대로 씀.
- `pan_dxl:=true` 일 때 **`lane_pan:=node` 쓰지 말 것** (pan_node 를 하나 더 띄우려 함).
- `box_pose.launch.py` 를 bringup 과 같이 띄울 때는 `pan:=false` (pan_state_node 가 포트를 열려고 함).

## 4. 적용 / 시험 (로봇, 사용자가 직접)

### 4-1. patch 기준
patch 는 `ref/team_code/src` (2026-12-15 스냅샷) + `pan_fixed` → `with_lane` → `with_box` → `lane_calib_tf` patch 를
차례로 올린 상태 기준. luco_description 은 2026-12-16 사본 기준. 로봇 쪽이 그 뒤로 바뀌었으면 hunk 가 안 맞을 수 있음
(`--dry-run` 으로 먼저 확인).

2026-12-17 로봇 dry-run 에서 luco.launch.py 의 첫 hunk(앞부분 `pan_fixed = PythonExpression(...)` 블록)가
안 맞았음 → 그 블록을 건드리지 않게 patch 를 다시 만듦 (LucoPanFixed 빼기를 xacro 로 옮김).

patch 는 lucoCV 저장소의 `docs/patches/pan_dxl.patch` 라서 pull 하면 같이 받음 (pan_node 변경도 같이):
```bash
cd ~/luco_ws/src/lucoCV && git pull
cd ~/luco_ws/src
patch -p1 --dry-run < lucoCV/docs/patches/pan_dxl.patch
patch -p1 < lucoCV/docs/patches/pan_dxl.patch
cd ~/luco_ws && colcon build --symlink-install --packages-select luco_description luco_bringup luco_vision
```
되돌리기: `cd ~/luco_ws/src && patch -p1 -R < lucoCV/docs/patches/pan_dxl.patch`

기본값이 false 이던 예전 patch 를 이미 적용한 로봇은 다시 적용하지 말고 그 한 줄만 바꿈:
```bash
sed -i 's/DeclareLaunchArgument("pan_dxl", default_value="false"/DeclareLaunchArgument("pan_dxl", default_value="true"/' \
    ~/luco_ws/src/luco_bringup/launch/luco.launch.py
```
(이 경우 `patch -R` 로 되돌리려면 먼저 이 줄을 false 로 되돌릴 것.)

### 4-2. 먼저 확인 (bringup 끈 상태)
1. `python dxl_scan.py --port /dev/mani_luco` (luco_vision/tools): ID 0 이 MX-64(2.0)인지, ID 0~6 이 1 Mbps 에서
   다 보이는지. MX-64 가 아니면 xacro 의 모델 파일(`mx_64.model`)이 맞지 않으니 알려 줄 것.
2. Wizard 로 ID 0 의 Min/Max Position Limit. 1536 / 2560 이 아니면 xacro 의 `pan_min_pos` / `pan_max_pos` 를 그 값으로.

### 4-3. 시험 순서
1. `ros2 launch luco_bringup luco.launch.py pan_dxl:=true with_nav:=false with_lane:=false`
2. `ros2 control list_controllers` → `pan_controller active`.
3. `ros2 topic pub -r 10 /lane/pan_target std_msgs/msg/Float64 "{data: 0.35}"` → 팬이 위에서 볼 때 시계 방향 약 20°.
   `ros2 topic echo /joint_states` 의 `camera_pan_joint` ≈ 0.35. **방향이 반대면 행렬의 팬 -1 을 +1 로** (두 행렬 모두).
4. pub 을 끄면 1 s 뒤 가운데로.
5. 팬을 돌리는 동안 팔 텔레옵이 같이 되는지, 로그에 `Dynamixel Read Fail` 이 늘지 않는지.
6. bag 기록해서 보내 주기.

## 5. 노트북 mock 시험 결과 (2026-12-17)

`use_mock:=true use_mock_arm:=true with_pan:=true` 로 ros2_control_node + 컨트롤러 4개 + pan_node(controller),
ROS_DOMAIN_ID 142 / localhost 만:
- 4개 컨트롤러 모두 active. 목표 30° → 30°, -50° → -43° (자르기), 목표 끊김 → 0°, Ctrl-C → 0°.
- xacro 확장: (실물 팔 + 팬) 6 관절 / 7 모터 / 행렬 42 칸, (팬 없음) 예전과 같음, (mock) 팬 관절만 추가, (팔 없음) LucoPanFixed.
- mock 이라 확인 못 한 것: 실제 모터 방향, Position Limit EEPROM 쓰기, 버스 시간, 팬 모델 파일.

## 6. 주의할 점

- **고장이 같이 감**: 통신이 `error_timeout_ms`(5000) 넘게 끊기면 LucoArmSystem 전체가 꺼짐 → 팔과 팬이 같이 멈추고,
  ✕ 복구도 같이 됨.
- **토크**: `disable_torque_at_init=true` 라 시작할 때 팬도 토크가 잠깐 꺼졌다가 "목표 = 현재" 로 맞춘 뒤 켜짐.
- **버스 시간**: 모터 6 → 7. 100 Hz 안에 들어가야 함. Read Fail 이 늘면 먼저 전원 쪽을 볼 것 (12-15 경험).
- **팔 복구 / 하드웨어 재활성화**: 팀 코드가 LucoArmSystem 을 inactive → active 로 돌린 뒤 컨트롤러를 다시 켤 때
  `arm_controller`, `gripper_controller` 만 켜면 `pan_controller` 는 꺼진 채로 남음 (12-15 스냅샷의
  joy_teleop recover 가 이 목록). 그 코드의 activate 목록에 `pan_controller` 를 넣어야 함.
- **어댑터가 죽으면** (SIGKILL 등) 팬은 마지막 각도에 멈춰 있음 (컨트롤러가 마지막 명령을 유지).
- **joint_states 중복 금지**: `pan_dxl:=true` 일 때 pan_state_node, pan_node(backend:=dxl), lane_drive pan_fixed_publish 금지.
- URDF `camera_pan_joint` limit 은 ±90° 로 넉넉함. 실제 제한은 어댑터(±43°) + 모터 Position Limit(±45°).

## 7. 팔 담당 코드 (luco_arm)

### 7-1. 반영됨: `cb20df2` (2026-12-17)
- 주행 단계에서 `arm_hardware` 가 LucoArmSystem 을 unconfigured 로 내리던 것을 없앰. 팔을 home 으로 접고
  `arm_controller` / `gripper_controller` 만 끔 (하드웨어·토크·joint_state_broadcaster·pan_controller 는 그대로).
  → 주행 중에도 팬과 `camera_pan_joint` 가 살아 있음.

### 7-2. 남은 요청: 하드웨어를 다시 켤 때 `pan_controller` 도 켜기
통신 끊김이 `error_timeout_ms`(5 s) 를 넘거나 하드웨어가 inactive / unconfigured 가 됐다가 다시 active 가 되면
`pan_controller` 는 꺼진 채로 남음 → 팬 명령이 안 먹음. 컨트롤러를 다시 켜는 두 곳에 추가:
- `luco_arm_grasp/arm_hardware.py` `on_activate`: `set_controllers(activate=[JSB] + ARM_CONTROLLERS)`
- `luco_arm_teleop/joy_teleop.py` `_reactivate` (✕ 복구): `activate_controllers = [joint_state_broadcaster, arm_controller, gripper_controller]`

**`pan_controller` 가 컨트롤러 목록에 있을 때만** 넣을 것 (`pan_dxl:=false` 면 없음).
특히 `arm_hardware.set_controllers` 는 목록에 없는 컨트롤러를 timeout(20 s) 동안 기다리다 실패함.

### 7-3. 참고: 주기 초과 (로봇 로그, 2026-12-17)
모터 6 → 7 개에서 한 번 읽는 데 약 8.5 → 9.7~10 ms (100 Hz 주기 10 ms 를 거의 다 씀).
controller_manager 주기 초과: 팬 없음 0.02~0.2 회/s, 팬 있음 0.27~0.88 회/s. 통신 실패 최대 지속은 100 ms 로
`error_timeout_ms` 5 s 와는 멂. 줄이는 방법 후보: update_rate 50 Hz / LucoArmSystem `is_async="true"` /
Return Delay 낮추기 (모두 실물 시험 필요, 아직 안 함).
