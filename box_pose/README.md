# box_pose

YOLO 세그 마스크 + 정렬 깊이 + TF 로 바닥 위 상자의 (x, y, θ)와 꼭짓점 8개를 `base_link` 기준으로 추정.

## 빌드 (미니PC)

```bash
cd ~/luco_ws && colcon build --symlink-install --packages-select luco_vision box_pose
```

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

## 시험

```bash
cd ~/ros2_lucoCV/src/dev/box_pose && python3 -m pytest -q test
```
