# dev

로봇 PC에 빌드되지 않게 분리한 개발용 파일 (`COLCON_IGNORE`). 패키지 안의 같은 이름 폴더 구조를 따른다.
레포는 로봇에도 클론되지만 colcon 은 이 폴더를 건너뛴다.

- `lane_nav/tools/`    합성 트랙 시뮬레이션 (`sim_track`), ROS 폐루프 시험 (`fake_lap`, `fake_camera`)
- `box_pose/tools/`    LM 구현 비교 (`compare_scipy`, `compare_icp_open3d`)
- `luco_vision/tools/` 알고리즘 개발용 셀 노트북 (`explore_*.py`, VS Code `# %%`)
- `luco_vision/ring_judge.py` 옛 ring 단일 파일 버전 (`ring_lib.py`로 대체됨)

패키지 코드는 `../lane_nav`, `../box_pose` 를 `sys.path`로 직접 가리킨다 (설치 불필요).
