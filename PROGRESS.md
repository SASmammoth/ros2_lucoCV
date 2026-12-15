# 진행 상황

마지막 정리: 2026-11-30

## 미션과 비전 담당 범위

최종 프로젝트 미션 순서: ① 구호물품 상자 파지 → ② 2D 차선 자율주행 → ③ 3D 자율주행 → ④ Victim box 인식

④ Victim box는 RoboCup Rescue *Sensing Tasks (Victim Crate)* 기준이며 **B, C, E, G만** 수행합니다.

| 항목 | 내용 (RoboCup 기준) | 점수 | 우리 코드 | 상태 |
|---|---|---|---|---|
| B | 하즈맷 표지판 자율 인식, **박스 + 이름 표시** | 4 | `hazmat_lib.py` | ✅ 동작 |
| C | 회전 원판의 표적을 자율 인식, **박스 표시 + 360° 도는 동안 추적** | 4 | `rot_lib.py` | ⚠️ 회전 방향(CW/CCW) 판정까지 됨 → 요구사항과 맞는지 확인 필요 |
| E | QR 자율 판독, 글자를 화면에 표시 | 2 | `qr_lib.py` | ✅ 동작 |
| G | Concentric Cs 구멍 방향, **2단계까지 8방향 필수, 3단계는 추가 점수** | 1 | `ring_lib.py` | ✅ 동작 (기본 `--levels 3`) |
| ① | 구호물품 상자 파지 | – | 모델만 있음 | ❌ 판정 코드 없음 |

## 끝난 일

### 판정 코드 (`luco_vision/tools/`)
- 미션마다 `*_lib.py`(판정) + `*_live.py`(D435 실시간 / 사진 / 폴더 테스트) 구성
- `all_live.py`: B·C·E·G를 한 화면에서 동시에 실행 (세그 모델은 프레임당 한 번만 추론)
- 한 프레임 결과가 흔들리는 것을 막기 위해 여러 프레임으로 확정
  - 원형 표적 `LevelVoter`, QR `QRVoter`, 하즈맷 `HazmatVoter` (다수결)
  - 회전 원판 `RotTracker` (각도를 펴서 직선 피팅, 10° 이상 돌면 판정, 30초 제한)
- 원형 표적: 상태 코드로 실패 이유를 알려줌 (`AMBIGUOUS` 방향 경계 근처, `LOW_RES` 더 가까이 등)
- 하즈맷: 라벨 있는 폴더로 채점 (IoU 0.5, 자주 헷갈린 쌍 출력)

### 모델 (YOLO26s, imgsz 640, 검증 mAP50-95)
| 모델 | 클래스 | 점수 |
|---|---|---|
| 세그 `victim_box_etc/ver_1s-2` | Concentric_Cs, rot_motion, qr | 박스 0.981 / 마스크 0.935 |
| 하즈맷 `hazmat_/ver_1s` | 15종 | 0.959 |
| 상자 `boxes/ver_1s` | supply_box, victim_box | 박스 0.992 / 마스크 0.988 |

- 세 모델 모두 OpenVINO로 변환, `.pt`와 같은 결과 확인
- WeChat QR 모델(CNN) 적용

### 배포
- GitHub 저장소 공개: https://github.com/SASmammoth/ros2_lucoCV
- Release `models-v1`: 모델 4개를 `luco_model.zip` 하나로 → `~/luco_ws`에 풀면 끝
- 모델 경로를 `tools/paths.py`로 통일 (`~/luco_ws/model`, `LUCO_MODEL_DIR`로 변경 가능)
  → 노트북과 공용 PC에서 같은 코드로 실행
- README 작성

## 남은 일

### 꼭 해야 하는 것
- [ ] **C 요구사항 확인**: RoboCup 기준은 "표적에 박스 표시 + 360° 추적"인데 우리는 회전 방향 판정.
      대회(인턴 평가) 기준이 무엇인지 확인하고, 필요하면 표적 박스·추적 표시 추가
- [ ] **ROS 2 노드 만들기**: 판정 코드는 아직 단독 Python 스크립트
  - [x] 테스트용 카메라 노드 `camera_node` (웹캠·동영상 → 영상 토픽, 2026-11-30)
  - [ ] realsense-ros 영상 토픽 구독으로 바꾸기 (지금은 `pyrealsense2`로 카메라 직접 열기)
  - [ ] 판정 결과를 토픽으로 발행 → Task Planner UI에 인식 정보 표시
  - [ ] Task Planner의 모드 전환과 연결 (미션별 켜기·끄기)
  - [ ] launch 파일
- [ ] **① 상자 파지용 비전**: `box_openvino_model`로 상자 위치 찾기 → 깊이 영상으로 3D 위치 → 매니퓰레이터에 전달
- [ ] **미니PC(Intel NUC) 테스트**
  - [ ] OpenVINO 추론 속도 측정 (노트북 CPU 기준 세그 약 85ms/프레임)
  - [ ] 스레드 제한 / 실행 `.sh` 스크립트
  - [ ] 카메라 연결 (USB 3.2 포트 필수, 시리얼 번호로 카메라 구분)
- [ ] **공용 PC에 올리기** (직접 실행): `~/luco_ws/src/lucoCV`에 clone + `luco_model.zip` 풀기

### 확인 필요
- [ ] 카메라 배치: D435 두 대(S/N 233522070244, 233522070302) 중 어느 쪽이 어느 미션용인지
- [ ] ② 2D 차선 주행의 차선 인식이 비전 담당인지

### 정리하면 좋은 것
- [ ] 실제 경기장 조명·거리에서 다시 검증 (검증 점수는 학습 때 나눈 데이터 기준)
- [ ] `RSCamera`가 `*_live.py` 다섯 곳에 복사돼 있음 → 하나로 합치기
- [ ] `package.xml` / `setup.py`의 description·license가 `TODO`
- [ ] `colcon test`(flake8·pep257) 아직 안 돌려봄
