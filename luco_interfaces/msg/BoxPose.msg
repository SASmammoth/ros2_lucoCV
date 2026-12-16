# 바닥 위 상자 하나의 자세 (box_pose_node 결과). 좌표는 서비스 응답 header.frame_id 기준
# (기본 base_link). 상자는 바닥에 놓여 있다고 보고 roll = pitch = 0.

string class_name           # 예: 00_supply_box, 01_victim_box
int32 class_id              # 세그 모델 클래스 번호

float64 x                   # 상자 중심 (m)
float64 y
float64 z                   # floor_z + H/2 (추정값이 아니라 치수로 정한 값)
float64 th                  # yaw (rad, z축 기준 반시계 +). 상자 대칭 때문에
                            # 정사각형이면 [-45°, 45°), 아니면 [-90°, 90°) 범위
bool ambiguous_90           # true 면 가로·세로가 같아 th 는 90° 단위로 구분 못 함

geometry_msgs/Vector3 size  # 상자 바깥 치수 [L(x), W(y), H] (m), 설정값
geometry_msgs/Point[] corners  # 꼭짓점 8개 (아래 4개, 위 4개)

float32 score               # 세그 검출 신뢰도 (프레임 중앙값)
float32 rms                 # 점-모델 잔차 RMS (m)
int32 n_points              # 맞춤에 쓴 점 수
bool ok                     # 검증 통과 (rms, inlier 비율, 프레임 간 흔들림)
string reason               # ok 가 false 일 때 이유
