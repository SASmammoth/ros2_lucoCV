"""합성 연습 트랙 (명세 11.1). 사진에서 타일 60cm 기준으로 편 값, 단위 cm, 테이프 중심선 기준.

좌표축은 시험용 임의 좌표. 아래 함수들은 m 단위로 돌려준다.
"""
import numpy as np

# A, B: 차로의 두 경계. 각각 노란 선 쪽 끝에서 막힌 흰 선 쪽 끝으로 가는 순서
A_CM = [(36, 12), (36, 140), (39, 155), (47, 169), (60, 179), (76, 183), (94, 184), (107, 182),
        (120, 176), (134, 166), (151, 154), (174, 149), (206, 149), (229, 152), (255, 168),
        (279, 188), (301, 214), (322, 244), (372, 306), (370, 429), (223, 427), (184, 425),
        (177, 422), (145, 394), (125, 377), (103, 366), (80, 358), (28, 354), (-40, 355)]
B_CM = [(-28, 13), (-30, 101), (-29, 153), (-22, 174), (-8, 201), (3, 216), (27, 234), (47, 245),
        (60, 249), (85, 251), (114, 250), (123, 245), (157, 227), (176, 213), (197, 214),
        (208, 218), (221, 230), (304, 330), (303, 364), (266, 364), (205, 362), (181, 341),
        (152, 318), (107, 296), (62, 287), (27, 284), (-38, 285)]
START_CM = (-3, 320, 0.0)        # 로봇 중심 x, y, yaw(rad). +x 방향으로 출발
TAPE_W = 0.024                   # m

A = np.array(A_CM, dtype=float) / 100.0
B = np.array(B_CM, dtype=float) / 100.0
YELLOW = np.array([A[0], B[0]])          # 끝 (노란 선)
CLOSED = np.array([A[-1], B[-1]])        # 시작 쪽을 막은 흰 선
START = (START_CM[0] / 100.0, START_CM[1] / 100.0, START_CM[2])


def white_lines():
    """흰 선 폴리라인 목록 (m)."""
    return [A, B, CLOSED]


def lane_polygon():
    """차로 영역 다각형 (테이프 중심선 기준), (K, 2) m."""
    return np.vstack([A, B[::-1]])


def sample_polyline(pl, step):
    """폴리라인 위 점을 step 간격으로."""
    pl = np.asarray(pl, dtype=float)
    out = []
    for a, b in zip(pl[:-1], pl[1:]):
        n = max(1, int(np.ceil(np.hypot(*(b - a)) / step)))
        t = np.arange(n) / n
        out.append(a + t[:, None] * (b - a))
    out.append(pl[-1:])
    return np.vstack(out)


def tape_points(lines, step=0.005, width=TAPE_W):
    """테이프 면적을 채우는 점들 (선 방향 step, 폭 방향 step 간격). 시뮬레이션 관측용."""
    pts = []
    offs = np.arange(-width / 2, width / 2 + 1e-9, step)
    for pl in lines:
        c = sample_polyline(pl, step)
        d = np.gradient(c, axis=0)
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
        nrm = np.column_stack([-d[:, 1], d[:, 0]])
        for o in offs:
            pts.append(c + o * nrm)
    return np.vstack(pts)
