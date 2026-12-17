"""
D435 드라이버(realsense2_camera) TF 를 luco URDF 카메라 링크에 붙이는 정적 TF 정의.

URDF(팀 luco_description) 의 head_camera_link / wrist_camera_link 는 D435 본체 앞쪽 가운데에 임의로 둔 점.
드라이버는 <camera_name>_link (= 깊이 원점 = 왼쪽 IR 렌즈) 아래로 컬러 / 깊이 프레임을 공장 보정값으로 낸다:

    URDF ... → head_camera_link ─(여기 정적 TF)→ head_d435_link → head_d435_color_frame
                                                    → head_d435_color_optical_frame (영상 frame_id)

그래서 영상 header.frame_id 로 바로 base_link 까지 TF 가 이어진다 (렌즈 오프셋을 노드마다 따로 더하지 않음).
camera_calib_tf 의 장착 보정은 head_camera_joint / camera_pan_joint 에 들어가므로 이 아래 프레임에도 그대로 적용됨.

camera_name 은 URDF 링크 이름과 겹치면 안 됨 (예전 'head_camera' 는 드라이버 루트가 URDF head_camera_link 로
합쳐져 깊이 원점 오프셋 17.5 mm 가 빠졌음).

오프셋 (URDF 링크 좌표: x 앞, y 왼쪽, z 위, m): 링크 → 깊이 원점(왼쪽 IR).
  head : CAD(camera_pan_link 메시)에서 D435 본체가 head_camera_link 에 가운데 정렬, 앞면이 약 2 mm 앞.
         realsense2_description: 깊이 원점은 본체 가운데에서 왼쪽 17.5 mm, 앞 유리에서 4.3 mm 뒤
         → (-0.0023, 0.0175, 0)
  wrist: CAD 에 D435 가 없어 head 와 같은 장착(링크 = 본체 앞쪽 가운데)으로 가정. 실측 필요
"""

CAMERAS = {
    'head': {'parent': 'head_camera_link', 'camera_name': 'head_d435',
             'xyz': (-0.0023, 0.0175, 0.0), 'rpy': (0.0, 0.0, 0.0)},
    'wrist': {'parent': 'wrist_camera_link', 'camera_name': 'wrist_d435',
              'xyz': (-0.0023, 0.0175, 0.0), 'rpy': (0.0, 0.0, 0.0)},
}


def camera_name(cam):
    """realsense2_camera 의 camera_name 파라미터 (프레임 이름 앞부분)."""
    return CAMERAS[cam]['camera_name']


def root_frame(cam):
    """드라이버 TF 의 루트 (<camera_name>_link)."""
    return f'{camera_name(cam)}_link'


def color_optical_frame(cam):
    """컬러 / 정렬 깊이 영상의 frame_id."""
    return f'{camera_name(cam)}_color_optical_frame'


def static_tf_args(cam):
    """static_transform_publisher 인자: URDF 링크 → 드라이버 루트."""
    c = CAMERAS[cam]
    x, y, z = c['xyz']
    r, p, w = c['rpy']
    return ['--x', str(x), '--y', str(y), '--z', str(z),
            '--roll', str(r), '--pitch', str(p), '--yaw', str(w),
            '--frame-id', c['parent'], '--child-frame-id', root_frame(cam)]


def static_tf_node(cam, **kwargs):
    """launch 용 static_transform_publisher Node (launch_ros 는 launch 에서만 필요해 여기서 import)."""
    from launch_ros.actions import Node
    return Node(package='tf2_ros', executable='static_transform_publisher',
                name=f'{camera_name(cam)}_tf', arguments=static_tf_args(cam), **kwargs)
