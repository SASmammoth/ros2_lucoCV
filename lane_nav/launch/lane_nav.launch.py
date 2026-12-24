"""차선 주행: 헤드 카메라(848x480 + 정렬 깊이) + pan 모터 + lane_grid_node + lane_path_node. 로봇 PC 에서 실행.

로봇 bringup 은 카메라 없이 켤 것 (헤드 카메라를 이 launch 가 우리 설정으로 띄움):
    ros2 launch luco_bringup luco.launch.py with_cameras:=false
    ros2 launch lane_nav lane_nav.launch.py

손목 카메라도 팀원 설정(컬러 640x480x15)으로 같이 띄운다 (GUI 영상 유지). 끄려면 wrist:=false.
깊이 켜고 끄기: depth_switch_node(luco_vision) 가 깊이를 쓰는 라이프사이클 노드가 active 일 때만 켬
  헤드 ← lane_grid_node(2D 주행), box_pose_node / 손목(/camera/camera) ← box_pose_node.
  같은 노드가 victim_box_node 가 active 인 동안만 손목 컬러를 1920x1080 으로 올림 (끝나면 640x480 으로).
  depth_switch:=false 면 (손목 해상도 전환도 없음) 예전처럼 헤드 깊이 항상 켬, 손목 깊이 끔.
카메라 TF: 드라이버 프레임(head_d435_*, wrist_d435_*)을 URDF head_camera_link / wrist_camera_link 에
정적 TF 로 붙인다 (luco_vision/camera_frames.py). 영상 frame_id 로 base_link 까지 이어짐.
카메라 노출 / 화이트밸런스 고정: auto_exposure:=false exposure:=<값> gain:=<값> auto_wb:=false white_balance:=<값>
자동 노출은 기본으로 fps 우선 (ae_priority:=false, rgb_camera.auto_exposure_priority). 예전 동작은 ae_priority:=true

pan: control = pan_node (모터를 /lane/pan_target 으로 돌림, 각도 발행) / state = pan_state_node (읽기만, 고정)
     / none = 이미 다른 노드가 각도를 발행할 때. U2D2 는 한 프로그램만 쓸 수 있음.

카메라 장착 보정: check_camera_pose 가 저장한 보정 파일(기본 ~/.ros/lane_nav/camera_calib.yaml)이 있으면
lane_nav.yaml 다음에 읽어 camera_correction_deg / mount_correction_deg 를 덮어쓴다. calib:=<경로> 로 바꿈.
calib_tf:=true(기본)면 camera_calib_tf 가 같은 보정을 TF(robot_state_publisher URDF)에 넣는다
→ RViz · 모든 노드가 보정된 TF 를 보고, lane_grid_node 는 자체 보정을 끈다. 파일이 바뀌면 바로 반영.

위치 / 회전 기준 프레임 odom_frame: 기본 lio_world = 격자 · 경로를 FAST-LIO(라이다 + IMU) 좌표로 (2026-12-21 실차,
회전할 때 휠 yaw 오차로 차선이 두꺼워지던 문제). TF lio_world -> odom 은 FAST-LIO 가 wheel_odom:=true 로 떠 있어야 있음.
휠 오도메트리로: odom_frame:=odom. 빈 값('', bringup 의 lane_odom_frame 기본)도 lio_world.

bag 재생 (노트북): ros2 bag play <bag> --clock ... 과 함께
    ros2 launch lane_nav lane_nav.launch.py cameras:=false pan:=none path:=false use_sim_time:=true
"""
import os
import tempfile

from lane_nav import calib as calib_file

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node, SetParameter
from luco_vision.camera_frames import camera_name, static_tf_node

JPEG_QUALITY = 80


def cameras(context):
    lc = lambda n: LaunchConfiguration(n).perform(context)     # noqa: E731
    nodes = []
    if lc('cameras') != 'true':
        return nodes
    head = {
        # 프레임 이름 head_d435_* (URDF head_camera_link 와 겹치지 않게). URDF 에는 정적 TF 로 이음
        'camera_name': camera_name('head'),
        'serial_no': lc('head_serial'),
        'enable_color': True,
        'enable_depth': True,
        'enable_infra1': False,
        'enable_infra2': False,
        'rgb_camera.color_profile': lc('color_profile'),
        'depth_module.depth_profile': lc('depth_profile'),
        'align_depth.enable': True,
        'rgb_camera.enable_auto_exposure': lc('auto_exposure') == 'true',
        # 자동 노출이 노출을 확보하려고 fps 를 낮추지 않게 (끄면 15 fps 유지, 대신 gain 을 올림).
        # 2026-12-16: 켜져 있으면 어두운 카펫에서 9 fps + 흔들림. 끄고 15 fps, 선명도 약 +50%
        'rgb_camera.auto_exposure_priority': lc('ae_priority') == 'true',
        'rgb_camera.enable_auto_white_balance': lc('auto_wb') == 'true',
        '.camera.color.image_raw.compressed.jpeg_quality': JPEG_QUALITY,
    }
    if lc('auto_exposure') != 'true':
        head['rgb_camera.exposure'] = int(lc('exposure'))      # 0.1 ms 단위 (70 = 7 ms)
        head['rgb_camera.gain'] = int(lc('gain'))
    if lc('auto_wb') != 'true':
        head['rgb_camera.white_balance'] = float(lc('white_balance'))
    nodes.append(Node(package='realsense2_camera', executable='realsense2_camera_node',
                      namespace='head', name='camera', output='screen', parameters=[head]))
    nodes.append(static_tf_node('head'))            # head_camera_link → head_d435_link
    if lc('wrist') == 'true':
        nodes.append(Node(
            package='realsense2_camera', executable='realsense2_camera_node',
            namespace='camera', name='camera', output='screen',
            parameters=[{'camera_name': camera_name('wrist'), 'serial_no': lc('wrist_serial'),
                         'enable_color': True, 'enable_depth': False,
                         'align_depth.enable': True,     # 깊이는 depth_switch_node 가 켤 때만
                         'enable_infra1': False, 'enable_infra2': False,
                         'rgb_camera.color_profile': '640x480x15',
                         '.camera.color.image_raw.compressed.jpeg_quality': JPEG_QUALITY}]))
        nodes.append(static_tf_node('wrist'))       # wrist_camera_link → wrist_d435_link
    if lc('depth_switch') == 'true':
        nodes.append(Node(
            package='luco_vision', executable='depth_switch_node', output='screen',
            parameters=[{'cameras': ['head', 'wrist'] if lc('wrist') == 'true' else ['head'],
                         'wrist.camera_node': '/camera/camera'}]))
    return nodes


def frame_override(context):
    """lane_grid_node / lane_path_node 의 odom_frame 을 덮는 파일. 빈 값이면 lio_world (기본)."""
    frame = LaunchConfiguration('odom_frame').perform(context).strip() or 'lio_world'
    # dict 로 넘기면 /** 로 저장돼 노드 이름으로 적은 yaml 값에 밀림 -> 노드 이름을 적은 파일로
    f = tempfile.NamedTemporaryFile('w', prefix='lane_nav_frame_', suffix='.yaml', delete=False)
    f.write(''.join(f'{n}:\n  ros__parameters:\n    odom_frame: {frame}\n'
                    for n in ('lane_grid_node', 'lane_path_node')))
    f.close()
    print(f'[lane_nav] 격자 / 경로 프레임 = {frame}')
    return [f.name]


def grid_node(context):
    """lane_grid_node: lane_nav.yaml 다음에 보정 파일 (있으면)."""
    if LaunchConfiguration('grid').perform(context) != 'true':
        return []
    params = [LaunchConfiguration('params').perform(context)]
    path = os.path.expanduser(LaunchConfiguration('calib').perform(context))
    if os.path.isfile(path):
        params.append(path)
        print(f'[lane_nav] 카메라 보정 파일 적용: {path} {calib_file.load(path)}')
    else:
        print(f'[lane_nav] 카메라 보정 파일 없음 ({path}) -> lane_nav.yaml 값 사용')
    use_depth = LaunchConfiguration('use_depth').perform(context)
    if use_depth in ('true', 'false'):              # 비우면 yaml 값
        # dict 로 넘기면 /** (모든 노드) 로 저장돼, 노드 이름으로 적은 yaml 값에 밀림 → 이름을 적은 파일로
        f = tempfile.NamedTemporaryFile('w', prefix='lane_nav_', suffix='.yaml', delete=False)
        f.write(f'lane_grid_node:\n  ros__parameters:\n    use_depth: {use_depth}\n')
        f.close()
        params.append(f.name)
    params += frame_override(context)
    return [Node(package='lane_nav', executable='lane_grid_node', output='screen',
                 parameters=params + [autostart_param(context)])]


def autostart_param(context):
    return {'autostart': LaunchConfiguration('autostart').perform(context) == 'true'}


def path_node(context):
    if LaunchConfiguration('path').perform(context) != 'true':
        return []
    return [Node(package='lane_nav', executable='lane_path_node', output='screen',
                 parameters=[LaunchConfiguration('params').perform(context)]
                 + frame_override(context) + [autostart_param(context)])]


def pan_is(mode):
    return IfCondition(PythonExpression(["'", LaunchConfiguration('pan'), f"' == '{mode}'"]))


def generate_launch_description():
    share = get_package_share_directory('lane_nav')
    return LaunchDescription([
        DeclareLaunchArgument('cameras', default_value='true',
                              description='헤드(+손목) 카메라 띄우기. bringup 은 with_cameras:=false'),
        DeclareLaunchArgument('wrist', default_value='true', description='손목 카메라도 (팀원 설정)'),
        DeclareLaunchArgument('head_serial', default_value='233522070244'),
        DeclareLaunchArgument('wrist_serial', default_value='233522070302'),
        DeclareLaunchArgument('depth_switch', default_value='true',
                              description='깊이는 사용 노드(lane_grid / box_pose)가 active 일 때만'),
        DeclareLaunchArgument('color_profile', default_value='848x480x15'),
        DeclareLaunchArgument('depth_profile', default_value='848x480x15'),
        DeclareLaunchArgument('auto_exposure', default_value='true'),
        DeclareLaunchArgument('exposure', default_value='166',
                              description='auto_exposure:=false 일 때. 0.1 ms 단위 (블러 줄이려면 50~100)'),
        DeclareLaunchArgument('gain', default_value='64',
                              description='auto_exposure:=false 일 때 (어두우면 올림, 최대 128)'),
        DeclareLaunchArgument('ae_priority', default_value='false',
                              description='자동 노출이 fps 를 낮춰서라도 노출을 확보할지 (false = 15 fps 유지)'),
        DeclareLaunchArgument('auto_wb', default_value='true'),
        DeclareLaunchArgument('white_balance', default_value='4600'),
        DeclareLaunchArgument('pan', default_value='control',
                              description='control(pan_node) / state(pan_state_node) / none'),
        DeclareLaunchArgument('params',
                              default_value=os.path.join(share, 'config', 'lane_nav.yaml')),
        DeclareLaunchArgument('calib', default_value=calib_file.default_path(),
                              description='카메라 장착 보정 파일 (check_camera_pose 가 저장, 없으면 yaml 값)'),
        DeclareLaunchArgument('calib_tf', default_value='true',
                              description='true: camera_calib_tf 가 보정을 TF 에 넣음 (robot_state_publisher 필요)'),
        DeclareLaunchArgument('use_sim_time', default_value='false',
                              description='true: bag 재생 시간(/clock) 사용 (ros2 bag play --clock)'),
        DeclareLaunchArgument('use_depth', default_value='',
                              description='true / false 로 lane_grid_node 의 use_depth 를 덮어씀 '
                                          '(비우면 yaml). false = 깊이 없이 바닥 평면으로 투영'),
        DeclareLaunchArgument('odom_frame', default_value='lio_world',
                              description='격자 / 경로 좌표 프레임. lio_world (기본, 비워도) = FAST-LIO '
                                          '(라이다 + IMU) / odom = 휠 오도메트리'),
        DeclareLaunchArgument('grid', default_value='true', description='lane_grid_node'),
        DeclareLaunchArgument('autostart', default_value='true',
                              description='true: 격자 / 경로 노드가 바로 활성. false: 비활성으로 대기 '
                                          '(lane_drive 가 켜고 끔, lane_stack.launch.py)'),
        DeclareLaunchArgument('path', default_value='true', description='lane_path_node'),
        SetParameter(name='use_sim_time', value=LaunchConfiguration('use_sim_time')),  # 아래 모든 노드
        OpaqueFunction(function=cameras),
        Node(package='luco_vision', executable='pan_node', output='screen',
             parameters=[{'target_topic': '/lane/pan_target'}],
             condition=pan_is('control')),
        Node(package='luco_vision', executable='pan_state_node', output='screen',
             condition=pan_is('state')),
        Node(package='lane_nav', executable='camera_calib_tf', output='screen',
             parameters=[{'calib_file': LaunchConfiguration('calib'),
                          'params_file': LaunchConfiguration('params')}],
             condition=IfCondition(LaunchConfiguration('calib_tf'))),
        OpaqueFunction(function=grid_node),
        OpaqueFunction(function=path_node),
    ])
