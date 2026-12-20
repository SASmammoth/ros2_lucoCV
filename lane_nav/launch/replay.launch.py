"""bag 재생으로 lane_nav 시험 (노트북). 로봇과 섞이지 않게 로봇 도메인(lucoon) 없이 실행.

    ros2 launch lane_nav replay.launch.py bag:=~/bags/lane_1216_0126_main use_depth:=false
    ros2 launch lane_nav replay.launch.py bag:=~/bags/lane_XXXX compressed:=true     # 압축 토픽 녹화
    ros2 launch lane_nav replay.launch.py bag:=~/bags/a_main,~/bags/a_depth          # 여러 개

하는 일
  1. ros2 bag play --clock: 입력 토픽만 (영상, camera_info, TF, joint_states, odom).
     녹화된 /lane/* 출력은 재생하지 않음 (여기서 다시 계산하므로).
  2. compressed:=true 면 압축 영상을 원본 토픽으로 되돌림 (image_transport republish)
       /head/camera/color/image_raw/compressed (JPEG)                         -> .../color/image_raw
       /head/camera/aligned_depth_to_color/image_raw/compressedDepth (PNG)     -> .../image_raw
  3. lane_nav.launch.py 를 카메라 / pan 없이 use_sim_time:=true 로 (보정 파일, use_depth 그대로 넘김)

rviz 는 따로: rviz2 (Fixed Frame odom). 재생 키: 스페이스 = 멈춤, 위/아래 = 속도.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription,
                            OpaqueFunction, TimerAction)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

COLOR = '/head/camera/color/image_raw'
DEPTH = '/head/camera/aligned_depth_to_color/image_raw'
INPUTS = ['/head/camera/color/camera_info', '/tf', '/tf_static', '/joint_states',
          '/diff_drive_controller/odom']


def play(context):
    lc = lambda n: LaunchConfiguration(n).perform(context)     # noqa: E731
    bags = [os.path.expanduser(b.strip()) for b in lc('bag').split(',') if b.strip()]
    if not bags:
        raise RuntimeError('bag:=<폴더 또는 .mcap> 를 줄 것 (여러 개는 쉼표로)')
    for b in bags:
        if not os.path.exists(b):
            raise RuntimeError(f'bag 없음: {b}')
    compressed = lc('compressed') == 'true'
    topics = INPUTS + ([COLOR + '/compressed', DEPTH + '/compressedDepth'] if compressed
                       else [COLOR, DEPTH])
    cmd = ['ros2', 'bag', 'play', '--clock', '--rate', lc('rate'), '--topics', *topics]
    for b in bags:
        cmd += ['-i', b]
    out = []
    if float(lc('start')) > 0:
        cmd += ['--start-offset', lc('start')]
        # /tf_static 은 bag 맨 앞에 한 번만 있어서 건너뛰면 base_front 등이 사라짐 → 따로 처음부터 (clock 없이)
        static = ['ros2', 'bag', 'play', '--topics', '/tf_static']
        for b in bags:
            static += ['-i', b]
        out.append(TimerAction(period=float(lc('delay')),
                               actions=[ExecuteProcess(cmd=static, output='screen')]))
    if compressed:
        for name, base, transport in (('republish_color', COLOR, 'compressed'),
                                      ('republish_depth', DEPTH, 'compressedDepth')):
            out.append(Node(package='image_transport', executable='republish', name=name,
                            parameters=[{'in_transport': transport, 'out_transport': 'raw',
                                         'use_sim_time': True}],
                            remappings=[(f'in/{transport}', f'{base}/{transport}'),
                                        ('out', base)]))
    # 노드들이 뜨고 구독을 맺은 뒤 재생 (처음 tf_static / camera_info 를 놓치지 않게)
    out.append(TimerAction(period=float(lc('delay')),
                           actions=[ExecuteProcess(cmd=cmd, output='screen')]))
    return out


def generate_launch_description():
    lane = os.path.join(get_package_share_directory('lane_nav'), 'launch', 'lane_nav.launch.py')
    return LaunchDescription([
        DeclareLaunchArgument('bag', default_value='',
                              description='bag 폴더 또는 .mcap. 여러 개(녹화기 두 개)는 쉼표로'),
        DeclareLaunchArgument('compressed', default_value='false',
                              description='true: 압축 영상 토픽으로 녹화한 bag'),
        DeclareLaunchArgument('use_depth', default_value='',
                              description='false: 깊이 없이 (깊이가 없는 bag). 비우면 yaml'),
        DeclareLaunchArgument('path', default_value='true', description='lane_path_node 도'),
        DeclareLaunchArgument('rate', default_value='1.0'),
        DeclareLaunchArgument('start', default_value='0.0', description='처음부터 건너뛸 초'),
        DeclareLaunchArgument('delay', default_value='3.0', description='노드가 뜬 뒤 재생까지 (초)'),
        DeclareLaunchArgument('odom_frame', default_value='odom',
                              description='격자 / 경로 좌표. bag 에는 FAST-LIO TF 가 없을 수 있어 기본 odom '
                                          '(lane_nav.launch.py 기본은 lio_world)'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(lane),
            launch_arguments={'cameras': 'false', 'pan': 'none', 'use_sim_time': 'true',
                              'use_depth': LaunchConfiguration('use_depth'),
                              'odom_frame': LaunchConfiguration('odom_frame'),
                              'path': LaunchConfiguration('path')}.items()),
        OpaqueFunction(function=play),
    ])
