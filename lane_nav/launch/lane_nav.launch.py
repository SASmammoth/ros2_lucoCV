"""차선 주행 2단계: 헤드 카메라(848x480 + 정렬 깊이) + pan 각도 + lane_grid_node. 로봇 PC 에서 실행.

로봇 bringup 은 카메라 없이 켤 것 (헤드 카메라를 이 launch 가 우리 설정으로 띄움):
    ros2 launch luco_bringup luco.launch.py with_cameras:=false
    ros2 launch lane_nav lane_nav.launch.py

손목 카메라도 팀원 설정(컬러 640x480x15)으로 같이 띄운다 (GUI 영상 유지). 끄려면 wrist:=false.
카메라 노출 / 화이트밸런스 고정: auto_exposure:=false exposure:=<값> auto_wb:=false white_balance:=<값>
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

JPEG_QUALITY = 80


def cameras(context):
    lc = lambda n: LaunchConfiguration(n).perform(context)     # noqa: E731
    nodes = []
    if lc('cameras') != 'true':
        return nodes
    head = {
        'camera_name': 'head_camera',
        'serial_no': lc('head_serial'),
        'enable_color': True,
        'enable_depth': True,
        'enable_infra1': False,
        'enable_infra2': False,
        'rgb_camera.color_profile': lc('color_profile'),
        'depth_module.depth_profile': lc('depth_profile'),
        'align_depth.enable': True,
        'rgb_camera.enable_auto_exposure': lc('auto_exposure') == 'true',
        'rgb_camera.enable_auto_white_balance': lc('auto_wb') == 'true',
        '.camera.color.image_raw.compressed.jpeg_quality': JPEG_QUALITY,
    }
    if lc('auto_exposure') != 'true':
        head['rgb_camera.exposure'] = int(lc('exposure'))
    if lc('auto_wb') != 'true':
        head['rgb_camera.white_balance'] = float(lc('white_balance'))
    nodes.append(Node(package='realsense2_camera', executable='realsense2_camera_node',
                      namespace='head', name='camera', output='screen', parameters=[head]))
    if lc('wrist') == 'true':
        nodes.append(Node(
            package='realsense2_camera', executable='realsense2_camera_node',
            namespace='camera', name='camera', output='screen',
            parameters=[{'camera_name': 'camera', 'serial_no': lc('wrist_serial'),
                         'enable_color': True, 'enable_depth': False,
                         'enable_infra1': False, 'enable_infra2': False,
                         'rgb_camera.color_profile': '640x480x15',
                         '.camera.color.image_raw.compressed.jpeg_quality': JPEG_QUALITY}]))
    return nodes


def generate_launch_description():
    share = get_package_share_directory('lane_nav')
    return LaunchDescription([
        DeclareLaunchArgument('cameras', default_value='true',
                              description='헤드(+손목) 카메라 띄우기. bringup 은 with_cameras:=false'),
        DeclareLaunchArgument('wrist', default_value='true', description='손목 카메라도 (팀원 설정)'),
        DeclareLaunchArgument('head_serial', default_value='233522070244'),
        DeclareLaunchArgument('wrist_serial', default_value='233522070302'),
        DeclareLaunchArgument('color_profile', default_value='848x480x15'),
        DeclareLaunchArgument('depth_profile', default_value='848x480x15'),
        DeclareLaunchArgument('auto_exposure', default_value='true'),
        DeclareLaunchArgument('exposure', default_value='166'),
        DeclareLaunchArgument('auto_wb', default_value='true'),
        DeclareLaunchArgument('white_balance', default_value='4600'),
        DeclareLaunchArgument('pan', default_value='true',
                              description='pan_state_node (pan 각도 → TF). 이미 떠 있으면 false'),
        DeclareLaunchArgument('params',
                              default_value=os.path.join(share, 'config', 'lane_nav.yaml')),
        DeclareLaunchArgument('grid', default_value='true', description='lane_grid_node'),
        OpaqueFunction(function=cameras),
        Node(package='luco_vision', executable='pan_state_node', output='screen',
             condition=IfCondition(LaunchConfiguration('pan'))),
        Node(package='lane_nav', executable='lane_grid_node', output='screen',
             parameters=[LaunchConfiguration('params')],
             condition=IfCondition(LaunchConfiguration('grid'))),
    ])
