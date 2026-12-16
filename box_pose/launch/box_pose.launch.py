"""
상자 자세 추정에 필요한 것을 한 번에 실행.

    realsense(align_depth) + pan_state_node + robot_state_publisher(luco URDF) + box_pose_node

사용 (미니PC):
    source ~/luco_ws/install/setup.bash
    ros2 launch box_pose box_pose.launch.py

이미 켜져 있는 것은 끄기: camera:=false, pan:=false, rsp:=false (로봇 bringup 사용 시 rsp:=false).
단독 시험용. 로봇에서는 luco_bringup 이 box_pose_node 를 unconfigured 로 띄움 (README).
box_pose_node 는 라이프사이클 노드. autostart:=false 면 unconfigured 로 대기.
openvino 가 venv 에 있으면 ~/venvs/vision 을 자동으로 씀. 다른 곳이면 python:=<경로>.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def include(package, launch_file, condition, arguments=None):
    path = os.path.join(get_package_share_directory(package), 'launch', launch_file)
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(path), launch_arguments=(arguments or {}).items(),
        condition=IfCondition(LaunchConfiguration(condition)))


def generate_launch_description():
    venv = os.path.expanduser('~/venvs/vision/bin/python')
    params = os.path.join(get_package_share_directory('box_pose'), 'config', 'box_pose.yaml')
    args = [
        ('camera', 'true'), ('pan', 'true'), ('rsp', 'true'),
        ('pointcloud', 'false'),                # 포인트클라우드 토픽 (대역폭 큼)
        ('serial_no', "'233522070244'"),        # 헤드 D435
        ('auto_period', '3.0'),                 # 0 이면 ~/estimate 호출 때만 추정
        ('autostart', 'true'),                  # false: unconfigured 로 대기
        ('python', venv if os.path.exists(venv) else ''),
        ('params', params),
    ]
    camera_args = {
        'serial_no': LaunchConfiguration('serial_no'),
        'align_depth.enable': 'true',
        'rgb_camera.color_profile': '1280x720x15',
        'depth_module.depth_profile': '848x480x15',
        'spatial_filter.enable': 'true',
        'temporal_filter.enable': 'true',
        'pointcloud.enable': LaunchConfiguration('pointcloud'),
    }
    return LaunchDescription(
        [DeclareLaunchArgument(name, default_value=value) for name, value in args] + [
            include('realsense2_camera', 'rs_launch.py', 'camera', camera_args),
            include('luco_vision', 'rsp.launch.py', 'rsp'),
            # realsense TF 를 URDF 에 연결 (RViz 에서 영상·점군 표시용).
            # camera_link(왼쪽 IR)는 head_camera_link(본체 앞면 가운데)에서 왼쪽 17.5mm
            Node(package='tf2_ros', executable='static_transform_publisher',
                 condition=IfCondition(LaunchConfiguration('camera')),
                 arguments=['--x', '-0.0023', '--y', '0.0175', '--z', '0',
                            '--frame-id', 'head_camera_link',
                            '--child-frame-id', 'camera_link']),
            Node(package='luco_vision', executable='pan_state_node', output='screen',
                 condition=IfCondition(LaunchConfiguration('pan'))),
            Node(package='box_pose', executable='box_pose_node', output='screen',
                 prefix=LaunchConfiguration('python'),
                 parameters=[LaunchConfiguration('params'), {
                     'auto_period': ParameterValue(LaunchConfiguration('auto_period'),
                                                   value_type=float),
                     'autostart': ParameterValue(LaunchConfiguration('autostart'),
                                                 value_type=bool)}]),
        ])
