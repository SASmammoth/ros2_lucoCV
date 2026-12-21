"""
상자 자세 추정에 필요한 것을 한 번에 실행.

    realsense 헤드 + 손목(align_depth) + 카메라 TF + pan_state_node + robot_state_publisher
    + box_detector_node (YOLO) + box_pose_node (위치 추정)

헤드 카메라는 bringup(lane_nav) 과 같게 /head/camera/... 로, 프레임은 head_d435_* 로 띄우고
head_camera_link → head_d435_link 정적 TF 로 URDF 에 붙임 (luco_vision/camera_frames.py).
손목(arm) 카메라는 팀 설정과 같은 /camera/camera/... (정렬 깊이), 프레임 wrist_d435_* → wrist_camera_link.
손목 카메라 TF 는 팔 관절을 거치므로 팔 /joint_states 가 있어야 함 (팔 드라이버 / bringup).
깊이는 depth_switch_node 가 box_pose_node(/lane_grid_node) 가 active 일 때만 켬 (depth_switch:=false 면 항상 켬).

사용 (미니PC):
    source ~/luco_ws/install/setup.bash
    ros2 launch box_pose box_pose.launch.py

이미 켜져 있는 것은 끄기: camera:=false, wrist:=false, pan:=false, rsp:=false
(로봇 bringup 사용 시 rsp:=false. 같은 카메라를 두 곳에서 열 수 없음).
단독 시험용. 로봇에서는 luco_bringup 이 box_pose_node 를 unconfigured 로 띄움 (README).
box_detector_node / box_pose_node 는 라이프사이클 노드. autostart:=false 면 unconfigured 로 대기
(box_pose_node 만. 검출 노드는 detector_autostart). box_pose_node 의 상자 추정은 검출 노드 결과를 씀.
openvino 가 venv 에 있으면 검출 노드는 ~/venvs/vision 을 자동으로 씀. 다른 곳이면 python:=<경로>.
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
from luco_vision.camera_frames import camera_name, static_tf_node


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
        ('serial_no', '233522070244'),          # 헤드 D435
        ('wrist', 'true'),                      # 손목 D435 도 (깊이 켬)
        ('wrist_serial', '233522070302'),       # 손목 D435
        ('depth_switch', 'true'),               # 깊이는 사용 노드가 active 일 때만 (luco_vision)
        ('auto_period', '3.0'),                 # 0 이면 ~/estimate 호출 때만 추정
        ('autostart', 'true'),                  # false: unconfigured 로 대기
        ('detector', 'true'),                   # YOLO 검출 노드 (bringup 이 띄우면 false)
        ('detector_autostart', 'true'),
        ('python', venv if os.path.exists(venv) else ''),
        ('params', params),
    ]
    camera = IfCondition(LaunchConfiguration('camera'))
    camera_params = {
        'camera_name': camera_name('head'),     # 프레임 head_d435_* (토픽은 /head/camera/...)
        'serial_no': ParameterValue(LaunchConfiguration('serial_no'), value_type=str),
        'enable_color': True,
        'enable_depth': True,
        'enable_infra1': False,
        'enable_infra2': False,
        'align_depth.enable': True,
        'rgb_camera.color_profile': '1280x720x15',
        'depth_module.depth_profile': '848x480x15',
        'spatial_filter.enable': True,
        'temporal_filter.enable': True,
        'pointcloud.enable': ParameterValue(LaunchConfiguration('pointcloud'), value_type=bool),
    }
    wrist = IfCondition(LaunchConfiguration('wrist'))
    wrist_params = dict(camera_params, **{
        'camera_name': camera_name('wrist'),    # 프레임 wrist_d435_* (토픽은 /camera/camera/...)
        'serial_no': ParameterValue(LaunchConfiguration('wrist_serial'), value_type=str),
        'rgb_camera.color_profile': '640x480x15',
        'depth_module.depth_profile': '640x480x15',
    })
    return LaunchDescription(
        [DeclareLaunchArgument(name, default_value=value) for name, value in args] + [
            Node(package='realsense2_camera', executable='realsense2_camera_node',
                 namespace='head', name='camera', output='screen', parameters=[camera_params],
                 condition=camera),
            static_tf_node('head', condition=camera),     # head_camera_link → head_d435_link
            Node(package='realsense2_camera', executable='realsense2_camera_node',
                 namespace='camera', name='camera', output='screen', parameters=[wrist_params],
                 condition=wrist),
            static_tf_node('wrist', condition=wrist),     # wrist_camera_link → wrist_d435_link
            Node(package='luco_vision', executable='depth_switch_node', output='screen',
                 condition=IfCondition(LaunchConfiguration('depth_switch'))),
            include('luco_vision', 'rsp.launch.py', 'rsp'),
            Node(package='luco_vision', executable='pan_state_node', output='screen',
                 condition=IfCondition(LaunchConfiguration('pan'))),
            Node(package='box_pose', executable='box_detector_node', output='screen',
                 prefix=LaunchConfiguration('python'),
                 condition=IfCondition(LaunchConfiguration('detector')),
                 parameters=[LaunchConfiguration('params'), {
                     'autostart': ParameterValue(LaunchConfiguration('detector_autostart'),
                                                 value_type=bool)}]),
            Node(package='box_pose', executable='box_pose_node', output='screen',
                 prefix=LaunchConfiguration('python'),
                 parameters=[LaunchConfiguration('params'), {
                     'auto_period': ParameterValue(LaunchConfiguration('auto_period'),
                                                   value_type=float),
                     'autostart': ParameterValue(LaunchConfiguration('autostart'),
                                                 value_type=bool)}]),
        ])
