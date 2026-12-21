"""차선 주행 전체 (팀 luco_bringup 이 with_lane:=true 로 부름): 카메라 + 격자 + 경로 + 제어기 + lane_drive.

노드는 모두 비활성(라이프사이클 inactive)으로 뜨고, 태스크 플래너가 /lane_drive/start 를 부르면 lane_drive 가
활성으로 바꾸고 출발한다. 끝나거나 취소되면 다시 비활성 (카메라는 계속 켜져 있음, 영상 처리 / 제어기만 쉼).
(luco3dnav mission 과 같은 방식)

    ros2 launch lane_nav lane_stack.launch.py      # 따로 켤 때 (bringup 은 with_cameras:=false)

pan (카메라 팬)
  none : 팬 안 씀. bringup 의 LucoPanFixed 가 0 도 (pan_fixed:=true). 팔과 같이 쓸 수 있음
  node : 출발할 때만 lane_drive 가 pan_node 를 실행 (끝나면 끔). 그동안 lane_drive 가 camera_pan_joint = 0 발행.
         bringup pan_fixed:=false 필요. 팔이 U2D2 를 쥐고 있으면 arm_release_service / arm_acquire_service 로
         풀고 다시 잡는다 (팀 팔 드라이버에 기능이 생기면). 팔 mock 이면 서비스 없이 됨
controller : 처음 주행 모드 rpp / mppi / mppi_lane (기본) / mppi_1218. 실행 중엔 luco_monitor 2D DRIVE 로
odom_frame : 격자 / 경로 좌표. lio_world (기본, 비워도) = FAST-LIO 위치 · 회전 (라이다 + IMU) / odom = 휠
use_lidar : 기본 false (헤드 깊이만). true 면 라이다 점군(/fastlio2/body_cloud_nav)도 (bringup with_nav:=true 필요)

두 include 는 각각 독립 범위(GroupAction scoped)로: launch 인자는 같은 범위에서 공유돼서, lane_nav.launch.py 의
params(lane_nav.yaml) 가 drive.launch.py 의 params 기본값(lane_drive.yaml)을 덮었음 (2026-12-16, 제어기 미설정)
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression


def generate_launch_description():
    share = get_package_share_directory('lane_nav')
    launch_dir, config_dir = os.path.join(share, 'launch'), os.path.join(share, 'config')
    pan = LaunchConfiguration('pan')
    is_node = PythonExpression(["'true' if '", pan, "' == 'node' else 'false'"])
    return LaunchDescription([
        DeclareLaunchArgument('pan', default_value='none', description='none / node (위 설명)'),
        DeclareLaunchArgument('controller', default_value='mppi_lane',
                              description='처음 주행 모드: rpp / mppi / mppi_lane / mppi_1218'),
        DeclareLaunchArgument('with_mppi', default_value='true',
                              description='false: MPPI 제어기를 띄우지 않음 (RPP 만)'),
        DeclareLaunchArgument('use_lidar', default_value='false'),
        DeclareLaunchArgument('odom_frame', default_value='lio_world',
                              description='격자 / 경로 좌표: lio_world (기본, FAST-LIO) / odom (휠)'),
        DeclareLaunchArgument('arm_release_service', default_value=''),
        DeclareLaunchArgument('arm_acquire_service', default_value=''),
        DeclareLaunchArgument('wrist', default_value='true', description='손목 카메라도 (팀원 설정)'),
        DeclareLaunchArgument('cameras', default_value='true',
                              description='false: 카메라 없이 (노트북 시험)'),
        DeclareLaunchArgument('calib_tf', default_value='true',
                              description='카메라 장착 보정을 TF 에 넣음 (camera_calib_tf)'),
        GroupAction(scoped=True, actions=[IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(launch_dir, 'lane_nav.launch.py')),
            launch_arguments={'pan': 'none', 'wrist': LaunchConfiguration('wrist'),
                              'autostart': 'false',
                              'calib_tf': LaunchConfiguration('calib_tf'),
                              'cameras': LaunchConfiguration('cameras'),
                              'odom_frame': LaunchConfiguration('odom_frame'),
                              'params': os.path.join(config_dir, 'lane_nav.yaml')}.items())]),
        GroupAction(scoped=True, actions=[IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(launch_dir, 'drive.launch.py')),
            launch_arguments={'params': os.path.join(config_dir, 'lane_drive.yaml'),
                              'controller': LaunchConfiguration('controller'),
                              'with_mppi': LaunchConfiguration('with_mppi'),
                              'use_lidar': LaunchConfiguration('use_lidar'),
                              'pan_mode': pan, 'pan_fixed_publish': is_node,
                              'arm_release_service': LaunchConfiguration('arm_release_service'),
                              'arm_acquire_service': LaunchConfiguration('arm_acquire_service'),
                              }.items())]),
    ])
