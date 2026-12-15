"""차선 주행 제어 (4단계): 전용 제어기 + lane_drive. lane_nav.launch.py (인식 + 경로) 와 같이 띄운다. 로봇 PC 에서.

    ros2 launch luco_bringup luco.launch.py with_cameras:=false use_mock_arm:=true pan_fixed:=false
    ros2 launch lane_nav lane_nav.launch.py
    ros2 launch lane_nav drive.launch.py
    ros2 service call /lane_drive/start std_srvs/srv/Trigger      # 출발 (조이스틱을 손에 쥐고: 스틱이 항상 우선)
    ros2 topic echo /lane_drive/status
    ros2 service call /lane_drive/cancel std_srvs/srv/Trigger     # 정지

띄우는 것 (/lane 네임스페이스: 팀 Nav2 의 controller_server / follow_path 와 겹치지 않게)
  /lane/controller_server   RPP (config/lane_drive.yaml 의 LaneFollow). cmd_vel -> cmd_out
  /lane/lifecycle_manager   controller_server 자동 활성화
  /lane_drive               /lane/path -> /lane/follow_path, /lane_drive/start·status·cancel

cmd_out 기본 /drive_guard/cmd_vel (팀 drive_guard 가 바퀴를 확인하며 내보냄. base_footprint 기준이라 front_drive 안 거침)
bag 재생으로 시험할 때는 cmd_out:=/lane/cmd_test 처럼 바퀴와 상관없는 토픽으로.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, SetParameter


def generate_launch_description():
    share = get_package_share_directory('lane_nav')
    params = LaunchConfiguration('params')
    return LaunchDescription([
        DeclareLaunchArgument('params',
                              default_value=os.path.join(share, 'config', 'lane_drive.yaml')),
        DeclareLaunchArgument('cmd_out', default_value='/drive_guard/cmd_vel',
                              description='제어기 속도 명령 (TwistStamped, base_footprint). '
                                          '시험: /lane/cmd_test'),
        DeclareLaunchArgument('wait_start', default_value='true',
                              description='true: /lane_drive/start 를 기다림 / false: 켜자마자 출발'),
        DeclareLaunchArgument('use_sim_time', default_value='false',
                              description='bag 재생 (replay.launch.py 와 같이)'),
        SetParameter(name='use_sim_time', value=LaunchConfiguration('use_sim_time')),
        Node(package='nav2_controller', executable='controller_server', name='controller_server',
             namespace='lane', output='screen', parameters=[params],
             remappings=[('cmd_vel', LaunchConfiguration('cmd_out'))]),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
             name='lifecycle_manager', namespace='lane', output='screen', parameters=[params]),
        Node(package='lane_nav', executable='lane_drive', name='lane_drive', output='screen',
             parameters=[params, {'wait_start': LaunchConfiguration('wait_start')}]),
    ])
