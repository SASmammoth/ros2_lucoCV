"""차선 주행 제어 (4단계): 전용 제어기 + 충돌 감시 + lane_drive. lane_nav.launch.py (인식 + 경로) 와 같이. 로봇 PC.

    ros2 launch luco_bringup luco.launch.py with_cameras:=false use_mock_arm:=true pan_fixed:=false
    ros2 launch lane_nav lane_nav.launch.py
    ros2 launch lane_nav drive.launch.py
    ros2 service call /lane_drive/start std_srvs/srv/Trigger      # 출발 (조이스틱을 손에 쥐고: 스틱이 항상 우선)
    ros2 topic echo /lane_drive/status
    ros2 service call /lane_drive/cancel std_srvs/srv/Trigger     # 정지

띄우는 것 (/lane 네임스페이스: 팀 Nav2 의 controller_server / collision_monitor 와 겹치지 않게)
  /lane/controller_server   RPP (config/lane_drive.yaml 의 LaneFollow) + 지역 지도 (라이다 + 헤드 깊이)
  /lane/collision_monitor   마지막 안전장치. 제어기 cmd_vel_raw -> cmd_vel_safe -> cmd_out
  /lane/lifecycle_manager   위 두 노드 자동 활성화
  /lane_drive               /lane/path -> /lane/follow_path, /lane_drive/start·status·cancel

cmd_out 기본 /drive_guard/cmd_vel (base_footprint 기준이라 front_drive 안 거침).
use_lidar:=false : bringup 을 with_nav:=false 로 켜서 라이다 점군(/fastlio2/body_cloud_nav)이 없을 때.
  (안 끄면 collision_monitor 가 라이다 자료가 없다고 멈출 수 있음)
bag 재생으로 시험할 때는 cmd_out:=/lane/cmd_test 처럼 바퀴와 상관없는 토픽으로.
"""
import os
import tempfile

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, SetParameter


def nodes(context):
    lc = lambda n: LaunchConfiguration(n).perform(context)     # noqa: E731
    params = lc('params')
    use_cm = lc('use_collision_monitor') == 'true'
    use_lidar = lc('use_lidar') == 'true'
    # 노드 이름을 적은 덮어쓰기 파일 (dict 로 넘기면 /** 로 저장돼 yaml 의 노드 이름 값에 밀림)
    managed = ['controller_server'] + (['collision_monitor'] if use_cm else [])
    over = (f'/lane/lifecycle_manager:\n  ros__parameters:\n    node_names: {managed}\n'
            f'/lane/collision_monitor:\n  ros__parameters:\n'
            f'    lidar.enabled: {"true" if use_lidar else "false"}\n'
            f'/lane_drive:\n  ros__parameters:\n    wait_start: {lc("wait_start")}\n'
            f'    pan_mode: {lc("pan_mode")}\n'
            f'    pan_fixed_publish: {lc("pan_fixed_publish")}\n'
            f'    arm_release_service: "{lc("arm_release_service")}"\n'
            f'    arm_acquire_service: "{lc("arm_acquire_service")}"\n')
    f = tempfile.NamedTemporaryFile('w', prefix='lane_drive_', suffix='.yaml', delete=False)
    f.write(over)
    f.close()
    files = [params, f.name]
    out = [
        Node(package='nav2_controller', executable='controller_server', name='controller_server',
             namespace='lane', output='screen', parameters=files,
             remappings=[('cmd_vel', 'cmd_vel_raw' if use_cm else lc('cmd_out'))]),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
             name='lifecycle_manager', namespace='lane', output='screen', parameters=files),
        Node(package='lane_nav', executable='lane_drive', name='lane_drive', output='screen',
             parameters=files),
    ]
    if use_cm:
        out.append(Node(package='nav2_collision_monitor', executable='collision_monitor',
                        name='collision_monitor', namespace='lane', output='screen',
                        parameters=files, remappings=[('cmd_vel_safe', lc('cmd_out'))]))
    print(f'[drive] 충돌 감시 {"켬" if use_cm else "끔"}, 라이다 {"씀" if use_lidar else "안 씀"}, '
          f'명령 -> {lc("cmd_out")}, 팬 {lc("pan_mode")}')
    return out


def generate_launch_description():
    share = get_package_share_directory('lane_nav')
    return LaunchDescription([
        DeclareLaunchArgument('params',
                              default_value=os.path.join(share, 'config', 'lane_drive.yaml')),
        DeclareLaunchArgument('cmd_out', default_value='/drive_guard/cmd_vel',
                              description='최종 속도 명령 (TwistStamped, base_footprint). '
                                          '시험: /lane/cmd_test'),
        DeclareLaunchArgument('use_collision_monitor', default_value='true',
                              description='false: 제어기 명령을 바로 cmd_out 으로 (4-1 과 같음)'),
        DeclareLaunchArgument('use_lidar', default_value='true',
                              description='false: 라이다 점군이 없을 때 (bringup with_nav:=false)'),
        DeclareLaunchArgument('wait_start', default_value='true',
                              description='true: /lane_drive/start 를 기다림 / false: 켜자마자 출발'),
        DeclareLaunchArgument('pan_mode', default_value='none',
                              description='none: 팬 안 건드림 / node: 출발할 때만 pan_node 실행 (lane_drive)'),
        DeclareLaunchArgument('pan_fixed_publish', default_value='false',
                              description='true: pan_node 가 없을 때 camera_pan_joint = 0 발행 '
                                          '(bringup pan_fixed:=false 일 때)'),
        DeclareLaunchArgument('arm_release_service', default_value='',
                              description='출발 전에 부를 팔 U2D2 해제 서비스 (Trigger). 비우면 안 부름'),
        DeclareLaunchArgument('arm_acquire_service', default_value='',
                              description='끝난 뒤 부를 팔 U2D2 다시 잡기 서비스 (Trigger)'),
        DeclareLaunchArgument('use_sim_time', default_value='false',
                              description='bag 재생 (replay.launch.py 와 같이)'),
        SetParameter(name='use_sim_time', value=LaunchConfiguration('use_sim_time')),
        OpaqueFunction(function=nodes),
    ])
