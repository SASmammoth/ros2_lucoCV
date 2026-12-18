"""차선 주행 제어 (4단계): 전용 제어기 + 충돌 감시 + lane_drive. lane_nav.launch.py (인식 + 경로) 와 같이. 로봇 PC.

    ros2 launch luco_bringup luco.launch.py with_cameras:=false use_mock_arm:=true pan_fixed:=false
    ros2 launch lane_nav lane_nav.launch.py
    ros2 launch lane_nav drive.launch.py                         # 제어기 RPP (기본)
    ros2 launch lane_nav drive.launch.py controller:=mppi        # 제어기 MPPI
    ros2 service call /lane_drive/start std_srvs/srv/Trigger      # 출발 (조이스틱을 손에 쥐고: 스틱이 항상 우선)
    ros2 topic echo /lane_drive/status
    ros2 service call /lane_drive/cancel std_srvs/srv/Trigger     # 정지

설정 파일 (luco3dnav navigation.launch.py 의 params_file 처럼 Nav2 설정 파일을 통째로 주입)
  nav2_params  Nav2 노드(controller_server / local_costmap / collision_monitor). 비우면 controller 로 고름:
               controller:=rpp -> config/nav2_rpp.yaml, controller:=mppi -> config/nav2_mppi.yaml
  params       lane_drive 노드 (config/lane_drive.yaml). 제어기와 상관없음 (controller_id LaneFollow 공통)

띄우는 것 (/lane 네임스페이스: 팀 Nav2 의 controller_server / collision_monitor 와 겹치지 않게)
  /lane/controller_server   RPP 또는 MPPI (nav2_params 의 LaneFollow) + 지역 지도 (라이다 + 헤드 깊이)
  /lane/collision_monitor   마지막 안전장치. 제어기 cmd_vel_raw -> cmd_vel_safe -> cmd_out
  /lane_drive               /lane/path -> /lane/follow_path, /lane_drive/start·status·cancel
                            + 라이프사이클 관리: 위 두 노드와 lane_grid_node / lane_path_node 를 켜지면 비활성,
                              출발할 때 활성, 끝나면 비활성 (nav2 lifecycle_manager 는 안 씀)
  manage_lane_nodes:=false : lane_grid_node / lane_path_node 는 건드리지 않음 (제어기 / 충돌 감시만)

cmd_out 기본 /drive_guard/cmd_vel (base_footprint 기준이라 front_drive 안 거침).
use_lidar (기본 false) : 라이다 점군(/fastlio2/body_cloud_nav)을 충돌 감시 / 지역 지도에 쓸지.
  2026-12-16: FAST-LIO 가 밀려 점군이 1 초 넘게 늦으면 collision_monitor 가 'invalid source' 로 계속 멈춤
  (188 초에 84 번, 제어기 105) -> 기본은 헤드 깊이(/lane/obstacles)만. 켜려면 use_lidar:=true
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
    controller = lc('controller')
    if controller not in ('rpp', 'mppi'):
        raise RuntimeError(f"controller:={controller} -> rpp / mppi 중 하나")
    nav2_params = lc('nav2_params') or os.path.join(
        get_package_share_directory('lane_nav'), 'config', f'nav2_{controller}.yaml')
    use_cm = lc('use_collision_monitor') == 'true'
    use_lidar = lc('use_lidar') == 'true'
    # 노드 이름을 적은 덮어쓰기 파일 (dict 로 넘기면 /** 로 저장돼 yaml 의 노드 이름 값에 밀림)
    managed = ['lane/controller_server'] + (['lane/collision_monitor'] if use_cm else [])
    if lc('manage_lane_nodes') == 'true':
        managed += ['lane_grid_node', 'lane_path_node']
    over = (f'/lane/collision_monitor:\n  ros__parameters:\n'
            f'    lidar.enabled: {"true" if use_lidar else "false"}\n'
            f'/lane/local_costmap/local_costmap:\n  ros__parameters:\n    stvl_layer:\n'
            f'      observation_sources: '
            f'{"lidar_mark lidar_clear depth_mark" if use_lidar else "depth_mark"}\n'
            f'/lane_drive:\n  ros__parameters:\n    wait_start: {lc("wait_start")}\n'
            f'    managed_nodes: {managed}\n'
            f'    pan_mode: {lc("pan_mode")}\n'
            f'    pan_fixed_publish: {lc("pan_fixed_publish")}\n'
            f'    arm_release_service: "{lc("arm_release_service")}"\n'
            f'    arm_acquire_service: "{lc("arm_acquire_service")}"\n')
    f = tempfile.NamedTemporaryFile('w', prefix='lane_drive_', suffix='.yaml', delete=False)
    f.write(over)
    f.close()
    nav2_files = [nav2_params, f.name]      # Nav2 노드: 제어기별 nav2 yaml + launch 덮어쓰기
    drive_files = [params, f.name]          # lane_drive
    out = [
        Node(package='nav2_controller', executable='controller_server', name='controller_server',
             namespace='lane', output='screen', parameters=nav2_files,
             remappings=[('cmd_vel', 'cmd_vel_raw' if use_cm else lc('cmd_out'))]),
        Node(package='lane_nav', executable='lane_drive', name='lane_drive', output='screen',
             parameters=drive_files),
    ]
    if use_cm:
        out.append(Node(package='nav2_collision_monitor', executable='collision_monitor',
                        name='collision_monitor', namespace='lane', output='screen',
                        parameters=nav2_files, remappings=[('cmd_vel_safe', lc('cmd_out'))]))
    print(f'[drive] 제어기 {controller} ({os.path.basename(nav2_params)}), 충돌 감시 {"켬" if use_cm else "끔"}, 라이다 {"씀" if use_lidar else "안 씀"}, '
          f'명령 -> {lc("cmd_out")}, 팬 {lc("pan_mode")}')
    return out


def generate_launch_description():
    share = get_package_share_directory('lane_nav')
    return LaunchDescription([
        DeclareLaunchArgument('params',
                              default_value=os.path.join(share, 'config', 'lane_drive.yaml'),
                              description='lane_drive 노드 설정'),
        DeclareLaunchArgument('controller', default_value='rpp',
                              description='rpp: config/nav2_rpp.yaml / mppi: config/nav2_mppi.yaml'),
        DeclareLaunchArgument('nav2_params', default_value='',
                              description='Nav2 설정 파일을 직접 지정 (비우면 controller 로 고름)'),
        DeclareLaunchArgument('cmd_out', default_value='/drive_guard/cmd_vel',
                              description='최종 속도 명령 (TwistStamped, base_footprint). '
                                          '시험: /lane/cmd_test'),
        DeclareLaunchArgument('use_collision_monitor', default_value='true',
                              description='false: 제어기 명령을 바로 cmd_out 으로 (4-1 과 같음)'),
        DeclareLaunchArgument('use_lidar', default_value='false',
                              description='true: 라이다 점군도 충돌 감시 / 지역 지도에 (기본은 헤드 깊이만)'),
        DeclareLaunchArgument('manage_lane_nodes', default_value='true',
                              description='true: lane_drive 가 lane_grid_node / lane_path_node 도 '
                                          '출발할 때 활성, 끝나면 비활성으로'),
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
