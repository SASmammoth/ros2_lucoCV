"""차선 주행 제어 (4단계): 제어기(RPP + MPPI) + 충돌 감시 + lane_drive. lane_nav.launch.py (인식 + 경로) 와 같이. 로봇 PC.

    ros2 launch luco_bringup luco.launch.py with_cameras:=false use_mock_arm:=true pan_fixed:=false
    ros2 launch lane_nav lane_nav.launch.py
    ros2 launch lane_nav drive.launch.py                         # 처음 모드 RPP (기본)
    ros2 launch lane_nav drive.launch.py controller:=mppi_lane   # 처음 모드 MPPI + 차선 지도
    ros2 service call /lane_drive/start std_srvs/srv/Trigger      # 출발 (조이스틱을 손에 쥐고: 스틱이 항상 우선)
    ros2 topic echo /lane_drive/status
    ros2 service call /lane_drive/cancel std_srvs/srv/Trigger     # 정지

주행 모드 (drive_mode, 실행 중에도 바꿈: luco_monitor 2D DRIVE 또는 ros2 param set /lane_drive drive_mode ..)
  rpp        RPP. 장애물(헤드 깊이 [+ 라이다]) 앞에서 멈춤 (RPP 충돌 예상 + collision_monitor)
  mppi       MPPI, 지역 지도 = 장애물 (12-18 지도). 장애물 비용이 차로 안에 붙잡아 줌. 정지는 collision_monitor
  mppi_lane  MPPI, 지역 지도 = 흰 선 벽(/lane_grid) -> 바퀴가 선에 안 닿는 궤적만. 장애물 회피 없음
  mppi_1218  12-18 처음 MPPI 그대로 (크리틱 · 지도 모두, 비교용)
  주행 중에는 바꿀 수 없고 다음 출발부터. 지금 모드: /lane_drive/drive_mode (String, 마지막 값 유지)

설정 파일 (luco3dnav navigation.launch.py 의 params_file 처럼 Nav2 설정 파일을 통째로 주입)
  rpp_params        config/nav2_rpp.yaml        /lane/controller_server + /lane/local_costmap
  mppi_params       config/nav2_mppi.yaml       /lane_mppi/controller_server + 지역 지도
  mppi_lane_params  config/nav2_mppi_lane.yaml  /lane_mppi_lane/controller_server + 지역 지도
  mppi_1218_params  config/nav2_mppi_1218.yaml  /lane_mppi_1218/controller_server + 지역 지도
  params       config/lane_drive.yaml lane_drive + /lane/collision_monitor (모드 공통)

띄우는 것 (팀 Nav2 의 controller_server / collision_monitor 와 겹치지 않게 /lane, /lane_mppi 네임스페이스)
  /lane/controller_server       RPP + 지역 지도 (헤드 깊이 [+ 라이다])
  /lane_mppi/controller_server       MPPI + 지역 지도 (장애물)     } with_mppi:=false 면 안 띄움
  /lane_mppi_lane/controller_server  MPPI + 지역 지도 (흰 선 벽)   }
  /lane_mppi_1218/controller_server  12-18 MPPI 그대로              }
      세 제어기 모두 명령 -> /lane/cmd_vel_raw. 출발할 때 고른 것만 활성 (나머지는 비활성이라 조용함)
  /lane/collision_monitor       마지막 안전장치. /lane/cmd_vel_raw -> cmd_vel_safe -> cmd_out
  /lane_drive                   /lane/path -> 고른 제어기의 follow_path, /lane_drive/start·status·cancel
                                + 라이프사이클 관리: 제어기 / 충돌 감시 / lane_grid_node / lane_path_node 를
                                  켜지면 비활성, 출발할 때 활성, 끝나면 비활성 (nav2 lifecycle_manager 는 안 씀)
  manage_lane_nodes:=false : lane_grid_node / lane_path_node 는 건드리지 않음 (제어기 / 충돌 감시만)

cmd_out 기본 /drive_guard/cmd_vel (base_footprint 기준이라 front_drive 안 거침).
use_collision_monitor:=false 면 MPPI 모드는 장애물에서 멈출 방법이 없어 lane_drive 가 출발을 거절함.
use_lidar (기본 false) : 라이다 점군(/fastlio2/body_cloud_nav)을 충돌 감시 / RPP · MPPI 지역 지도에 쓸지.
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

MODES = ('rpp', 'mppi', 'mppi_lane', 'mppi_1218')


def nodes(context):
    lc = lambda n: LaunchConfiguration(n).perform(context)     # noqa: E731
    mode = lc('controller')
    if mode not in MODES:
        raise RuntimeError(f'controller:={mode} -> {" / ".join(MODES)} 중 하나')
    use_cm = lc('use_collision_monitor') == 'true'
    use_lidar = lc('use_lidar') == 'true'
    with_mppi = lc('with_mppi') == 'true'
    if mode != 'rpp' and not with_mppi:
        raise RuntimeError(f'controller:={mode} 인데 with_mppi:=false')
    # 노드 이름을 적은 덮어쓰기 파일 (dict 로 넘기면 /** 로 저장돼 yaml 의 노드 이름 값에 밀림)
    # 제어기는 drive_mode 에 따라 lane_drive 가 고름 (rpp_server / mppi_server). 여기는 공통 노드만
    managed = ['lane/collision_monitor'] if use_cm else []
    if lc('manage_lane_nodes') == 'true':
        managed += ['lane_grid_node', 'lane_path_node']
    # 제어기 명령 (lane_drive 끼임 후진도 같은 곳 -> collision_monitor 를 거침)
    cmd_raw = '/lane/cmd_vel_raw' if use_cm else lc('cmd_out')
    sources = 'lidar_mark lidar_clear depth_mark' if use_lidar else 'depth_mark'
    over = (f'/lane/collision_monitor:\n  ros__parameters:\n'
            f'    lidar.enabled: {"true" if use_lidar else "false"}\n'
            + ''.join(f'{cm}:\n  ros__parameters:\n    stvl_layer:\n'
                      f'      observation_sources: {sources}\n'
                      for cm in ('/lane/local_costmap/local_costmap',
                                 '/lane_mppi/local_costmap/local_costmap',
                                 '/lane_mppi_1218/local_costmap/local_costmap')) +
            f'/lane_drive:\n  ros__parameters:\n    wait_start: {lc("wait_start")}\n'
            f'    drive_mode: {mode}\n'
            f'    managed_nodes: {managed}\n'
            f'    stop_guard: "{"lane/collision_monitor" if use_cm else ""}"\n'
            f'    backup_cmd_topic: "{cmd_raw}"\n'
            f'    mppi_server: "{"lane_mppi/controller_server" if with_mppi else ""}"\n'
            f'    mppi_lane_server: "{"lane_mppi_lane/controller_server" if with_mppi else ""}"\n'
            f'    mppi_1218_server: "{"lane_mppi_1218/controller_server" if with_mppi else ""}"\n'
            f'    pan_mode: {lc("pan_mode")}\n'
            f'    pan_fixed_publish: {lc("pan_fixed_publish")}\n'
            f'    arm_release_service: "{lc("arm_release_service")}"\n'
            f'    arm_acquire_service: "{lc("arm_acquire_service")}"\n')
    f = tempfile.NamedTemporaryFile('w', prefix='lane_drive_', suffix='.yaml', delete=False)
    f.write(over)
    f.close()
    # 모든 노드에 같은 파일 목록 (노드는 자기 이름 아래 값만 읽음). 뒤 파일이 앞을 덮음
    files = [lc('rpp_params'), lc('mppi_params'), lc('mppi_lane_params'), lc('mppi_1218_params'),
             lc('params'), f.name]
    out = [
        Node(package='nav2_controller', executable='controller_server', name='controller_server',
             namespace='lane', output='screen', parameters=files,
             remappings=[('cmd_vel', cmd_raw)]),
        Node(package='lane_nav', executable='lane_drive', name='lane_drive', output='screen',
             parameters=files),
    ]
    if with_mppi:
        for ns in ('lane_mppi', 'lane_mppi_lane', 'lane_mppi_1218'):
            out.append(Node(package='nav2_controller', executable='controller_server',
                            name='controller_server', namespace=ns, output='screen',
                            parameters=files, remappings=[('cmd_vel', cmd_raw)]))
    if use_cm:
        out.append(Node(package='nav2_collision_monitor', executable='collision_monitor',
                        name='collision_monitor', namespace='lane', output='screen',
                        parameters=files, remappings=[('cmd_vel_safe', lc('cmd_out'))]))
    print(f'[drive] 처음 모드 {mode}, MPPI 제어기 {"띄움" if with_mppi else "안 띄움"}, '
          f'충돌 감시 {"켬" if use_cm else "끔"}, 라이다 {"씀" if use_lidar else "안 씀"}, '
          f'명령 -> {lc("cmd_out")}, 팬 {lc("pan_mode")}')
    return out


def generate_launch_description():
    share = get_package_share_directory('lane_nav')
    config = os.path.join(share, 'config')
    return LaunchDescription([
        DeclareLaunchArgument('controller', default_value='rpp',
                              description='처음 주행 모드: rpp / mppi / mppi_lane / mppi_1218 '
                                          '(실행 중엔 GUI 로 바꿈)'),
        DeclareLaunchArgument('with_mppi', default_value='true',
                              description='false: MPPI 제어기 3 개를 띄우지 않음 (RPP 만)'),
        DeclareLaunchArgument('rpp_params', default_value=os.path.join(config, 'nav2_rpp.yaml'),
                              description='RPP 제어기 + 지역 지도 (/lane)'),
        DeclareLaunchArgument('mppi_params', default_value=os.path.join(config, 'nav2_mppi.yaml'),
                              description='MPPI 제어기 + 장애물 지역 지도 (/lane_mppi)'),
        DeclareLaunchArgument('mppi_lane_params',
                              default_value=os.path.join(config, 'nav2_mppi_lane.yaml'),
                              description='MPPI 제어기 + 차선 지역 지도 (/lane_mppi_lane)'),
        DeclareLaunchArgument('mppi_1218_params',
                              default_value=os.path.join(config, 'nav2_mppi_1218.yaml'),
                              description='12-18 MPPI 그대로 (/lane_mppi_1218)'),
        DeclareLaunchArgument('params', default_value=os.path.join(config, 'lane_drive.yaml'),
                              description='lane_drive + collision_monitor (모드 공통)'),
        DeclareLaunchArgument('cmd_out', default_value='/drive_guard/cmd_vel',
                              description='최종 속도 명령 (TwistStamped, base_footprint). '
                                          '시험: /lane/cmd_test'),
        DeclareLaunchArgument('use_collision_monitor', default_value='true',
                              description='false: 제어기 명령을 바로 cmd_out 으로 (MPPI 모드는 출발 거절)'),
        DeclareLaunchArgument('use_lidar', default_value='false',
                              description='true: 라이다 점군도 충돌 감시 / RPP 지역 지도에 (기본은 헤드 깊이만)'),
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
