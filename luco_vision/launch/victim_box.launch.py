"""탐지 미션 통합 노드(victim_box_node) 실행. 카메라는 따로 (로봇 bringup / realsense-ros / camera_node).

    ros2 launch luco_vision victim_box.launch.py                         # 바로 판정 (all_live 처럼)
    ros2 launch luco_vision victim_box.launch.py autostart:=inactive     # 모델만 올리고 start 대기
    ros2 launch luco_vision victim_box.launch.py missions:=ring,qr \
        image_topic:=/head/camera/color/image_raw
    ros2 launch luco_vision victim_box.launch.py show:=true              # 이 PC 에 cv2 창도

ultralytics 가 시스템 python 에 없으므로 venv python 을 prefix 로 씀:
~/venvs/vision → ~/venvs/yolo_train 순서로 ultralytics 가 들어 있는 것. 다른 곳이면 python:=<경로>.
(venv 는 rclpy 를 PYTHONPATH 로 봄: 터미널에서 ROS setup.bash 를 source 한 상태여야 함)
"""
import glob
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch_ros.actions import Node

VENVS = ['~/venvs/vision', '~/venvs/yolo_train']


def find_python():
    for v in VENVS:
        v = os.path.expanduser(v)
        if glob.glob(os.path.join(v, 'lib', 'python3*', 'site-packages', 'ultralytics')):
            return os.path.join(v, 'bin', 'python')
    return ''


def node(context):
    lc = lambda n: context.launch_configurations[n]     # noqa: E731
    over = {'autostart': lc('autostart'), 'show': lc('show') == 'true'}
    if lc('image_topic'):
        over['image_topic'] = lc('image_topic')
    if lc('compressed'):
        over['compressed'] = lc('compressed') == 'true'
    if lc('missions'):
        over['missions'] = [m.strip() for m in lc('missions').strip('[]').split(',') if m.strip()]
    return [Node(package='luco_vision', executable='victim_box_node', name='victim_box_node',
                 output='screen', emulate_tty=True, prefix=lc('python') or None,
                 parameters=[lc('params'), over])]


def generate_launch_description():
    params = os.path.join(get_package_share_directory('luco_vision'), 'config', 'victim_box.yaml')
    args = [
        ('autostart', 'active', 'active / inactive (모델만 올리고 대기) / unconfigured'),
        ('image_topic', '', '비우면 victim_box.yaml'),
        ('compressed', '', 'true / false, 비우면 victim_box.yaml'),
        ('missions', '', '예: ring,qr, 비우면 victim_box.yaml'),
        ('show', 'false', 'true: 이 PC 에 cv2 창'),
        ('python', find_python(), 'ultralytics 가 있는 python'),
        ('params', params, '파라미터 파일'),
    ]
    return LaunchDescription(
        [DeclareLaunchArgument(n, default_value=v, description=d) for n, v, d in args]
        + [OpaqueFunction(function=node)])
