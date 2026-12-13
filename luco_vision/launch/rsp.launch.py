"""
팀 URDF(luco_description)를 읽어 robot_state_publisher 만 실행.

화면이 없는 미니PC(SSH)에서 TF 를 만들 때 사용. joint_state_publisher 와 RViz 는 띄우지 않으므로
관절 각도는 pan_state_node 등 실제 노드가 발행해야 함.
로봇 전체 bringup 이 이미 robot_state_publisher 를 띄웠다면 실행하지 말 것.

사용 예:
    ros2 launch <이 파일 경로>                  # 빌드 없이
    ros2 launch luco_vision rsp.launch.py       # luco_vision 빌드 후
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
import xacro


def generate_launch_description():
    share = get_package_share_directory('luco_description')
    path = os.path.join(share, 'urdf', 'luco_description.urdf.xacro')
    urdf = xacro.process_file(path).toxml()
    return LaunchDescription([
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': urdf}]),
    ])
