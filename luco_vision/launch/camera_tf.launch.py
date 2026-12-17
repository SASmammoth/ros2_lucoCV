"""
D435 드라이버 TF 를 URDF 카메라 링크에 붙이는 정적 TF 만 실행 (값: luco_vision/camera_frames.py).

lane_nav.launch.py / box_pose.launch.py 는 카메라를 띄울 때 이것을 같이 띄우므로 보통은 따로 쓸 일 없음.
카메라를 다른 launch(camera_name 을 camera_frames.py 와 같게)로 띄웠을 때만:

    ros2 launch luco_vision camera_tf.launch.py              # 헤드 + 손목
    ros2 launch luco_vision camera_tf.launch.py wrist:=false
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration

from luco_vision.camera_frames import static_tf_node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('head', default_value='true'),
        DeclareLaunchArgument('wrist', default_value='true'),
        static_tf_node('head', condition=IfCondition(LaunchConfiguration('head'))),
        static_tf_node('wrist', condition=IfCondition(LaunchConfiguration('wrist'))),
    ])
