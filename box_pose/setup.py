from setuptools import setup

setup(
    name='box_pose',
    version='0.1.0',
    packages=['box_pose'],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/box_pose']),
        ('share/box_pose', ['package.xml']),
        ('share/box_pose/config', ['config/box_pose.yaml']),
        ('share/box_pose/launch', ['launch/box_pose.launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='sasmammoth',
    maintainer_email='hi-mammoth@naver.com',
    description='상자 자세 추정',
    license='TODO: License declaration',
    entry_points={'console_scripts': ['box_pose_node = box_pose.node:main',
                                      'box_detector_node = box_pose.detector_node:main']},
)
