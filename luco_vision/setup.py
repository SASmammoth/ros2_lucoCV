from glob import glob

from setuptools import find_packages, setup

package_name = 'luco_vision'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        # victim_box_node 가 tools/*_lib.py, all_live.py 를 씀 (symlink-install 이 아니면 여기서 찾음)
        ('share/' + package_name + '/tools', glob('tools/*.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='sasmammoth',
    maintainer_email='hi-mammoth@naver.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'camera_node = luco_vision.camera_node:main',
            'pan_state_node = luco_vision.pan_state_node:main',
            'pan_node = luco_vision.pan_node:main',
            'victim_box_node = luco_vision.victim_box_node:main',
            'depth_switch_node = luco_vision.depth_switch_node:main',
        ],
    },
)
