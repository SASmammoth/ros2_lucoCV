from glob import glob

from setuptools import find_packages, setup

package_name = 'lane_nav'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='sasmammoth',
    maintainer_email='hi-mammoth@naver.com',
    description='D435 차선 경계 주행',
    license='TODO: License declaration',
    extras_require={'test': ['pytest']},
    entry_points={
        'console_scripts': [
            'lane_grid_node = lane_nav.lane_grid_node:main',
            'lane_path_node = lane_nav.lane_path_node:main',
            'check_camera_pose = lane_nav.check_camera_pose:main',
            'hsv_probe = lane_nav.hsv_probe:main',
            'lane_drive = lane_nav.lane_drive:main',
            'camera_calib_tf = lane_nav.camera_calib_tf:main',
        ],
    },
)
