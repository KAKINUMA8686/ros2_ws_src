from setuptools import find_packages, setup
from glob import glob

package_name = 's2m2_disparity_viewer'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', [
            'launch/fruit_depth_disparity_yolo.launch.py',
            'launch/fruit_depth_disparity_circle.launch.py',
            'launch/fruit_depth_direction.launch.py',
            'launch/fruit_depth_direction_manual.launch.py',
            'launch/harvest_select.launch.py',
            ]),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='kakinuma_orin',
    maintainer_email='kakinuma_orin@todo.todo',
    description='S2M2-based stereo disparity map viewer for ROS2',
    license='Apache License 2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'disparity_viewer = s2m2_disparity_viewer.disparity_viewer:main',
            'depth_viewer = s2m2_disparity_viewer.depth_viewer:main',
            'pointcloud_viewer = s2m2_disparity_viewer.pointcloud_viewer:main',
            'fruit_depth = s2m2_disparity_viewer.fruit_depth:main',
            'fruit_depth_direction = s2m2_disparity_viewer.fruit_depth_direction:main',
            'env_points = s2m2_disparity_viewer.env_points:main',
        ],
    },
)
