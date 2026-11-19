from setuptools import find_packages, setup
from glob import glob

package_name = 'yolo_detector'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/yolo_detector']),
        ('share/yolo_detector', ['package.xml']),
        ('share/yolo_detector/weights', glob('yolo_detector/weights/*.pt')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='user',
    maintainer_email='user@example.com',
    description='YOLOv8 object detection package for ROS2',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'yolo_node = yolo_detector.yolo_node:main',
            'fruit_detector = yolo_detector.fruit_detector:main',
            'bottom_detector = yolo_detector.bottom_detector:main',
            'choose_circle = yolo_detector.choose_circle:main',
            'choose_bottom = yolo_detector.choose_bottom:main',
            'choose_yolo = yolo_detector.choose_yolo:main',
            'choose_harvest = yolo_detector.choose_harvest:main',
        ],
    },
)
