from setuptools import setup

package_name = 's2m2_combined_fitter'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name],
    data_files=[
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='kakinuma_orin',
    maintainer_email='kakinuma_orin@todo.todo',
    description='ROS2 Python node to combine stereo selection, S2M2 disparity, and sphere fitting.',
    license='Apache License 2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'combined_fitter = s2m2_combined_fitter.combined_fitter:main',
        ],
    },
)