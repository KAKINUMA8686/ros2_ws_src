from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    left_topic = LaunchConfiguration(
        'left_topic', default='/zed/zed_node/left/color/rect/image'
    )
    disparity_topic = LaunchConfiguration('disparity_topic', default='/disparity')
    mask_topic = LaunchConfiguration('mask_topic', default='/fruit_mask')
    bottom_topic = LaunchConfiguration('bottom_topic', default='/fruit_bottom')
    center_topic = LaunchConfiguration('center_topic', default='/fruit_center')
    direction_topic = LaunchConfiguration('direction_topic', default='/fruit_direction')
    camera_frame = LaunchConfiguration('camera_frame', default='camera_link')
    publish_debug_rviz = LaunchConfiguration('publish_debug_rviz', default='true')
    camera_config = PathJoinSubstitution(
        [FindPackageShare('s2m2_disparity_viewer'), 'config', 'zed_camera.yaml']
    )

    choose_bottom_node = Node(
        package='yolo_detector',
        executable='choose_bottom',
        name='choose_bottom',
        output='screen',
        parameters=[{
            'left_topic': left_topic,
            'mask_topic': mask_topic,
            'bottom_topic': bottom_topic,
        }],
    )

    pose_transform = Node(
        package='tf_conversion',
        executable='pose_transform',
        name='pose_transform',
        output='screen',
        parameters=[{
            'target_frame': 'base_link',
            'input_topic': center_topic,
            'output_topic': '/hand_position',
        }],
    )

    fruit_depth_direction_node = Node(
        package='s2m2_disparity_viewer',
        executable='fruit_depth_direction',
        name='fruit_depth_direction',
        output='screen',
        parameters=[camera_config, {
            'mask_topic': mask_topic,
            'disparity_topic': disparity_topic,
            'bottom_topic': bottom_topic,
            'center_topic': center_topic,
            'direction_topic': direction_topic,
            'camera_frame': camera_frame,
            'publish_debug_rviz': publish_debug_rviz,
        }],
    )

    # 果実マスク外の点（枝葉）を bottom_insert の接触回避用に出す。
    # choose_bottom のマスクは単発なので、マスク受信時に点群を出し直す
    env_points_node = Node(
        package='s2m2_disparity_viewer',
        executable='env_points',
        name='env_points',
        output='screen',
        parameters=[camera_config, {
            'mask_topic': mask_topic,
            'disparity_topic': disparity_topic,
            'camera_frame': camera_frame,
            'publish_on_mask': True,
        }],
    )

    return LaunchDescription([
        LogInfo(msg='Launching fruit direction pipeline (manual): choose_bottom + fruit_depth_direction + env_points'),
        DeclareLaunchArgument(
            'left_topic',
            default_value='/zed/zed_node/left/color/rect/image',
            description='Left rectified image topic for ZED',
        ),
        DeclareLaunchArgument(
            'disparity_topic',
            default_value='/disparity',
            description='Disparity output topic from disparity_viewer',
        ),
        DeclareLaunchArgument(
            'mask_topic',
            default_value='/fruit_mask',
            description='Mask output topic from choose_bottom',
        ),
        DeclareLaunchArgument(
            'bottom_topic',
            default_value='/fruit_bottom',
            description='Bottom output topic from choose_bottom',
        ),
        DeclareLaunchArgument(
            'center_topic',
            default_value='/fruit_center',
            description='Fruit center output topic from fruit_depth_direction',
        ),
        DeclareLaunchArgument(
            'direction_topic',
            default_value='/fruit_direction',
            description='Fruit direction (PoseStamped) output topic from fruit_depth_direction',
        ),
        DeclareLaunchArgument(
            'camera_frame',
            default_value='camera_link',
            description='Frame id used for published fruit center/direction and debug output',
        ),
        DeclareLaunchArgument(
            'publish_debug_rviz',
            default_value='true',
            description='Publish RViz debug pointcloud, sphere and arrow markers',
        ),
        choose_bottom_node,
        pose_transform,
        fruit_depth_direction_node,
        env_points_node,
    ])
