from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    left_topic = LaunchConfiguration(
        'left_topic', default='/zed/zed_node/left/color/rect/image'
    )
    right_topic = LaunchConfiguration(
        'right_topic', default='/zed/zed_node/right/color/rect/image'
    )
    disparity_topic = LaunchConfiguration('disparity_topic', default='/disparity')
    mask_topic = LaunchConfiguration('mask_topic', default='/fruit_mask')
    center_topic = LaunchConfiguration('center_topic', default='/fruit_center')
    start_thinning_topic = LaunchConfiguration(
        'start_thinning_topic', default='/start_thinning'
    )
    camera_frame = LaunchConfiguration('camera_frame', default='camera_link')
    model_type = LaunchConfiguration('model_type', default='S')
    use_cuda = LaunchConfiguration('use_cuda', default='true')
    conf_threshold = LaunchConfiguration('conf_threshold', default='0.25')
    publish_debug_rviz = LaunchConfiguration('publish_debug_rviz', default='false')
    show_debug_windows = LaunchConfiguration('show_debug_windows', default='false')
    camera_config = PathJoinSubstitution(
        [FindPackageShare('s2m2_disparity_viewer'), 'config', 'zed_camera.yaml']
    )

    fruit_detector_node = Node(
        package='yolo_detector',
        executable='fruit_detector',
        name='fruit_detector',
        output='screen',
        parameters=[{
            'left_topic': left_topic,
            'right_topic': right_topic,
            'mask_topic': mask_topic,
            'start_thinning_topic': start_thinning_topic,
            'model_name': 'best',
            'conf_threshold': conf_threshold,
            'use_cuda': use_cuda,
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

    fruit_depth_node = Node(
        package='s2m2_disparity_viewer',
        executable='fruit_depth',
        name='fruit_depth',
        output='screen',
        parameters=[camera_config, {
            'mask_topic': mask_topic,
            'disparity_topic': disparity_topic,
            'center_topic': center_topic,
            'camera_frame': camera_frame,
            'publish_debug_rviz': publish_debug_rviz,
            'show_debug_windows': show_debug_windows,
        }],
    )

    return LaunchDescription([
        LogInfo(msg='Launching fruit depth pipeline: disparity_viewer + fruit_detector + fruit_depth'),
        DeclareLaunchArgument(
            'left_topic',
            default_value='/zed/zed_node/left/color/rect/image',
            description='Left rectified image topic for ZED',
        ),
        DeclareLaunchArgument(
            'right_topic',
            default_value='/zed/zed_node/right/color/rect/image',
            description='Right rectified image topic for ZED',
        ),
        DeclareLaunchArgument(
            'disparity_topic',
            default_value='/disparity',
            description='Disparity output topic from disparity_viewer',
        ),
        DeclareLaunchArgument(
            'mask_topic',
            default_value='/fruit_mask',
            description='Mask output topic from fruit_detector',
        ),
        DeclareLaunchArgument(
            'center_topic',
            default_value='/fruit_center',
            description='Fruit center output topic from fruit_depth',
        ),
        DeclareLaunchArgument(
            'start_thinning_topic',
            default_value='/start_thinning',
            description='Trigger topic for single-shot inference',
        ),
        DeclareLaunchArgument(
            'camera_frame',
            default_value='camera_link',
            description='Frame id used for published fruit center and debug output',
        ),
        DeclareLaunchArgument(
            'model_type',
            default_value='S',
            description='S2M2 model type used by disparity_viewer',
        ),
        DeclareLaunchArgument(
            'use_cuda',
            default_value='true',
            description='Whether to use CUDA for both disparity and YOLO nodes',
        ),
        DeclareLaunchArgument(
            'conf_threshold',
            default_value='0.25',
            description='Confidence threshold for fruit_detector',
        ),
        DeclareLaunchArgument(
            'publish_debug_rviz',
            default_value='false',
            description='Publish RViz debug pointcloud and sphere markers from fruit_depth',
        ),
        DeclareLaunchArgument(
            'show_debug_windows',
            default_value='false',
            description='Enable visual debug windows in fruit_depth',
        ),
        fruit_detector_node,
        pose_transform,
        fruit_depth_node,
    ])
