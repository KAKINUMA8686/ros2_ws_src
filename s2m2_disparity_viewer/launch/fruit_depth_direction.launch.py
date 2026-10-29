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
    bottom_topic = LaunchConfiguration('bottom_topic', default='/fruit_bottom')
    center_topic = LaunchConfiguration('center_topic', default='/fruit_center')
    direction_topic = LaunchConfiguration('direction_topic', default='/fruit_direction')
    start_thinning_topic = LaunchConfiguration(
        'start_thinning_topic', default='/start_thinning'
    )
    camera_frame = LaunchConfiguration('camera_frame', default='camera_link')
    use_cuda = LaunchConfiguration('use_cuda', default='true')
    conf_threshold = LaunchConfiguration('conf_threshold', default='0.25')
    bottom_model_name = LaunchConfiguration('bottom_model_name', default='bottom_pose')
    visible_threshold = LaunchConfiguration('visible_threshold', default='0.5')
    publish_debug_rviz = LaunchConfiguration('publish_debug_rviz', default='true')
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

    bottom_detector_node = Node(
        package='yolo_detector',
        executable='bottom_detector',
        name='bottom_detector',
        output='screen',
        parameters=[{
            'left_topic': left_topic,
            'bottom_topic': bottom_topic,
            'start_thinning_topic': start_thinning_topic,
            'model_name': bottom_model_name,
            'conf_threshold': conf_threshold,
            'visible_threshold': visible_threshold,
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

    # 果実マスク外の点（枝葉）を bottom_insert の接触回避用に出す
    env_points_node = Node(
        package='s2m2_disparity_viewer',
        executable='env_points',
        name='env_points',
        output='screen',
        parameters=[camera_config, {
            'mask_topic': mask_topic,
            'disparity_topic': disparity_topic,
            'camera_frame': camera_frame,
        }],
    )

    return LaunchDescription([
        LogInfo(msg='Launching fruit direction pipeline: fruit_detector + bottom_detector + fruit_depth_direction'),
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
            'bottom_topic',
            default_value='/fruit_bottom',
            description='Bottom keypoint output topic from bottom_detector',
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
            'start_thinning_topic',
            default_value='/start_thinning',
            description='Trigger topic for single-shot inference',
        ),
        DeclareLaunchArgument(
            'camera_frame',
            default_value='camera_link',
            description='Frame id used for published fruit center/direction and debug output',
        ),
        DeclareLaunchArgument(
            'use_cuda',
            default_value='true',
            description='Whether to use CUDA for YOLO nodes',
        ),
        DeclareLaunchArgument(
            'conf_threshold',
            default_value='0.25',
            description='Confidence threshold for fruit_detector and bottom_detector',
        ),
        DeclareLaunchArgument(
            'bottom_model_name',
            default_value='bottom_pose',
            description='YOLO-pose weights name (yolo_detector/weights/<name>.pt)',
        ),
        DeclareLaunchArgument(
            'visible_threshold',
            default_value='0.5',
            description='Keypoint confidence threshold to treat the bottom as visible',
        ),
        DeclareLaunchArgument(
            'publish_debug_rviz',
            default_value='true',
            description='Publish RViz debug pointcloud, sphere and arrow markers',
        ),
        fruit_detector_node,
        bottom_detector_node,
        pose_transform,
        fruit_depth_direction_node,
        env_points_node,
    ])
