from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


# 画面で選んだ果実を収穫するための認識側。
# choose_harvest（果実を選ぶ GUI）+ fruit_depth_direction + env_points を起動する。
# 別途 disparity_viewer と、動作側の bottom_insert（または sub_and_execute_harvest）を起動しておく
def generate_launch_description():
    left_topic = LaunchConfiguration('left_topic')
    disparity_topic = LaunchConfiguration('disparity_topic')
    disparity_trigger_topic = LaunchConfiguration('disparity_trigger_topic')
    mask_topic = LaunchConfiguration('mask_topic')
    bottom_topic = LaunchConfiguration('bottom_topic')
    center_topic = LaunchConfiguration('center_topic')
    direction_topic = LaunchConfiguration('direction_topic')
    camera_frame = LaunchConfiguration('camera_frame')
    seg_model_name = LaunchConfiguration('seg_model_name')
    bottom_model_name = LaunchConfiguration('bottom_model_name')
    conf_threshold = LaunchConfiguration('conf_threshold')
    visible_threshold = LaunchConfiguration('visible_threshold')
    use_cuda = LaunchConfiguration('use_cuda')
    publish_debug_rviz = LaunchConfiguration('publish_debug_rviz')
    camera_config = PathJoinSubstitution(
        [FindPackageShare('s2m2_disparity_viewer'), 'config', 'zed_camera.yaml']
    )

    choose_harvest_node = Node(
        package='yolo_detector',
        executable='choose_harvest',
        name='choose_harvest',
        output='screen',
        parameters=[{
            'left_topic': left_topic,
            'mask_topic': mask_topic,
            'bottom_topic': bottom_topic,
            'disparity_topic': disparity_topic,
            'disparity_trigger_topic': disparity_trigger_topic,
            'seg_model_name': seg_model_name,
            'bottom_model_name': bottom_model_name,
            'conf_threshold': conf_threshold,
            'visible_threshold': visible_threshold,
            'use_cuda': use_cuda,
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
    # マスクは選んだときに単発で来るので、マスク受信時に点群を出し直す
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
        LogInfo(msg='Launching harvest selection: choose_harvest + fruit_depth_direction + env_points'),
        DeclareLaunchArgument('left_topic', default_value='/zed/zed_node/left/color/rect/image',
                              description='Left rectified image topic for ZED'),
        DeclareLaunchArgument('disparity_topic', default_value='/disparity',
                              description='Disparity output topic from disparity_viewer'),
        DeclareLaunchArgument('disparity_trigger_topic', default_value='/start_thinning_d',
                              description='start_thinning_topic of disparity_viewer'),
        DeclareLaunchArgument('mask_topic', default_value='/fruit_mask',
                              description='Selected fruit mask topic'),
        DeclareLaunchArgument('bottom_topic', default_value='/fruit_bottom',
                              description='Selected fruit bottom topic'),
        DeclareLaunchArgument('center_topic', default_value='/fruit_center',
                              description='Fruit center output topic from fruit_depth_direction'),
        DeclareLaunchArgument('direction_topic', default_value='/fruit_direction',
                              description='Fruit direction output topic from fruit_depth_direction'),
        DeclareLaunchArgument('camera_frame', default_value='camera_link',
                              description='Frame id of the camera'),
        DeclareLaunchArgument('seg_model_name', default_value='best',
                              description='Fruit segmentation weights (weights/<name>.pt)'),
        DeclareLaunchArgument('bottom_model_name', default_value='bottom_pose',
                              description='Bottom keypoint weights (weights/<name>.pt)'),
        DeclareLaunchArgument('conf_threshold', default_value='0.25',
                              description='YOLO confidence threshold'),
        DeclareLaunchArgument('visible_threshold', default_value='0.5',
                              description='Keypoint confidence to treat the bottom as visible'),
        DeclareLaunchArgument('use_cuda', default_value='true',
                              description='Use CUDA for YOLO'),
        DeclareLaunchArgument('publish_debug_rviz', default_value='true',
                              description='Publish RViz debug pointcloud, sphere and arrow markers'),
        choose_harvest_node,
        fruit_depth_direction_node,
        env_points_node,
    ])
