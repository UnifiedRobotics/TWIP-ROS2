import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def generate_launch_description():
    twip_dir = get_package_share_directory('twip')
    slam_toolbox_dir = get_package_share_directory('slam_toolbox')

    # Pairs with launch/sim_bringup.launch.py running separately: Isaac Sim publishes /clock
    # (scripts/isaacsim/include/clock_bridge.py in the Twip repo) and stamps the RTX lidar's
    # PointCloud2 with simulation time, not wall-clock time -- every node here that does tf2
    # lookups against that point cloud (pointcloud_to_laserscan, slam_toolbox) needs matching
    # use_sim_time:=true or it silently drops every message.
    rsp_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(twip_dir, 'launch', 'rsp.launch.py')
        ),
        launch_arguments={'use_sim_time': 'true'}.items(),
    )

    joystick_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(twip_dir, 'launch', 'joystick.launch.py')
        )
    )

    # Converts the Isaac Sim RTX lidar's 3D /point_cloud into a pitch-compensated 2D /scan
    # (target_frame: base_footprint, a yaw-only-stabilized TF frame) via pointcloud_to_laserscan
    # -- see launch/lidar_2d.launch.py.
    lidar_2d_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(twip_dir, 'launch', 'lidar_2d.launch.py')
        ),
        launch_arguments={'use_sim_time': 'true'}.items(),
    )

    # slam_toolbox stays in continuous mapping mode (config/mapper_params_online_async.yaml,
    # mode: mapping) and is never swapped for a saved-map + AMCL setup -- it publishes
    # map->odom itself, giving "localize + map simultaneously".
    slam_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(slam_toolbox_dir, 'launch', 'online_async_launch.py')
        ),
        launch_arguments={
            'slam_params_file': os.path.join(
                twip_dir, 'config', 'mapper_params_online_async.yaml'
            ),
            'use_sim_time': 'true',
        }.items(),
    )

    navigation_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(twip_dir, 'launch', 'navigation_launch.py')
        ),
        launch_arguments={
            'params_file': os.path.join(twip_dir, 'config', 'nav2_params.yaml'),
            'use_sim_time': 'true',
        }.items(),
    )

    twist_mux_params = os.path.join(twip_dir, 'config', 'twist_mux.yaml')
    twist_mux_node = Node(
        package='twist_mux',
        executable='twist_mux',
        name='twist_mux',
        output='screen',
        parameters=[twist_mux_params],
        remappings=[('/cmd_vel_out', '/cmd_vel')],
    )

    rviz_config_file = os.path.join(twip_dir, 'config', 'rviz_nav.rviz')
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', rviz_config_file],
    )

    return LaunchDescription([
        rsp_launch,
        joystick_launch,
        lidar_2d_launch,
        slam_launch,
        navigation_launch,
        twist_mux_node,
        rviz_node,
    ])
