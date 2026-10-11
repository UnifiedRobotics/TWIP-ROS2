"""Launches the Twip Isaac Lab simulation (trained policy + ROS 2 bridges), paired with
robot_state_publisher, mirroring redcat's launch/launch_robot_sim.py pattern.

Unlike redcat (which runs Isaac Sim's own bundled python.sh -- a plain Isaac-Sim-only
environment), this runs the Isaac Lab process through a Python interpreter that has Isaac Lab
+ the Twip extension installed (confirmed: ~/IsaacLab/env_isaaclab/bin/python has isaaclab,
Twip, and skrl 2.1.0 installed and can resolve rclpy/tf2_ros/ROS message packages once
isaacsim.ros2.bridge is enabled). Both `isaac_python` and `twip_repo_path` are launch
arguments since ~/Projects/Twip lives outside this ROS 2 workspace entirely and has no
ament_index-discoverable location.
"""

import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node


def generate_launch_description():

    package_name = get_package_share_directory('twip')

    use_sim_time = LaunchConfiguration('use_sim_time', default='true')
    teleop_mode = LaunchConfiguration('teleop_mode', default='joystick')
    gamepad = LaunchConfiguration('gamepad', default='ps4')

    gamepad_arg = DeclareLaunchArgument(
        'gamepad',
        default_value='ps4',
        choices=['ps4', 'xbox'],
        description='Gamepad axis/button mapping, loaded from config/joystick_<gamepad>.yaml.'
    )

    rsp_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(package_name, 'launch', 'include', 'rsp.launch.py')),
        launch_arguments={'use_sim_time': use_sim_time}.items(),
    )

    joy_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(package_name, 'launch', 'teleop', 'joystick.launch.py')),
        launch_arguments={
            'use_sim_time': 'true',
            'teleop_mode': teleop_mode,
            'gamepad': gamepad,
        }.items(),
    )

    rviz_config_file = os.path.join(package_name, 'config', 'rviz', 'isaacsim_odom.rviz')

    node_rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', rviz_config_file],
    )


    return LaunchDescription([
        gamepad_arg,
        rsp_launch,
        joy_launch,
        node_rviz,
    ])
