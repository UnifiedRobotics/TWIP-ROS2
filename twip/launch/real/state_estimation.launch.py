"""TM151 IMU driver + Kalman filter (/imu, /joint_states -> /lin_vel, /odom, odom->base_link TF)."""

import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    default_params = os.path.join(get_package_share_directory('twip'), 'config', 'real', 'twip_real.yaml')

    params_file = LaunchConfiguration('params_file')
    port = LaunchConfiguration('port')

    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=default_params,
                              description='Parameter file for tm151_node and kalman_filter.'),
        DeclareLaunchArgument('port', default_value='/dev/ttyACM0',
                              description='TM151 serial port (overrides the params file).'),

        Node(
            package='twip',
            executable='tm151_node.py',
            name='tm151_node',
            output='screen',
            parameters=[params_file, {'port': ParameterValue(port, value_type=str)}],
        ),
        Node(
            package='twip',
            executable='kalman_filter_node.py',
            name='kalman_filter',
            output='screen',
            parameters=[params_file],
        ),
    ])
