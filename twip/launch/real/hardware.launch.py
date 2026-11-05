"""Real-robot sensor drivers: the TM151 IMU (-> /imu).

The wheel hardware (URCAN_ROS: /joint_states out, /joint_commands in) is a separate custom node
and is not started here. With use_sim_time:=true, bringup.launch.py starts Isaac Sim instead of
this file.
"""

import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _launch_setup(context):
    overrides = {'port': ParameterValue(LaunchConfiguration('port'), value_type=str)}
    # An empty rate keeps the params-file value.
    rate = LaunchConfiguration('rate').perform(context)
    if rate:
        overrides['rate'] = int(rate)
    return [Node(
        package='twip_state_estimator',
        executable='tm151_node',
        name='tm151_node',
        output='screen',
        parameters=[LaunchConfiguration('params_file'), overrides],
    )]


def generate_launch_description():
    default_params = os.path.join(get_package_share_directory('twip'), 'config', 'real', 'twip_real.yaml')

    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=default_params,
                              description='Parameter file for tm151_node.'),
        DeclareLaunchArgument('port', default_value='/dev/ttyACM0',
                              description='TM151 serial port (overrides the params file).'),
        DeclareLaunchArgument('rate', default_value='',
                              description="The TM151's configured output rate = /imu rate [Hz]: 50, 100, 200 or "
                                          '400 (set on the device; checked here). Empty = the params file value.'),
        OpaqueFunction(function=_launch_setup),
    ])
