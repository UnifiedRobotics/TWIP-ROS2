"""State estimator (/imu, /joint_states -> /body_states, /odom, odom->base_link TF).

Same node for the real robot and Isaac Sim; only the source of /imu and /joint_states differs
(see bringup.launch.py).
"""

import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _launch_setup(context):
    overrides = {'use_sim_time': ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)}
    # An empty control_rate / sensor_rate keeps the params-file value.
    for name in ('control_rate', 'sensor_rate'):
        value = LaunchConfiguration(name).perform(context)
        if value:
            overrides[name] = float(value)
    return [Node(
        package='twip_state_estimator',
        executable='state_estimator',
        name='state_estimator',
        output='screen',
        parameters=[LaunchConfiguration('params_file'), overrides],
    )]


def generate_launch_description():
    default_params = os.path.join(get_package_share_directory('twip'), 'config', 'real', 'twip_real.yaml')

    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=default_params,
                              description='Parameter file for state_estimator.'),
        DeclareLaunchArgument('use_sim_time', default_value='false',
                              description='Follow /clock (Isaac Sim) instead of wall-clock time.'),
        DeclareLaunchArgument('control_rate', default_value='',
                              description='Control loop rate [Hz]; must match the policy checkpoint. '
                                          'Empty = the params file value.'),
        DeclareLaunchArgument('sensor_rate', default_value='',
                              description='/imu and /joint_states rate [Hz]; a whole multiple of control_rate. '
                                          'Empty = the params file value.'),
        OpaqueFunction(function=_launch_setup),
    ])
