"""RL policy node (twip_controller): /imu + /body_states + /joint_states + /cmd_vel -> /joint_commands.

Needs torch. The node runs under `python` (default: whichever `python3` is first on PATH), so
activating a venv with torch before launching is enough: the Isaac Lab venv in sim, or the
venv described in config/real/twip_real.yaml on the robot. (The installed `twip_policy` script
itself is pinned to /usr/bin/python3.) Publishes zeros until enabled:
    ros2 service call /twip_policy/enable std_srvs/srv/SetBool "{data: true}"
"""

import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _launch_setup(context):
    overrides = {
        'auto_start': ParameterValue(LaunchConfiguration('auto_start'), value_type=bool),
        'use_sim_time': ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool),
    }
    # An empty checkpoint argument keeps the params-file value.
    checkpoint = LaunchConfiguration('checkpoint').perform(context)
    if checkpoint:
        overrides['checkpoint'] = checkpoint

    return [Node(
        package='twip_controller',
        executable='twip_policy',
        name='twip_policy',
        output='screen',
        prefix=LaunchConfiguration('python'),
        parameters=[LaunchConfiguration('params_file'), overrides],
    )]


def generate_launch_description():
    default_params = os.path.join(get_package_share_directory('twip'), 'config', 'real', 'twip_real.yaml')

    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=default_params),
        DeclareLaunchArgument('checkpoint', default_value='',
                              description='Policy checkpoint (.pt) file name in twip_controller/policy/ (an absolute path '
                                          'also works); empty = the params file value.'),
        DeclareLaunchArgument('python', default_value='python3',
                              description='Interpreter for the policy node; must have torch (an activated venv).'),
        DeclareLaunchArgument('use_sim_time', default_value='false',
                              description='Follow /clock (Isaac Sim) instead of wall-clock time.'),
        DeclareLaunchArgument('auto_start', default_value='false',
                              description='Enable the policy immediately (otherwise it publishes zeros '
                                          'until the enable service is called).'),
        OpaqueFunction(function=_launch_setup),
    ])
