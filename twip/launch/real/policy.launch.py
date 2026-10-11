"""RL policy node (twip_controller): /body_state + /joint_states + /cmd_vel -> /joint_commands.

Needs a CPU torch on the ROS python; activate the venv described in config/real/twip_real.yaml
before launching. Publishes zeros until enabled:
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
        parameters=[LaunchConfiguration('params_file'), overrides],
    )]


def generate_launch_description():
    default_params = os.path.join(get_package_share_directory('twip'), 'config', 'real', 'twip_real.yaml')

    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=default_params),
        DeclareLaunchArgument('checkpoint', default_value='',
                              description='Policy checkpoint (.pt) file name in twip_controller/policy/ (an absolute path '
                                          'also works); empty = the params file value.'),
        DeclareLaunchArgument('auto_start', default_value='false',
                              description='Enable the policy immediately (otherwise it publishes zeros '
                                          'until the enable service is called).'),
        OpaqueFunction(function=_launch_setup),
    ])
