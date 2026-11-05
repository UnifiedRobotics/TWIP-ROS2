"""Starts Isaac Sim as the Twip's hardware (src/launch_twip_isaacsim.py).

Run from a shell with the Isaac Lab venv activated (`isaac_python` defaults to that venv's
`python`). Normally included by `ros2 launch twip bringup.launch.py use_sim_time:=true`, which
also starts the ROS 2 side (state estimator, policy, teleop) on sim time.
"""

import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration


def _launch_setup(context):
    pkg = get_package_share_directory('twip_isaacsim_bridge')
    cmd = [LaunchConfiguration('isaac_python').perform(context), os.path.join(pkg, 'src', 'launch_twip_isaacsim.py'),
           '--config', LaunchConfiguration('config').perform(context)]
    if LaunchConfiguration('headless').perform(context).lower() == 'true':
        cmd.append('--headless')
    if LaunchConfiguration('ground_truth').perform(context).lower() == 'true':
        cmd.append('--ground-truth')
    physics_rate = LaunchConfiguration('physics_rate').perform(context)
    if physics_rate:
        cmd += ['--physics-rate', physics_rate]
    return [ExecuteProcess(cmd=cmd, output='screen')]


def generate_launch_description():
    pkg = get_package_share_directory('twip_isaacsim_bridge')
    return LaunchDescription([
        DeclareLaunchArgument('isaac_python', default_value='python',
                              description='Python with Isaac Sim + Isaac Lab (the activated env_isaaclab venv).'),
        DeclareLaunchArgument('config', default_value=os.path.join(pkg, 'config', 'twip.yaml'),
                              description='Isaac Sim bridge config.'),
        DeclareLaunchArgument('headless', default_value='false', description='Run without a viewport window.'),
        DeclareLaunchArgument('ground_truth', default_value='false',
                              description='Publish simulator ground truth on /ground_truth/odom (overrides the config).'),
        DeclareLaunchArgument('physics_rate', default_value='',
                              description='Physics rate [Hz] = /imu and /joint_states rate (overrides the config\'s '
                                          'physics_dt). Empty = the config value.'),
        OpaqueFunction(function=_launch_setup),
    ])
