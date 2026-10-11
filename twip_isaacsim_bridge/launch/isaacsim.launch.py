"""Starts Isaac Sim as the Twip's hardware (src/launch_twip_isaacsim.py).

Run from a shell with the Isaac Lab venv activated (`isaac_python` defaults to that venv's
`python`). Normally included by `ros2 launch twip bringup.launch.py use_sim_time:=true`, which
also starts the ROS 2 side (state estimator, policy, teleop) on sim time.
"""

import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    pkg = get_package_share_directory('twip_isaacsim_bridge')
    script = os.path.join(pkg, 'src', 'launch_twip_isaacsim.py')

    isaac_python = LaunchConfiguration('isaac_python')
    config = LaunchConfiguration('config')
    headless = LaunchConfiguration('headless')

    def isaacsim(extra, condition):
        return ExecuteProcess(
            cmd=[isaac_python, script, '--config', config, *extra],
            output='screen',
            condition=condition,
        )

    return LaunchDescription([
        DeclareLaunchArgument('isaac_python', default_value='python',
                              description='Python with Isaac Sim + Isaac Lab (the activated env_isaaclab venv).'),
        DeclareLaunchArgument('config', default_value=os.path.join(pkg, 'config', 'twip.yaml'),
                              description='Isaac Sim bridge config.'),
        DeclareLaunchArgument('headless', default_value='false', description='Run without a viewport window.'),
        isaacsim(['--headless'], IfCondition(headless)),
        isaacsim([], UnlessCondition(headless)),
    ])
