"""Real-robot bringup: TM151 + Kalman filter, RL policy, teleop through twist_mux, and
robot_state_publisher. No navigation yet (twist_mux keeps its /cmd_vel_nav input configured
for later).

    gamepad -> joy_node -> /joy -> teleop_twist_joy -> /cmd_vel_joy -> twist_mux -> /cmd_vel -> policy
    TM151 -> tm151_node -> /imu -> state_estimator -> /body_state, /odom   URCAN_ROS -> /joint_states
    /body_state + /joint_states + /cmd_vel -> twip_policy -> /joint_commands -> URCAN_ROS

URCAN_ROS (CAN <-> ROS for the wheels) is NOT started here. The policy publishes zeros until
enabled: ros2 service call /twip_policy/enable std_srvs/srv/SetBool "{data: true}"
"""

import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory('twip')
    params_file = LaunchConfiguration('params_file')

    def include(*path, **launch_arguments):
        return IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(pkg, *path)),
            launch_arguments={k: v for k, v in launch_arguments.items()}.items(),
        )

    twist_mux = Node(
        package='twist_mux',
        executable='twist_mux',
        name='twist_mux',
        output='screen',
        parameters=[os.path.join(pkg, 'config', 'nav', 'twist_mux.yaml')],
        remappings=[('cmd_vel_out', '/cmd_vel')],
    )

    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=os.path.join(pkg, 'config', 'real', 'twip_real.yaml')),
        DeclareLaunchArgument('port', default_value='/dev/ttyACM0', description='TM151 serial port.'),
        DeclareLaunchArgument('gamepad', default_value='ps4', choices=['ps4', 'xbox']),
        DeclareLaunchArgument('use_keyboard', default_value='false'),
        DeclareLaunchArgument('checkpoint', default_value='',
                              description='Policy checkpoint file name in twip_controller/policy/; '
                                          'empty = the params file value.'),
        DeclareLaunchArgument('auto_start', default_value='false',
                              description='Enable the policy immediately instead of waiting for the enable service.'),

        include('launch', 'include', 'rsp.launch.py', use_sim_time='false'),
        include('launch', 'real', 'state_estimation.launch.py',
                params_file=params_file, port=LaunchConfiguration('port')),
        include('launch', 'real', 'policy.launch.py',
                params_file=params_file, auto_start=LaunchConfiguration('auto_start'),
                checkpoint=LaunchConfiguration('checkpoint')),
        include('launch', 'teleop', 'joystick.launch.py',
                gamepad=LaunchConfiguration('gamepad'),
                use_keyboard=LaunchConfiguration('use_keyboard'),
                cmd_vel_topic='/cmd_vel_joy'),
        twist_mux,
    ])
