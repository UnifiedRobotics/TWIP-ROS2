"""Twip bringup: the same ROS 2 stack for the real robot and for Isaac Sim, selected by use_sim_time.

    use_sim_time:=false  real hardware: tm151_node -> /imu (launch/real/hardware.launch.py);
                         URCAN_ROS (external) -> /joint_states, /joint_commands -> URCAN_ROS
    use_sim_time:=true   Isaac Sim as the hardware (twip_isaacsim_bridge): /clock, /imu,
                         /joint_states, /point_cloud out; /joint_commands in.
                         Run from a shell with the Isaac Lab venv activated.

Identical in both modes (all on sim time when use_sim_time:=true):

    gamepad -> joy_node -> teleop_twist_joy -> /cmd_vel_joy -> twist_mux -> /cmd_vel
    /imu + /joint_states -> state_estimator -> /body_states (velocity), /odom (+TF)
    /imu + /body_states + /joint_states + /cmd_vel -> twip_policy -> /joint_commands
    robot_state_publisher (URDF + TF)

The policy publishes zeros until enabled (auto_start defaults to use_sim_time, so in Isaac Sim
it balances from the first step):
    ros2 service call /twip_policy/enable std_srvs/srv/SetBool "{data: true}"
"""

import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg = get_package_share_directory('twip')
    sim_pkg = get_package_share_directory('twip_isaacsim_bridge')

    use_sim_time = LaunchConfiguration('use_sim_time')
    params_file = LaunchConfiguration('params_file')

    def include(path, condition=None, **launch_arguments):
        return IncludeLaunchDescription(
            PythonLaunchDescriptionSource(path),
            launch_arguments=launch_arguments.items(),
            condition=condition,
        )

    twist_mux = Node(
        package='twist_mux',
        executable='twist_mux',
        name='twist_mux',
        output='screen',
        parameters=[
            os.path.join(pkg, 'config', 'nav', 'twist_mux.yaml'),
            {'use_sim_time': ParameterValue(use_sim_time, value_type=bool)},
        ],
        remappings=[('cmd_vel_out', '/cmd_vel')],
    )

    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', os.path.join(pkg, 'config', 'rviz', 'isaacsim_odom.rviz')],
        parameters=[{'use_sim_time': ParameterValue(use_sim_time, value_type=bool)}],
        condition=IfCondition(LaunchConfiguration('rviz')),
    )
    # Live commanded vs. estimated (vs. ground-truth in sim, with publish_odom: true) velocity plot.
    velocity_plot = Node(
        package='twip_state_estimator',
        executable='velocity_plot',
        name='velocity_plot',
        output='screen',
        parameters=[{'use_sim_time': ParameterValue(use_sim_time, value_type=bool)}],
        condition=IfCondition(LaunchConfiguration('plot')),
    )

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false', choices=['true', 'false'],
                              description='true: Isaac Sim is the hardware (and every node follows /clock); '
                                          'false: real robot.'),
        DeclareLaunchArgument('params_file', default_value=os.path.join(pkg, 'config', 'real', 'twip_real.yaml')),
        DeclareLaunchArgument('port', default_value='/dev/ttyACM0', description='TM151 serial port (real robot).'),
        DeclareLaunchArgument('gamepad', default_value='ps4', choices=['ps4', 'xbox']),
        DeclareLaunchArgument('use_keyboard', default_value='false'),
        DeclareLaunchArgument('checkpoint', default_value='',
                              description='Policy checkpoint file name in twip_controller/policy/; '
                                          'empty = the params file value.'),
        DeclareLaunchArgument('auto_start', default_value=use_sim_time,
                              description='Enable the policy immediately instead of waiting for the enable '
                                          'service (default: true in sim, false on the real robot).'),
        DeclareLaunchArgument('control_rate', default_value='',
                              description='Control loop rate [Hz] (state_estimator); must match the policy '
                                          'checkpoint. Empty = the params file value (50).'),
        DeclareLaunchArgument('sensor_rate', default_value='',
                              description='Sensor rate [Hz]: TM151 /imu (50, 100, 200, 400) on the robot, physics '
                                          '(/imu, /joint_states) in Isaac Sim; must match the checkpoint\'s sim.dt '
                                          'and be a whole multiple of control_rate. Empty = the params file / sim '
                                          'config value (100).'),
        DeclareLaunchArgument('headless', default_value='false', description='Isaac Sim without a viewport.'),
        DeclareLaunchArgument('sim_config', default_value=os.path.join(sim_pkg, 'config', 'twip.yaml'),
                              description='Isaac Sim bridge config (twip_isaacsim_bridge/config/twip.yaml).'),
        DeclareLaunchArgument('isaac_python', default_value='python',
                              description='Python with Isaac Sim + Isaac Lab (the activated env_isaaclab venv).'),
        DeclareLaunchArgument('rviz', default_value='false'),
        DeclareLaunchArgument('start_sim', default_value='true',
                              description='With use_sim_time: start Isaac Sim (twip_isaacsim_bridge). false = an '
                                          'external process provides /clock, /imu, /joint_states (e.g. TWIP-RL '
                                          'scripts/tools/dual_robot_compare.py).'),
        DeclareLaunchArgument('plot', default_value='false',
                              description='Live plot of commanded vs. estimated vs. ground-truth velocity and lean. '
                                          'In Isaac Sim this also publishes the ground truth (/ground_truth/odom).'),

        # Hardware: Isaac Sim or the real sensor drivers.
        include(os.path.join(sim_pkg, 'launch', 'isaacsim.launch.py'),
                IfCondition(PythonExpression(["'", use_sim_time, "' == 'true' and '",
                                              LaunchConfiguration('start_sim'), "' == 'true'"])),
                headless=LaunchConfiguration('headless'), isaac_python=LaunchConfiguration('isaac_python'),
                config=LaunchConfiguration('sim_config'), ground_truth=LaunchConfiguration('plot'),
                physics_rate=LaunchConfiguration('sensor_rate')),
        include(os.path.join(pkg, 'launch', 'real', 'hardware.launch.py'), UnlessCondition(use_sim_time),
                params_file=params_file, port=LaunchConfiguration('port'), rate=LaunchConfiguration('sensor_rate')),

        # Shared stack.
        include(os.path.join(pkg, 'launch', 'include', 'rsp.launch.py'), use_sim_time=use_sim_time),
        include(os.path.join(pkg, 'launch', 'real', 'state_estimation.launch.py'),
                params_file=params_file, use_sim_time=use_sim_time,
                control_rate=LaunchConfiguration('control_rate'), sensor_rate=LaunchConfiguration('sensor_rate')),
        include(os.path.join(pkg, 'launch', 'real', 'policy.launch.py'),
                params_file=params_file, use_sim_time=use_sim_time,
                auto_start=LaunchConfiguration('auto_start'), checkpoint=LaunchConfiguration('checkpoint')),
        include(os.path.join(pkg, 'launch', 'teleop', 'joystick.launch.py'),
                gamepad=LaunchConfiguration('gamepad'), use_keyboard=LaunchConfiguration('use_keyboard'),
                cmd_vel_topic='/cmd_vel_joy', use_sim_time=use_sim_time),
        twist_mux,
        rviz,
        velocity_plot,
    ])
