import os
from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, TextSubstitution
from launch_ros.actions import Node

def generate_launch_description():

    use_keyboard = LaunchConfiguration('use_keyboard')
    gamepad = LaunchConfiguration('gamepad')
    cmd_vel_topic = LaunchConfiguration('cmd_vel_topic')

    use_keyboard_arg = DeclareLaunchArgument(
        'use_keyboard',
        default_value='false',
        description='Drive with teleop_twist_keyboard (in this terminal) instead of a gamepad.'
    )

    cmd_vel_topic_arg = DeclareLaunchArgument(
        'cmd_vel_topic',
        default_value='/cmd_vel',
        description='Topic the teleop node publishes Twist on (e.g. /cmd_vel_joy when behind twist_mux).'
    )

    gamepad_arg = DeclareLaunchArgument(
        'gamepad',
        default_value='ps4',
        choices=['ps4', 'xbox'],
        description='Gamepad axis/button mapping, loaded from config/joystick_<gamepad>.yaml.'
    )

    joy_params = PathJoinSubstitution([
        get_package_share_directory('twip'),
        'config', 'teleop',
        [TextSubstitution(text='joystick_'), gamepad, TextSubstitution(text='.yaml')],
    ])

    joy_node = Node(
        package='joy',
        executable='joy_node',
        name='joy_node',
        output='screen',
        parameters=[joy_params],
        condition=UnlessCondition(use_keyboard)
    )

    teleop_node = Node(
        package='teleop_twist_joy',
        executable='teleop_node',
        name='teleop_node',
        output='screen',
        parameters=[joy_params],
        remappings=[('cmd_vel', cmd_vel_topic)],
        condition=UnlessCondition(use_keyboard)
    )

    teleop_keyboard_node = Node(
        package='teleop_twist_keyboard',
        executable='teleop_twist_keyboard',
        name='teleop_twist_keyboard',
        output='screen',
        prefix='gnome-terminal --wait --',
        remappings=[('cmd_vel', cmd_vel_topic)],
        condition=IfCondition(use_keyboard)
    )

    return LaunchDescription([
        use_keyboard_arg,
        gamepad_arg,
        cmd_vel_topic_arg,
        joy_node,
        teleop_node,
        teleop_keyboard_node
    ])
