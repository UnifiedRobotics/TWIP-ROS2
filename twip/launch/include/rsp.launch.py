import os
from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.substitutions import LaunchConfiguration, Command
from launch.actions import DeclareLaunchArgument
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
import xacro


def generate_launch_description():

    # Process the URDF file
    pkg_path = os.path.join(get_package_share_directory('twip'))
    xacro_file = os.path.join(pkg_path,'urdf', 'v2','robot.urdf.xacro')

    robot_description_config = ParameterValue(Command(['xacro ', xacro_file]), value_type=str)

    use_sim_time_arg = DeclareLaunchArgument(
        'use_sim_time',
        default_value='false',
        description='Use simulation (Isaac Sim) time via /clock instead of wall-clock time.',
    )
    use_sim_time = LaunchConfiguration('use_sim_time')

    # Create a robot_state_publisher node
    params = {'robot_description': robot_description_config, 'use_sim_time': use_sim_time}

    node_robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[params]
    )

    return LaunchDescription([
        use_sim_time_arg,
        # DeclareLaunchArgument(
        #     'HW_mode',
        #     default_value='mock',
        #     description='Options : mock, real, gazebo'),

        node_robot_state_publisher
    ])