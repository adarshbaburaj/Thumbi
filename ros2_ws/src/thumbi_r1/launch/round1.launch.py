from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("repo", default_value="/home/thumbi/chand-ros2"),
        DeclareLaunchArgument("robot_python", default_value="/home/thumbi/workspaces/lerobot_v061_env/bin/python"),
        DeclareLaunchArgument("allow_live", default_value="false"),
        SetEnvironmentVariable("ROS_LOCALHOST_ONLY", "1"),
        Node(package="thumbi_r1", executable="round_server", namespace="thumbi", output="screen",
             parameters=[{"repo": LaunchConfiguration("repo"), "robot_python": LaunchConfiguration("robot_python"),
                          "allow_live": ParameterValue(LaunchConfiguration("allow_live"), value_type=bool)}]),
    ])
