"""Optional Laya decision node: ros2 launch thumbi_laya laya.launch.py [device:=cpu|cuda]
Separate from round1.launch.py on purpose; nothing in Round 1 subscribes to it."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("device", default_value="cpu"),
        DeclareLaunchArgument("model", default_value="convaiinnovations/laya"),
        SetEnvironmentVariable("ROS_LOCALHOST_ONLY", "1"),
        Node(package="thumbi_laya", executable="laya_node", namespace="thumbi", output="screen",
             parameters=[{"device": LaunchConfiguration("device"), "model": LaunchConfiguration("model")}]),
    ])
