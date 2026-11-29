"""Game 2 Round 1 - rice pour on ROS 2 (29 Nov). Same GO flow as Game 1:
  ros2 launch thumbi_r1 pour.launch.py option:=1 allow_live:=true
  ros2 action send_goal /thumbi/run_round thumbi_r1/action/RunRound "{dry_run: false, timeout_seconds: 120, max_attempts: 0, wait_for_start: true}"
  -> pour.py warms up (top camera, SAM 3, full plan) and reports READY; nothing moves yet
  ros2 service call /thumbi/start std_srvs/srv/Trigger      (or SPACE in plan_view, or the launcher's GO) = round clock
  ros2 service call /thumbi/pause std_srvs/srv/SetBool "{data: true}"   pause (false = resume)
Nodes: round_server (game:=pour<option>), plan_view (plan picture, SPACE = GO). No runtime_check (Game 1 VLM checks).
Args: option (1 | 2), arms (both | right: option 1 right-only), allow_live (false), view (true), repo."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("repo", default_value="/home/thumbi/chand-tests"),
        DeclareLaunchArgument("robot_python", default_value="/home/thumbi/workspaces/lerobot_v061_env/bin/python"),
        DeclareLaunchArgument("option", default_value="1"),
        DeclareLaunchArgument("arms", default_value="both"),
        DeclareLaunchArgument("allow_live", default_value="false"),
        DeclareLaunchArgument("view", default_value="true"),
        SetEnvironmentVariable("ROS_LOCALHOST_ONLY", "1"),
        Node(package="thumbi_r1", executable="round_server", namespace="thumbi", output="screen",
             parameters=[{"repo": LaunchConfiguration("repo"), "robot_python": LaunchConfiguration("robot_python"),
                          "allow_live": ParameterValue(LaunchConfiguration("allow_live"), value_type=bool),
                          "arms": LaunchConfiguration("arms"),
                          "game": PythonExpression(["'pour' + '", LaunchConfiguration("option"), "'"]),
                          "ready_timeout_s": 900.0}]),
        Node(package="thumbi_r1", executable="plan_view", namespace="thumbi", output="screen",
             condition=IfCondition(LaunchConfiguration("view"))),
    ])
