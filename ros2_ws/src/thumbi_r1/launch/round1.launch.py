"""Round 1 (colour -> bin) on ROS 2. Nodes:
  round_server   action /thumbi/run_round, services /thumbi/start + /thumbi/pause, plan image, events
  runtime_check  advisory: gripper force sensor + Qwen3-VL wrist check every ~2 s -> /thumbi/runtime_check
  plan_view      operator window (SPACE = GO, P = pause)
Args: allow_live (false), check (true), view (true), vlm_url (http://127.0.0.1:8091 = Qwen3-VL 4B; 8092 = Gemma 4),
arms (right | both, test matrix 28 Nov), laya (false: Laya System-1 judge in runtime_check), round (Game 1 round 1|2|3,
default env CHAND_ROUND or 1; rounds 2/3 make round_server set CHAND_ROS_SHAPE_VLM=1). Level: env CHAND_LEVEL."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.substitutions import EnvironmentVariable, LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    repo = LaunchConfiguration("repo")
    return LaunchDescription([
        DeclareLaunchArgument("repo", default_value="/home/thumbi/chand-tests"),
        DeclareLaunchArgument("robot_python", default_value="/home/thumbi/workspaces/lerobot_v061_env/bin/python"),
        DeclareLaunchArgument("allow_live", default_value="false"),
        DeclareLaunchArgument("check", default_value="true"),
        DeclareLaunchArgument("view", default_value="true"),
        DeclareLaunchArgument("vlm_url", default_value="http://127.0.0.1:8091"),
        DeclareLaunchArgument("arms", default_value="right"),
        DeclareLaunchArgument("laya", default_value="false"),
        DeclareLaunchArgument("bin_complete", default_value="true"),
        DeclareLaunchArgument("isolated_first", default_value="true"),
        DeclareLaunchArgument("round", default_value=EnvironmentVariable("CHAND_ROUND", default_value="1")),
        SetEnvironmentVariable("ROS_LOCALHOST_ONLY", "1"),
        SetEnvironmentVariable("CHAND_ROUND", LaunchConfiguration("round")),
        SetEnvironmentVariable("CHAND_BIN_COMPLETE", PythonExpression(["'1' if '", LaunchConfiguration("bin_complete"), "'.lower() == 'true' else '0'"])),
        SetEnvironmentVariable("CHAND_ISOLATED_FIRST", PythonExpression(["'1' if '", LaunchConfiguration("isolated_first"), "'.lower() == 'true' else '0'"])),
        Node(package="thumbi_r1", executable="round_server", namespace="thumbi", output="screen",
             parameters=[{"repo": repo, "robot_python": LaunchConfiguration("robot_python"),
                          "allow_live": ParameterValue(LaunchConfiguration("allow_live"), value_type=bool),
                          "arms": LaunchConfiguration("arms")}]),
        Node(package="thumbi_r1", executable="runtime_check", namespace="thumbi", output="screen",
             condition=IfCondition(LaunchConfiguration("check")),
             parameters=[{"vlm_url": LaunchConfiguration("vlm_url"),
                          "arms": PythonExpression(["'right,left' if '", LaunchConfiguration("arms"), "' == 'both' else 'right'"]),
                          "laya": ParameterValue(LaunchConfiguration("laya"), value_type=bool),
                          "log_dir": [repo, "/logs/ros2"]}]),
        Node(package="thumbi_r1", executable="plan_view", namespace="thumbi", output="screen",
             condition=IfCondition(LaunchConfiguration("view"))),
    ])
