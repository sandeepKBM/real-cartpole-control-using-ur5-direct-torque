"""P0: bring up rt_control_node in RECEIVE-ONLY mode.

No motion. With rtde_ip empty (default) it runs the offline stub source; set the
`rtde_ip` launch arg to stream real UR5e state (still receive-only -- motion_opt_in
stays false). Validate telemetry in RViz and clean loop timing before any later phase.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    params = os.path.join(
        get_package_share_directory("real_cartpole_rt"), "config", "rt_receive_only.params.yaml"
    )
    rtde_ip = LaunchConfiguration("rtde_ip")
    repo_root = LaunchConfiguration("repo_root")
    return LaunchDescription([
        DeclareLaunchArgument("rtde_ip", default_value="", description="UR5e IP; empty = offline stub"),
        DeclareLaunchArgument("repo_root", default_value="", description="repo root holding controller_core/ + hardware/"),
        Node(
            package="real_cartpole_rt",
            executable="rt_control_node",
            name="rt_control_node",
            output="screen",
            parameters=[params, {"rtde_ip": rtde_ip, "repo_root": repo_root}],
        ),
    ])
