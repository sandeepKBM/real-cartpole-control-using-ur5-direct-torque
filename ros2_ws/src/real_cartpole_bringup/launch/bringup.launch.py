"""Visualization + receive-only bring-up.

Starts:
  * robot_state_publisher fed from real_cartpole_description's ur5e_cartpole xacro,
  * RViz,
  * rt_control_node in RECEIVE-ONLY mode (dry_run=true, motion_opt_in=false, mode=idle),

so /joint_states from the node drives the RViz model. NO torque is commanded on this path --
it is the safe telemetry/visualization lane. Set rtde_ip to stream a real UR5e (still
receive-only); leave it empty for the offline stub source.
"""

import os

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node

PACKAGE = "real_cartpole_bringup"
DESCRIPTION_PACKAGE = "real_cartpole_description"


def _bringup_config_dir() -> str:
    try:
        return os.path.join(get_package_share_directory(PACKAGE), "config")
    except PackageNotFoundError:
        return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config")


def _description_urdf() -> str:
    """xacro path from the description package's share dir, with an in-source fallback so the
    LaunchDescription still constructs before a colcon build."""
    urdf_rel = os.path.join("urdf", "ur5e_cartpole.urdf.xacro")
    try:
        return os.path.join(get_package_share_directory(DESCRIPTION_PACKAGE), urdf_rel)
    except PackageNotFoundError:
        # <ws>/src/real_cartpole_bringup/launch/ -> <ws>/src/real_cartpole_description/
        src_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        return os.path.join(src_dir, DESCRIPTION_PACKAGE, urdf_rel)


def generate_launch_description() -> LaunchDescription:
    params = os.path.join(_bringup_config_dir(), "torque_hold.params.yaml")
    urdf_path = _description_urdf()

    rtde_ip = LaunchConfiguration("rtde_ip")
    repo_root = LaunchConfiguration("repo_root")
    use_rviz = LaunchConfiguration("use_rviz")

    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        output="screen",
        parameters=[{"robot_description": Command(["xacro ", urdf_path])}],
    )

    rviz = Node(
        package="rviz2",
        executable="rviz2",
        output="screen",
        condition=IfCondition(use_rviz),
    )

    # rt_control_node in RECEIVE-ONLY: idle mode, dry_run true, motion_opt_in false -> no torque.
    rt_node = Node(
        package="real_cartpole_rt",
        executable="rt_control_node",
        name="rt_control_node",
        output="screen",
        parameters=[
            params,
            {
                "mode": "idle",
                "motion_opt_in": False,
                "dry_run": True,
                "config_path": "",  # receive-only: no controller compute
                "rtde_ip": rtde_ip,
                "repo_root": repo_root,
            },
        ],
    )

    return LaunchDescription([
        DeclareLaunchArgument("rtde_ip", default_value="", description="UR5e IP; empty = offline stub source (still receive-only)"),
        DeclareLaunchArgument("repo_root", default_value="", description="repo root holding controller_core/ + hardware/"),
        DeclareLaunchArgument("use_rviz", default_value="true", description="launch RViz (set false for headless telemetry only)"),
        robot_state_publisher,
        rviz,
        rt_node,
    ])
