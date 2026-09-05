"""Bring up rt_control_node in mode=torque_hold.

Commands a static gravity/posture hold at the current pose. This applies LIVE joint torques
when dry_run is false, so it is guarded: `motion_opt_in` defaults false and must be flipped by
the operator. The operator MUST also point `config_path` at a real controller YAML -- with it
empty the node does no controller compute (nothing to hold with).

Operational knobs come from config/torque_hold.params.yaml; the launch args below override the
few an operator sets per session. Controller gains / safety thresholds are NOT here -- they
live in the controller YAML (single source of truth).
"""

import os

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

PACKAGE = "real_cartpole_bringup"


def _config_dir() -> str:
    """Share config dir if the package is built+installed, else the in-source fallback.

    Lets this launch file construct a LaunchDescription for syntax/telaunch checks before a
    colcon build, while resolving to the installed share path at real runtime.
    """
    try:
        return os.path.join(get_package_share_directory(PACKAGE), "config")
    except PackageNotFoundError:
        return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config")


def generate_launch_description() -> LaunchDescription:
    params = os.path.join(_config_dir(), "torque_hold.params.yaml")

    rtde_ip = LaunchConfiguration("rtde_ip")
    repo_root = LaunchConfiguration("repo_root")
    config_path = LaunchConfiguration("config_path")
    motion_opt_in = LaunchConfiguration("motion_opt_in")
    dry_run = LaunchConfiguration("dry_run")

    return LaunchDescription([
        DeclareLaunchArgument("rtde_ip", default_value="", description="UR5e IP; empty = offline stub source"),
        DeclareLaunchArgument("repo_root", default_value="", description="repo root holding controller_core/ + hardware/ + the controller YAML"),
        DeclareLaunchArgument(
            "config_path",
            default_value="",
            description="controller/safety YAML (single source of truth for gains); MUST be set to a real file for the node to compute a hold",
        ),
        DeclareLaunchArgument(
            "motion_opt_in",
            default_value="false",
            description="live-torque opt-in; keep false until the operator is ready to command the arm",
        ),
        DeclareLaunchArgument(
            "dry_run",
            default_value="true",
            description="true = compute + log but do not command; set false for a live hold",
        ),
        Node(
            package="real_cartpole_rt",
            executable="rt_control_node",
            name="rt_control_node",
            output="screen",
            parameters=[
                params,
                {
                    "mode": "torque_hold",
                    "rtde_ip": rtde_ip,
                    "repo_root": repo_root,
                    "config_path": config_path,
                    "motion_opt_in": motion_opt_in,
                    "dry_run": dry_run,
                },
            ],
        ),
    ])
