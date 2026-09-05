"""PLACEHOLDER homing lane -- documents the position / MoveIt homing path.

This is deliberately the position-servo (non-torque) lane for moving the arm to a known home
pose before a torque session. It is a PLACEHOLDER: it starts rt_control_node in
mode=position_servo, guarded by `motion_opt_in` (default false). It does NOT yet include a
MoveIt bringup -- real_cartpole_moveit_config currently ships config/ only (no launch/), so
there is nothing to include; wire that in here once the MoveIt config grows a bringup launch.

SAFETY: position_servo commands the arm through PolyScope Cartesian/joint servoing. Per the
repo playbook, at the WRIST singularity (wrist_2 at 0 / +-180 deg) position/velocity modes trip
a PolyScope singularity fault -- a joint-torque mode is required there instead. Keep this lane
for well-conditioned homing poses only, and keep motion_opt_in false until the operator is
ready.
"""

import os

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

PACKAGE = "real_cartpole_bringup"


def _config_dir() -> str:
    try:
        return os.path.join(get_package_share_directory(PACKAGE), "config")
    except PackageNotFoundError:
        return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config")


def generate_launch_description() -> LaunchDescription:
    # Reuse the torque_hold operational knobs file for the shared rt_control_node params
    # (rtde_ip / rates / repo_root); mode + motion_opt_in are overridden below for homing.
    params = os.path.join(_config_dir(), "torque_hold.params.yaml")

    rtde_ip = LaunchConfiguration("rtde_ip")
    repo_root = LaunchConfiguration("repo_root")
    config_path = LaunchConfiguration("config_path")
    motion_opt_in = LaunchConfiguration("motion_opt_in")
    dry_run = LaunchConfiguration("dry_run")

    return LaunchDescription([
        DeclareLaunchArgument("rtde_ip", default_value="", description="UR5e IP; empty = offline stub source"),
        DeclareLaunchArgument("repo_root", default_value="", description="repo root holding controller_core/ + hardware/"),
        DeclareLaunchArgument("config_path", default_value="", description="controller/safety YAML (single source of truth); optional for a plain servo home"),
        DeclareLaunchArgument(
            "motion_opt_in",
            default_value="false",
            description="live-motion opt-in for homing; keep false until the operator is ready to move the arm",
        ),
        DeclareLaunchArgument(
            "dry_run",
            default_value="true",
            description="true = plan/log but do not command; set false to actually home the arm",
        ),
        Node(
            package="real_cartpole_rt",
            executable="rt_control_node",
            name="rt_control_node",
            output="screen",
            parameters=[
                params,
                {
                    "mode": "position_servo",
                    "rtde_ip": rtde_ip,
                    "repo_root": repo_root,
                    "config_path": config_path,
                    "motion_opt_in": motion_opt_in,
                    "dry_run": dry_run,
                },
            ],
        ),
    ])
