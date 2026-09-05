"""Bring up the full flip-and-hold system: rt_control_node (mode=flip_hold) + the mission
orchestrator, together.

rt_control_node runs the swing-up -> catch -> LQR-hold cascade (live joint torques when
dry_run is false); mission_orchestrator_node hosts the /cartpole/flip_and_hold action and the
service clients that sequence it. The orchestrator has no robot I/O and starts cleanly even if
the RT node's services are not up yet (require_rt_services defaults false).

GUARDED: this commands the arm. `motion_opt_in` defaults false and must be flipped by the
operator. `config_path` (controller/safety YAML) and `gains_path` (LQR gains for the hold
half) MUST point at real files -- both are single-source-of-truth artifacts that do NOT live
in this package's param YAML. Operational knobs come from config/flip_hold.params.yaml.
"""

import os

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

PACKAGE = "real_cartpole_bringup"


def _config_dir() -> str:
    """Share config dir if built+installed, else the in-source fallback (pre-build checks)."""
    try:
        return os.path.join(get_package_share_directory(PACKAGE), "config")
    except PackageNotFoundError:
        return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config")


def generate_launch_description() -> LaunchDescription:
    params = os.path.join(_config_dir(), "flip_hold.params.yaml")

    rtde_ip = LaunchConfiguration("rtde_ip")
    repo_root = LaunchConfiguration("repo_root")
    config_path = LaunchConfiguration("config_path")
    gains_path = LaunchConfiguration("gains_path")
    motion_opt_in = LaunchConfiguration("motion_opt_in")
    dry_run = LaunchConfiguration("dry_run")

    rt_node = Node(
        package="real_cartpole_rt",
        executable="rt_control_node",
        name="rt_control_node",
        output="screen",
        parameters=[
            params,
            {
                "mode": "flip_hold",
                "rtde_ip": rtde_ip,
                "repo_root": repo_root,
                "config_path": config_path,
                "gains_path": gains_path,
                "motion_opt_in": motion_opt_in,
                "dry_run": dry_run,
            },
        ],
    )

    mission_node = Node(
        package="real_cartpole_mission",
        executable="mission_orchestrator_node",
        name="mission_orchestrator_node",
        output="screen",
        parameters=[params],
    )

    return LaunchDescription([
        DeclareLaunchArgument("rtde_ip", default_value="", description="UR5e IP; empty = offline stub source"),
        DeclareLaunchArgument("repo_root", default_value="", description="repo root holding controller_core/ + hardware/ + the YAML/JSON below"),
        DeclareLaunchArgument(
            "config_path",
            default_value="",
            description="controller/safety YAML (single source of truth for controller gains); MUST be a real file",
        ),
        DeclareLaunchArgument(
            "gains_path",
            default_value="",
            description="LQR gains JSON for the catch/hold half (single source of truth); MUST be a real file",
        ),
        DeclareLaunchArgument(
            "motion_opt_in",
            default_value="false",
            description="live-torque opt-in; keep false until the operator is ready to flip the pole",
        ),
        DeclareLaunchArgument(
            "dry_run",
            default_value="true",
            description="true = compute + log but do not command; set false for a live run",
        ),
        rt_node,
        mission_node,
    ])
