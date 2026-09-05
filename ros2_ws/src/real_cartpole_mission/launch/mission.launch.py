"""Launch the mission orchestrator node.

Standalone by design: this node has NO robot I/O, so it is safe to launch before
the RT node exists (its service clients wait with a bounded timeout and fail
cleanly rather than hang). Compose it with the RT bringup in a later phase.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    loop_rate_hz = LaunchConfiguration("loop_rate_hz")
    service_timeout_s = LaunchConfiguration("service_timeout_s")
    require_rt_services = LaunchConfiguration("require_rt_services")

    orchestrator = Node(
        package="real_cartpole_mission",
        executable="mission_orchestrator_node",
        name="mission_orchestrator_node",
        output="screen",
        parameters=[
            {
                "loop_rate_hz": loop_rate_hz,
                "service_timeout_s": service_timeout_s,
                "require_rt_services": require_rt_services,
            }
        ],
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument("loop_rate_hz", default_value="20.0"),
            DeclareLaunchArgument("service_timeout_s", default_value="2.0"),
            DeclareLaunchArgument("require_rt_services", default_value="false"),
            orchestrator,
        ]
    )
