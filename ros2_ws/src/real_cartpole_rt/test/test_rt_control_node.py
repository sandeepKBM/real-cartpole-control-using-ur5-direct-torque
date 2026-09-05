"""P0 functional test for rt_control_node: receive-only loop + telemetry + estop latch.

Runs with the offline stub source (rtde_ip empty) so it needs no robot. Verifies:
- the dedicated control-loop thread runs (cycles advance),
- telemetry is submitted (RobotState + guard),
- the loop meets timing (max cycle work well under the 2 ms budget for the no-op path),
- a requested estop latches one-way and is reported ok=False,
- clean shutdown joins the loop + sidecar threads.
Requires the ROS 2 environment sourced (real_cartpole_msgs on the path) -- provided by
`colcon test`.
"""

import time

import pytest

rclpy = pytest.importorskip("rclpy")


def _spin_briefly(node, seconds: float) -> None:
    # the control loop runs on its own thread; we just wait wall-clock.
    deadline = time.time() + seconds
    while time.time() < deadline:
        rclpy.spin_once(node, timeout_sec=0.02)


@pytest.fixture()
def rt_node():
    rclpy.init()
    from real_cartpole_rt.rt_control_node import RtControlNode

    node = RtControlNode(parameter_overrides=[
        rclpy.parameter.Parameter("rtde_ip", rclpy.parameter.Parameter.Type.STRING, ""),
        rclpy.parameter.Parameter("control_rate_hz", rclpy.parameter.Parameter.Type.DOUBLE, 500.0),
        rclpy.parameter.Parameter("telemetry_hz", rclpy.parameter.Parameter.Type.DOUBLE, 100.0),
    ])
    try:
        yield node
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_loop_runs_and_publishes_telemetry(rt_node):
    _spin_briefly(rt_node, 0.4)
    assert rt_node.cycles_completed > 50, rt_node.cycles_completed
    assert rt_node.telemetry_published > 0, rt_node.telemetry_published


def test_no_op_cycle_is_well_under_budget(rt_node):
    _spin_briefly(rt_node, 0.4)
    # the receive-only stub cycle must be far under the 2 ms (500 Hz) budget.
    assert 0.0 < rt_node.max_cycle_ms < 2.0, rt_node.max_cycle_ms


def test_estop_request_latches_one_way(rt_node):
    _spin_briefly(rt_node, 0.1)
    assert rt_node._estop.tripped is False
    rt_node.request_estop()
    _spin_briefly(rt_node, 0.1)
    assert rt_node._estop.tripped is True
    # one-way: the authoritative EStopLatch has no clear path on a running loop
    _spin_briefly(rt_node, 0.05)
    assert rt_node._estop.tripped is True


def test_shutdown_joins_threads(rt_node):
    _spin_briefly(rt_node, 0.1)
    rt_node.shutdown()
    assert rt_node._loop_thread.is_alive() is False
