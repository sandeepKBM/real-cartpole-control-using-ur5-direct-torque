"""P4-rt test: operator services route through the authoritative in-process E-stop
latch, and NO guard threshold is a ROS parameter (single source of truth = the YAML).

Verifies:
- a ROS /cartpole/estop request trips the in-process EStopLatch and the guard telemetry
  goes ok=False (ROS observes+requests; the latch is authoritative);
- the latch is one-way (clear is refused on a live loop);
- /cartpole/set_control_mode updates the mode snapshot; /cartpole/arm_motion_opt_in
  refuses to arm without an operator ack;
- the node declares NO guard-threshold parameters (drift/orientation/joint-velocity),
  so no topic/param can move a trip point.
Runs on the offline stub; needs the ROS env sourced (colcon test provides it).
"""

import time

import pytest

rclpy = pytest.importorskip("rclpy")


def _call(executor, client, req, timeout=3.0):
    fut = client.call_async(req)
    executor.spin_until_future_complete(fut, timeout_sec=timeout)
    assert fut.done(), "service call did not complete"
    return fut.result()


@pytest.fixture()
def rig():
    rclpy.init()
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from real_cartpole_rt.rt_control_node import RtControlNode

    P = rclpy.parameter.Parameter
    rt = RtControlNode(parameter_overrides=[
        P("rtde_ip", P.Type.STRING, ""),
        P("mode", P.Type.STRING, "idle"),
        P("control_rate_hz", P.Type.DOUBLE, 500.0),
    ])
    client = Node("svc_client")
    ex = SingleThreadedExecutor()
    ex.add_node(rt)
    ex.add_node(client)
    try:
        yield rt, client, ex
    finally:
        rt.destroy_node()
        client.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_estop_service_trips_inprocess_latch(rig):
    from real_cartpole_msgs.srv import EStop
    rt, client, ex = rig
    cli = client.create_client(EStop, "/cartpole/estop")
    assert cli.wait_for_service(timeout_sec=3.0)
    assert rt._estop.tripped is False
    resp = _call(ex, cli, EStop.Request(clear=False))
    assert resp.success is True and resp.estop_latched is True
    assert rt._estop.tripped is True  # the AUTHORITATIVE in-process latch tripped

    # one-way: clear is refused on a live loop
    resp2 = _call(ex, cli, EStop.Request(clear=True, operator_ack="ack"))
    assert resp2.success is False
    assert rt._estop.tripped is True


def test_set_mode_and_arm_services(rig):
    from real_cartpole_msgs.srv import ArmMotionOptIn, SetControlMode
    rt, client, ex = rig
    mode_cli = client.create_client(SetControlMode, "/cartpole/set_control_mode")
    arm_cli = client.create_client(ArmMotionOptIn, "/cartpole/arm_motion_opt_in")
    assert mode_cli.wait_for_service(timeout_sec=3.0)
    assert arm_cli.wait_for_service(timeout_sec=3.0)

    r = _call(ex, mode_cli, SetControlMode.Request(mode="torque_hold", motion_opt_in=False))
    assert r.accepted is True
    assert rt._snapshot_command()["mode"] == "torque_hold"

    r = _call(ex, mode_cli, SetControlMode.Request(mode="not_a_mode"))
    assert r.accepted is False

    # arming requires a non-empty operator ack
    r = _call(ex, arm_cli, ArmMotionOptIn.Request(opt_in=True, operator_ack=""))
    assert r.armed is False
    r = _call(ex, arm_cli, ArmMotionOptIn.Request(opt_in=True, operator_ack="operator-xyz"))
    assert r.armed is True
    assert rt._snapshot_command()["motion_opt_in"] is True


def test_no_guard_threshold_is_a_ros_param(rig):
    rt, _client, _ex = rig
    declared = set(rt._parameters.keys()) if hasattr(rt, "_parameters") else set()
    # guard thresholds live in the controller YAML, never as ROS params.
    forbidden = {
        "max_abs_y_drift_m", "max_abs_z_drift_m", "max_abs_orthogonal_drift_m",
        "max_orientation_error_rad", "max_joint_velocity_radps",
    }
    assert forbidden.isdisjoint(declared), f"guard threshold leaked into ROS params: {forbidden & declared}"
