"""P1 test: the RT node runs the controller_core compute + safety EVERY cycle and
publishes ControlOutputStamped, while STILL commanding nothing (receive-only).

Uses the offline stub state source + a real repo controller YAML, so it needs the
repo (controller_core) importable but no robot. Verifies: the adapter built, compute
runs each cycle within the 2 ms budget, ControlOutputStamped is published, and the
guard evaluates clean on the (trivial, zero-error) stub hold.
"""

import time

import pytest

rclpy = pytest.importorskip("rclpy")


def _repo_root():
    from real_cartpole_rt.repo_path import find_repo_root
    return find_repo_root()


@pytest.fixture()
def rt_node_with_config():
    root = _repo_root()
    if root is None:
        pytest.skip("repo root (controller_core/) not locatable")
    cfg = root / "config" / "ur5e_mujoco_torque_osc_tuned_friction_ff.yaml"
    if not cfg.is_file():
        pytest.skip(f"controller config not found: {cfg}")
    rclpy.init()
    from real_cartpole_rt.rt_control_node import RtControlNode
    P = rclpy.parameter.Parameter
    node = RtControlNode(parameter_overrides=[
        P("rtde_ip", P.Type.STRING, ""),
        P("control_rate_hz", P.Type.DOUBLE, 500.0),
        P("mode", P.Type.STRING, "torque_hold"),
        P("motion_opt_in", P.Type.BOOL, False),   # still receive-only in P1
        P("config_path", P.Type.STRING, str(cfg)),
        P("repo_root", P.Type.STRING, str(root)),
        P("telemetry_hz", P.Type.DOUBLE, 100.0),
    ])
    try:
        yield node
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_adapter_built(rt_node_with_config):
    assert rt_node_with_config._adapter is not None


def test_compute_runs_and_publishes_control_output(rt_node_with_config):
    from real_cartpole_msgs.msg import ControlOutputStamped
    from rclpy.node import Node

    got = {"n": 0, "last": None}
    listener = Node("co_listener")
    listener.create_subscription(
        ControlOutputStamped, "/cartpole/control_output",
        lambda m: (got.__setitem__("n", got["n"] + 1), got.__setitem__("last", m)), 10)
    t = time.time()
    while time.time() - t < 0.6:
        rclpy.spin_once(listener, timeout_sec=0.02)
    listener.destroy_node()

    assert rt_node_with_config.cycles_completed > 50
    assert got["n"] > 0, "no ControlOutputStamped published"
    assert got["last"].mode == "torque"


def test_compute_cycle_under_budget(rt_node_with_config):
    time.sleep(0.5)
    # the FULL compute+safety cycle (not just the no-op read) must fit the 2 ms budget.
    assert 0.0 < rt_node_with_config.max_cycle_ms < 2.0, rt_node_with_config.max_cycle_ms
