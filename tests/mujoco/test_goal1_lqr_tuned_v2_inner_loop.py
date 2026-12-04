"""WP6 (2026-12-03): why the Goal 1 LQR catch fails under the real-arm inner loop, as tests.

Conditions are the ones the real run uses: ``catch_only`` from a placed-inverted start,
3-step (6 ms) actuation delay, realistic encoder (2 ms latency, LS window 8 / order 2),
``guard_profile: workspace``, bundle K from ``config/real_pendulum_goal1_params.json``.

* Under ``config/ur5e_real_pendulum_goal1_osc_tuned_v2.yaml`` AS-IS the bundle K does not hold.
* Under tuned_v2 + the bisected inner-loop overrides
  (``tools/diagnostics/goal1_lqr_tuned_v2.py::CANDIDATE_*``: kd_x 40, soft y/z,
  lambda_diagonal_shaping off; controller friction_feedforward stays OFF) the SAME K holds,
  and the K=0 counterfactual from the identical start falls (the hold is control, not hinge
  friction).
* The kd_x part is load-bearing: reverting only kd_x to tuned_v2's 20.636 falls again.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

mujoco = pytest.importorskip("mujoco")

from controller_core.x_axis_cartesian_impedance import CartesianImpedanceConfig  # noqa: E402
import tools.diagnostics.goal1_lqr_tuned_v2 as T  # noqa: E402
from tools.diagnostics.pendulum_goal1_cascade_sim import (  # noqa: E402
    REALISTIC_ENCODER, make_rig, run_goal1_cascade_sim,
)

OLD_BUNDLE = REPO_ROOT / "config" / "real_pendulum_goal1_params.json"
V2_CONFIG = REPO_ROOT / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v2.yaml"


@pytest.fixture(scope="module")
def rig():
    return make_rig()


@pytest.fixture(scope="module")
def old_lqr():
    return json.loads(OLD_BUNDLE.read_text())["lqr"]


@pytest.fixture(scope="module")
def candidate_config(tmp_path_factory):
    return T.write_candidate_config(tmp_path_factory.mktemp("wp6") / "candidate.yaml")


def _catch(rig, config, K, a_max, v_max, *, phi=0.05, thetadot=0.0, delay=3, latency_ms=2.0,
           hold_s=4.0, seed=0, frictionloss_scale=1.0):
    enc = dict(REALISTIC_ENCODER, latency_ms=latency_ms, ls_n=8, ls_order=2)
    return run_goal1_cascade_sim(
        rig["model"], hanging_angle=rig["hanging_angle"], inverted_angle=rig["inverted_angle"],
        constants=rig["constants"], arm_q=rig["arm_q"], mode="catch_only",
        config_path=Path(config), actuation_delay_steps=delay, guard_profile="workspace",
        K=list(K), lqr_a_max=a_max, v_max=v_max, s_switch=1e9, phi_switch_max_rad=np.pi,
        start={"phi_up_rad": phi, "thetadot": thetadot}, encoder=enc, seed=seed,
        duration_s=hold_s + 0.05, hold_s=hold_s, frictionloss_scale=frictionloss_scale)


def test_candidate_config_is_tuned_v2_plus_overrides_only(candidate_config):
    src = yaml.safe_load(V2_CONFIG.read_text())
    cand = yaml.safe_load(Path(candidate_config).read_text())
    assert "hardware" not in cand                     # sim-only by construction
    for k, v in T.CANDIDATE_GAIN_OVERRIDES.items():
        assert cand["controller"]["gains"][k] == v
    for k, v in T.CANDIDATE_CONTROLLER_OVERRIDES.items():
        assert cand["controller"][k] == v
    # every other gain / controller field is tuned_v2's
    for k, v in src["controller"]["gains"].items():
        if k not in T.CANDIDATE_GAIN_OVERRIDES:
            assert cand["controller"]["gains"][k] == v, k
    for k, v in src["controller"].items():
        if k not in T.CANDIDATE_CONTROLLER_OVERRIDES and k != "gains":
            assert cand["controller"][k] == v, k
    # and the parser actually takes the overrides (VERIFY THE EFFECT rule)
    c = CartesianImpedanceConfig.from_controller_yaml_section(cand["controller"])
    g = c.gains if hasattr(c, "gains") else c
    assert g.kd_x == 40.0 and g.kp_y == 80.0 and g.kp_z == 120.0
    assert c.lambda_diagonal_shaping is False
    assert c.friction_feedforward is False


def test_bundle_K_does_not_hold_under_tuned_v2_as_is(rig, old_lqr):
    r = _catch(rig, V2_CONFIG, old_lqr["K"], old_lqr["a_max"], old_lqr["v_max"])
    assert not (r["held"] and r["final_abs_phi_rad"] <= 0.05)
    assert r["max_abs_phi_after_switch_rad"] > 1.0


@pytest.mark.parametrize("phi", [0.05, -0.05])
def test_bundle_K_holds_under_candidate_inner_loop_and_K0_falls(rig, old_lqr, candidate_config,
                                                                 phi):
    r = _catch(rig, candidate_config, old_lqr["K"], old_lqr["a_max"], old_lqr["v_max"], phi=phi)
    assert r["switched"] and not r["guard_fired"], r["guard_reason"]
    assert r["hold_duration_s"] >= 4.0 - 1e-9
    assert r["final_abs_phi_rad"] <= 0.05
    assert r["max_abs_phi_after_switch_rad"] <= 0.1
    r0 = _catch(rig, candidate_config, [0.0, 0.0, 0.0, 0.0], old_lqr["a_max"], old_lqr["v_max"],
                phi=phi)
    assert r0["max_abs_phi_after_switch_rad"] > 1.0   # K=0 falls from the identical start


def test_kd_x_is_load_bearing(rig, old_lqr, candidate_config, tmp_path):
    d = yaml.safe_load(Path(candidate_config).read_text())
    d["controller"]["gains"]["kd_x"] = 20.636          # tuned_v2's value, everything else kept
    p = tmp_path / "kdx_reverted.yaml"
    p.write_text(yaml.safe_dump(d, sort_keys=False))
    r = _catch(rig, p, old_lqr["K"], old_lqr["a_max"], old_lqr["v_max"])
    assert not (r["held"] and r["final_abs_phi_rad"] <= 0.05)


def _short(rig, start):
    return run_goal1_cascade_sim(
        rig["model"], hanging_angle=rig["hanging_angle"], inverted_angle=rig["inverted_angle"],
        constants=rig["constants"], arm_q=rig["arm_q"], mode="catch_only",
        config_path=V2_CONFIG, actuation_delay_steps=0, guard_profile="workspace",
        K=[0.0, 0.0, 0.0, 0.0], lqr_a_max=1.0, v_max=1.0, s_switch=1e9,
        phi_switch_max_rad=np.pi, start=start, encoder=None, seed=0, duration_s=0.02,
        hold_s=0.01, track_history=True)


def test_moving_cart_start_sets_arm_and_reference_velocity(rig):
    """``start["cart_vel_mps"]`` (harness addition used for C1-type arrivals): the arm starts
    moving along world X at that speed and the cascade reference carries it."""
    v0 = 0.3
    h = _short(rig, {"phi_up_rad": 0.0, "thetadot": 0.0, "cart_vel_mps": v0})["history"]
    assert h[0]["target_x_vel"] == pytest.approx(v0, abs=2e-3)   # K=0, a_max 1: |u dt| <= 2e-3
    assert h[-1]["x_dev"] == pytest.approx(v0 * h[-1]["t"], rel=0.3)
    # key absent -> arm starts at rest (default path unchanged)
    h0 = _short(rig, {"phi_up_rad": 0.0, "thetadot": 0.0})["history"]
    assert abs(h0[-1]["x_dev"]) < 1e-4
