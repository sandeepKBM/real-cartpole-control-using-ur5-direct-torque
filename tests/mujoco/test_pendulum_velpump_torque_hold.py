"""Velocity-pump -> torque-LQR end-to-end flip -> catch -> hold.

Mirrors tests/mujoco/test_pendulum_flip_catch_hold.py's structure and
reasoning (see that file's own docstring for why these are `mujoco`-marked
rather than pure-numpy unit tests: the thing under test is the closed loop
itself). Ordered by what breaks worst if wrong:

  1. The cascade actually switches and holds, with EVERY guard live --
     including the arm/floor collision guard added specifically because the
     ORIGINAL (non-safety-tuned) pump params drove wrist_2_link into the
     floor for real. This is the headline result.
  2. K=0 falls over -- the mandatory counterfactual. This repo has
     previously retracted a "hold" result that turned out to be passive
     hinge friction, not control.
  3. The switch lands inside the measured |s|<=1.2 capture band, with phi
     and thetadot of opposite sign (moving TOWARD vertical, not through it).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

mujoco = pytest.importorskip("mujoco")

from simulation.ur5e_pendulum_compose import (  # noqa: E402
    REALROD_PENDULUM_XML,
    compose_ur5e_pendulum_model,
    derive_pendulum_constants,
)
from controller_core.safety import ImpedanceSafetyConfig  # noqa: E402
from tools.diagnostics.pendulum_swingup_energy_shaping import (  # noqa: E402
    measure_pivot_coupling, resolve_equilibria,
)
from tools.diagnostics.pendulum_balance_torque_lqr import linearize_and_design_lqr  # noqa: E402
from tools.diagnostics.pendulum_velpump_torque_hold import (  # noqa: E402
    ARM_Q0,
    DEFAULT_PARAMS_JSON,
    DRIVE,
    load_pump_params,
    run_velpump_torque_hold,
)

# Shortened hold for test speed -- the production default is 10.0 s; this
# only needs to be long enough that a genuine limit cycle or slow divergence
# would show up before the test times out.
HOLD_S = 3.0
SAFETY_CFG = ImpedanceSafetyConfig(
    max_abs_y_drift_m=0.16, max_abs_z_drift_m=0.16, max_abs_orthogonal_drift_m=0.16,
    max_orientation_error_rad=0.35, max_joint_velocity_radps=3.0,
)


@pytest.fixture(scope="module")
def rig():
    model = compose_ur5e_pendulum_model(pendulum_xml=str(REALROD_PENDULUM_XML))
    arm_q = np.asarray(ARM_Q0, dtype=np.float64)
    hanging, inverted = resolve_equilibria(model, arm_q)
    constants = derive_pendulum_constants(model, arm_q)
    c0 = float(measure_pivot_coupling(model, arm_q, hanging, DRIVE))
    K, q_eq, diag = linearize_and_design_lqr(
        model, inverted, arm_q=arm_q, r_weight=100.0,
        zero_hinge_frictionloss_for_linearization=True,
    )
    assert np.max(np.abs(diag["eigvals_discrete"])) < 1.0, "LQR design must be closed-loop stable"
    return {
        "model": model, "hanging_angle": hanging, "inverted_angle": inverted,
        "constants": constants, "coupling_c0": c0, "K": K, "q_eq": q_eq,
        "pump_params": load_pump_params(DEFAULT_PARAMS_JSON),
    }


def _run(rig, *, K, hold_s=HOLD_S, enforce_contact_guard=True, track_history=False):
    c = rig["constants"]
    return run_velpump_torque_hold(
        rig["model"],
        pump_params=rig["pump_params"],
        K=np.asarray(K, dtype=np.float64), q_eq=rig["q_eq"],
        hanging_angle=rig["hanging_angle"], inverted_angle=rig["inverted_angle"],
        omega=float(c.omega_natural_radps), mgr=float(c.mgr_nm),
        i_pivot=float(c.i_pivot_kgm2), e_top=float(c.e_top_j),
        coupling_c0=rig["coupling_c0"], arm_q=ARM_Q0,
        duration_s=12.0 + hold_s, hold_s=hold_s,
        safety_cfg=SAFETY_CFG, enforce_contact_guard=enforce_contact_guard,
        track_history=track_history,
    )


@pytest.fixture(scope="module")
def held(rig):
    return _run(rig, K=rig["K"], track_history=True)


# ============ 1. THE HEADLINE: FLIP AND HOLD, EVERY GUARD LIVE ===========

@pytest.mark.slow
def test_flips_and_holds_with_all_guards_live(held):
    assert held["switched"], "pump never reached the capture band"
    assert not held["guard_fired"], f"guard tripped: {held['guard_reason']}"
    assert held["flip_and_hold"], held


@pytest.mark.slow
def test_settles_close_to_vertical(held):
    """Not merely 'did not fall' -- it converges."""
    assert held["final_abs_phi_rad"] < np.radians(15.0), held["final_abs_phi_deg"]


@pytest.mark.slow
def test_no_real_arm_floor_contact(held):
    """The reason the arm/floor collision guard exists: the ORIGINAL
    (non-safety-tuned) pump params drove wrist_2_link into the floor for
    real for ~3s of every run at this pose. This must be zero for the
    default (safety-tuned) pump params."""
    assert held["arm_contact_steps"] == 0, held["guard_reason"]


@pytest.mark.slow
def test_pole_clears_the_floor(held):
    """Pendulum geoms are contype=0/conaffinity=0 -- penetration produces no
    contact, no warning, no error. Only visible by tracking the tip site's
    world z explicitly."""
    assert held["tip_hit_floor"] is False
    assert held["min_tip_z_m"] > 0.0


@pytest.mark.slow
def test_does_not_chase_a_singularity(held):
    assert held["max_cond_j"] < 50.0, held["max_cond_j"]


# ============ 2. THE COUNTERFACTUAL: K=0 MUST FALL =======================

@pytest.mark.slow
def test_zero_gain_falls_over(rig):
    """If this ever passes, the 'hold' above is passive friction, not
    control -- this repo has retracted exactly that result before."""
    out = _run(rig, K=np.zeros((6, 14)))
    assert out["switched"], "counterfactual must reach the same switch point"
    assert not out["flip_and_hold"]
    assert out["max_abs_phi_after_switch_rad"] > np.radians(60.0), out


# ============ 3. THE SEAM: CAPTURE BAND, NO TELEPORT =====================

@pytest.mark.slow
def test_switch_lands_inside_the_measured_capture_band(held):
    sw = held["switch"]
    assert abs(sw["unstable_mode_s"]) <= 1.2 + 1e-9
    assert abs(sw["phi_from_inverted_rad"]) <= 0.40 + 1e-9
    # phi and thetadot of opposite sign -- moving TOWARD vertical, per the
    # measured anti-diagonal capture band (AGENTS.md 0).
    assert sw["phi_from_inverted_rad"] * sw["thetadot_radps"] < 0.0


# ============ 4. PERTURBED START: initial_pendulum_offset/vel kwargs ======

@pytest.mark.slow
def test_perturbed_start_still_flips_and_holds(rig):
    """The offset/vel kwargs are new surface area (added after the original
    8-test suite landed) and had zero coverage -- exercise them directly
    rather than trusting that the zero-default path generalizes. A modest
    initial pendulum offset (+8 deg off hanging) must not by itself defeat
    the pump/switch/hold cascade."""
    c = rig["constants"]
    out = run_velpump_torque_hold(
        rig["model"], pump_params=rig["pump_params"],
        K=rig["K"], q_eq=rig["q_eq"],
        hanging_angle=rig["hanging_angle"], inverted_angle=rig["inverted_angle"],
        omega=float(c.omega_natural_radps), mgr=float(c.mgr_nm),
        i_pivot=float(c.i_pivot_kgm2), e_top=float(c.e_top_j),
        coupling_c0=rig["coupling_c0"], arm_q=ARM_Q0,
        duration_s=12.0 + HOLD_S, hold_s=HOLD_S,
        safety_cfg=SAFETY_CFG, enforce_contact_guard=True,
        initial_pendulum_offset_rad=np.radians(8.0),
    )
    assert out["switched"], "perturbed-start pump never reached the capture band"
    assert not out["guard_fired"], f"guard tripped: {out['guard_reason']}"
    assert out["flip_and_hold"], out


@pytest.mark.slow
def test_original_unsafe_params_are_caught_by_a_guard(rig):
    """Regression test for the guard mechanism itself: the ORIGINAL DE-tuned
    params (saved for provenance, not the default) are genuinely unsafe and
    MUST be caught by a live guard -- not silently tracked.

    NOTE on the failure MODE: as originally found, these params drove
    wrist_2_link into the floor plane, so this test used to assert a *contact*
    guard trip. The pump loop now holds off-drive Y/Z position (and tool
    orientation) with velocity feedback -- the fix that lets the SAFE params
    flip-and-hold -- and that same hold removes the Z-sag, so the original
    over-pumping params no longer reach the floor. They still over-pump (arrive
    at the top too fast) and are now caught at the LQR handoff by the
    |qd| > 3.0 rad/s guard instead. Either way the point stands: unsafe params
    do not slip through. Assert a guard fires; accept either real reason."""
    from tools.diagnostics.pendulum_velpump_torque_hold import DEFAULT_PARAMS_JSON as SAFE_JSON
    unsafe_json = SAFE_JSON.parent / "pendulum_velpump_best_params.json"
    if not unsafe_json.exists() or unsafe_json.resolve() == SAFE_JSON.resolve():
        pytest.skip("original unsafe params file not present/distinct")
    unsafe_params = load_pump_params(unsafe_json)
    c = rig["constants"]
    out = run_velpump_torque_hold(
        rig["model"], pump_params=unsafe_params,
        K=rig["K"], q_eq=rig["q_eq"],
        hanging_angle=rig["hanging_angle"], inverted_angle=rig["inverted_angle"],
        omega=float(c.omega_natural_radps), mgr=float(c.mgr_nm),
        i_pivot=float(c.i_pivot_kgm2), e_top=float(c.e_top_j),
        coupling_c0=rig["coupling_c0"], arm_q=ARM_Q0,
        duration_s=8.0, hold_s=HOLD_S,
        safety_cfg=SAFETY_CFG, enforce_contact_guard=True,
    )
    assert out["guard_fired"] is True
    assert not out["flip_and_hold"]
    reason = out["guard_reason"] or ""
    assert ("contact" in reason) or ("qd" in reason), reason
