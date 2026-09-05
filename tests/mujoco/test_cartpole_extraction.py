"""Parity proof: ``controller_core/cartpole`` reproduces
``tools/diagnostics/pendulum_velpump_torque_hold.py::run_velpump_torque_hold``
bit-for-bit (or within ``atol=1e-6``).

This is Phase 5 of the ROS-reconstruction plan: the high-level flip-hold law
was extracted out of the MuJoCo-coupled diagnostic script into pure-numpy
classes (``VelocityEnergyPump``, ``CartpoleVelSourceCatch``,
``FlipHoldSupervisor``) that import no simulator at all -- see
``controller_core/cartpole/__init__.py``. This module is the ONLY thing that
proves the extraction changed nothing: it is not enough that the new classes
"look like" a faithful transcription (AGENTS.md 7's "VERIFY THE EFFECT, NOT
THE INVOCATION").

Two independent checks, both against the pump/joint_lqr cascade (the
source's own function/CLI default ``catch_mode``):

1. PER-STEP FORMULA PARITY. A harness drives ``VelocityEnergyPump`` and
   ``FlipHoldSupervisor`` from one ``MjData``, doing the MuJoCo sensing
   (``mj_jacSite``, quaternion read, ``static_gravity_torque``) and
   ``mj_step`` itself -- exactly what the source's own loop does, except the
   CONTROL LAW is computed by the extracted classes. At every step, the
   harness ALSO evaluates ``_oracle_pump``/``_oracle_joint_lqr`` below --
   literal, line-for-line transcriptions of the source's inline pump/
   joint_lqr math (copied from ``run_velpump_torque_hold``'s source, not
   from the new classes) -- from the SAME state, and diffs the extracted
   classes' ``qd_des``/``tau`` against the oracle's. This is the check that
   actually exercises "did the extraction preserve the arithmetic," as
   distinct from "does the whole system still work" (next).

2. WHOLE-TRAJECTORY PARITY. The unmodified ``run_velpump_torque_hold`` is
   run once with the identical model/pose/pump-params/LQR gain, and its
   headline numbers (switch time, phi at switch, final |phi|, qd_peak,
   flip_and_hold) are compared against the harness's own rollout of the
   SAME setup. Since both are deterministic MuJoCo rollouts driven by
   mathematically identical control laws, these should match near-exactly;
   this is the "the cascade as a whole still does the same thing" check.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

mujoco = pytest.importorskip("mujoco")

from controller_core.cartpole import (  # noqa: E402
    FlipHoldSupervisor,
    VelocityEnergyPump,
    wrap_pi,
)
from controller_core.kinematics_utils import orientation_error_vec_wxyz  # noqa: E402
from simulation.ur5e_pendulum_compose import (  # noqa: E402
    REALROD_PENDULUM_XML,
    compose_ur5e_pendulum_model,
    derive_pendulum_constants,
)
from tools.diagnostics.pendulum_balance_torque_lqr import (  # noqa: E402
    TORQUE_LIMIT_NM,
    linearize_and_design_lqr,
    static_gravity_torque,
)
from tools.diagnostics.pendulum_swingup_energy_shaping import (  # noqa: E402
    CONTROL_DT,
    RATE_HZ,
    measure_pivot_coupling,
    resolve_equilibria,
)
from tools.diagnostics.pendulum_velpump_torque_hold import (  # noqa: E402
    ARM_Q0,
    A_MAX,
    DEFAULT_PARAMS_JSON,
    DRIVE,
    KV,
    V_MAX,
    dpinv as source_dpinv,
    load_pump_params,
    run_velpump_torque_hold,
)

# Source's hardcoded hold-term constants (module-level in
# pendulum_velpump_torque_hold.py's run_velpump_torque_hold), copied here
# verbatim for the oracle -- FlipHoldSupervisor's own constructor defaults
# already match these, so the test does not need to pass them explicitly.
K_ORIENT_HOLD = 10.0
W_HOLD_MAX = 1.2
K_YZ_HOLD = 20.0
VYZ_HOLD_MAX = 0.8

S_SWITCH = 1.2
PHI_SWITCH_MAX_RAD = 0.40
THETADOT_SWITCH_MAX_RADPS = 1.0e9
HOLD_TOL_RAD = 0.35
R_WEIGHT = 100.0  # matches the CLI/AGENTS.md-validated default for this pose/asset

# Reduced from the CLI defaults (20.0 / 10.0 s) only to bound test runtime --
# the switch happens within the first few seconds and the hold dynamics that
# matter for parity (does it stay caught, does qd_peak match) are visible
# well inside 6 s of post-switch hold. AGENTS.md is explicit that sim-only
# wall-clock is not a constraint on RESEARCH runs; this is a CI-adjacent
# pytest, where keeping it under a couple of minutes still matters.
DURATION_S = 10.0
HOLD_S = 6.0


def _oracle_pump(
    *, a_slow, a_sharp, e_center, e_width, db_slow, db_sharp, e_target, e_ramp,
    k_pos, k_vel, t_seed, a_seed, sgn, omega, i_pivot, mgr, e_top,
    phi_sw, thetadot, x, x0, v_des, t,
    orient_err_now, ee_now, ee0, J6,
):
    """Literal transcription of run_velpump_torque_hold's pump branch
    (source lines ~300-328), independent of VelocityEnergyPump/
    FlipHoldSupervisor -- the oracle this test diffs the extracted classes
    against."""
    E = 0.5 * i_pivot * thetadot * thetadot + mgr * (1.0 - np.cos(phi_sw))
    e_frac = E / e_top
    if t < t_seed:
        a_cmd = a_seed * sgn
    else:
        blend = 0.5 * (1.0 + np.tanh((e_frac - e_center) / max(e_width, 1e-6)))
        amp = (a_slow + (a_sharp - a_slow) * blend) * float(
            np.clip((e_target - e_frac) / max(e_ramp, 1e-9), 0.0, 1.0))
        db = db_slow + (db_sharp - db_slow) * blend
        a_cmd = (amp * np.tanh((sgn * np.cos(phi_sw) * thetadot / max(omega, 1e-9)) / max(db, 1e-9))
                 - k_pos * (x - x0) - k_vel * v_des)
    a_cmd = float(np.clip(a_cmd, -A_MAX, A_MAX))
    v_des_next = float(np.clip(v_des + a_cmd * CONTROL_DT, -V_MAX, V_MAX))

    w_hold = -K_ORIENT_HOLD * orient_err_now
    w_norm = float(np.linalg.norm(w_hold))
    if w_norm > W_HOLD_MAX:
        w_hold = w_hold * (W_HOLD_MAX / w_norm)
    v_lin = v_des_next * DRIVE
    v_lin[1] += float(np.clip(-K_YZ_HOLD * (ee_now[1] - ee0[1]), -VYZ_HOLD_MAX, VYZ_HOLD_MAX))
    v_lin[2] += float(np.clip(-K_YZ_HOLD * (ee_now[2] - ee0[2]), -VYZ_HOLD_MAX, VYZ_HOLD_MAX))
    qd_des = source_dpinv(J6) @ np.concatenate([v_lin, w_hold])
    return a_cmd, v_des_next, qd_des


def _oracle_joint_lqr(*, K, q_eq, pend_qpos_adr, q_full, qvel_full, phi_up, model):
    """Literal transcription of run_velpump_torque_hold's joint_lqr branch
    (source lines ~358-366)."""
    dq = q_full.copy()
    dq[pend_qpos_adr] = phi_up
    dq[:6] = q_full[:6] - q_eq[:6]
    dqd = qvel_full.copy()
    state_vec = np.concatenate([dq, dqd])
    tau_extra = -K @ state_vec
    tau_gravity = static_gravity_torque(model, q_full)[:6]
    tau_raw = tau_extra + tau_gravity
    tau = np.clip(tau_raw, -TORQUE_LIMIT_NM, TORQUE_LIMIT_NM)
    return tau


def _run_harness(
    model, *, pump_params, K, q_eq, hanging_angle, inverted_angle, omega,
    mgr, i_pivot, e_top, c0, arm_q, duration_s, hold_s,
):
    """Drives the EXTRACTED classes from one MjData, doing MuJoCo sensing
    and mj_step here (mirroring run_velpump_torque_hold's own loop
    structure), and cross-checks every step's control-law output against
    the literal-transcription oracles above."""
    data = mujoco.MjData(model)
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in [
        "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
        "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
    ]]
    pend_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "/pendulum_hinge")
    pend_qpos_adr = int(model.jnt_qposadr[pend_jid])
    pend_dof_adr = int(model.jnt_dofadr[pend_jid])
    del joint_ids  # not needed by this harness (no ImpedanceSafetyMonitor/build_mujoco_state here)

    data.qpos[:6] = arm_q
    data.qpos[pend_qpos_adr] = hanging_angle
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    x0 = float(data.site_xpos[site_id] @ DRIVE)
    ee0 = np.asarray(data.site_xpos[site_id], dtype=np.float64).copy()

    sgn = float(np.sign(c0))
    pump = VelocityEnergyPump(
        **pump_params, i_pivot=i_pivot, mgr=mgr, e_top=e_top, omega=omega,
        sgn=sgn, a_max=A_MAX, v_max=V_MAX, dt=CONTROL_DT,
    )
    supervisor = FlipHoldSupervisor(
        pump,
        hanging_angle=hanging_angle, inverted_angle=inverted_angle, omega=omega,
        drive_axis=DRIVE, s_switch=S_SWITCH, phi_switch_max_rad=PHI_SWITCH_MAX_RAD,
        thetadot_switch_max_radps=THETADOT_SWITCH_MAX_RADPS,
        catch_mode="joint_lqr", joint_lqr_K=K, joint_lqr_q_eq=q_eq,
        joint_lqr_pend_dof_index=pend_qpos_adr, joint_lqr_torque_limit_nm=TORQUE_LIMIT_NM,
    )

    n_steps = int(duration_s * RATE_HZ)
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    ref_quat_hold = None
    max_qd_des_diff = 0.0
    max_tau_diff = 0.0
    qd_peak = 0.0
    max_abs_phi_after_switch = 0.0
    hold_steps = 0
    steps_done = 0

    for step in range(n_steps):
        t = step * CONTROL_DT
        theta = float(data.qpos[pend_qpos_adr])
        thetadot = float(data.qvel[pend_dof_adr])
        phi_sw = wrap_pi(theta - hanging_angle)
        phi_up = wrap_pi(theta - inverted_angle)
        s_unstable = thetadot + omega * phi_up

        mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
        J6 = np.vstack([jacp[:, :6], jacr[:, :6]])

        cur_quat = np.zeros(4)
        mujoco.mju_mat2Quat(cur_quat, np.asarray(data.site_xmat[site_id]).ravel())
        if ref_quat_hold is None:
            ref_quat_hold = cur_quat.copy()
        orient_err_now = orientation_error_vec_wxyz(ref_quat_hold, cur_quat)

        x_cart = float(data.site_xpos[site_id] @ DRIVE)
        ee_now = np.asarray(data.site_xpos[site_id], dtype=np.float64).copy()
        q_full = data.qpos.copy()
        qvel_full = data.qvel.copy()

        # Which branch will run THIS step -- recompute the identical gate
        # condition the supervisor itself evaluates, so the oracle branches
        # on the same thing (both are literal transcriptions of the same
        # source condition, so they necessarily agree; asserted below too).
        will_switch_now = (
            supervisor.phase == "pump"
            and abs(phi_up) <= PHI_SWITCH_MAX_RAD
            and abs(s_unstable) <= S_SWITCH
            and abs(thetadot) <= THETADOT_SWITCH_MAX_RADPS
        )
        oracle_phase = "lqr" if (supervisor.phase == "lqr" or will_switch_now) else "pump"
        v_des_before = supervisor.v_des  # captured BEFORE step() mutates it -- the oracle's input

        result = supervisor.step(
            theta=theta, thetadot=thetadot, x_cart=x_cart, x0=x0,
            ee_pos=ee_now, ee0=ee0, orient_err_vec=orient_err_now, J6=J6, t=t,
            q_full=q_full, qvel_full=qvel_full,
            tau_gravity=static_gravity_torque(model, q_full)[:6],
        )
        assert result["phase"] == oracle_phase, (
            f"step {step}: extracted phase {result['phase']!r} != oracle phase {oracle_phase!r}"
        )

        if oracle_phase == "pump":
            _, _, oracle_qd_des = _oracle_pump(
                **pump_params, sgn=sgn, omega=omega, i_pivot=i_pivot, mgr=mgr, e_top=e_top,
                phi_sw=phi_sw, thetadot=thetadot, x=x_cart, x0=x0,
                v_des=v_des_before, t=t,
                orient_err_now=orient_err_now, ee_now=ee_now, ee0=ee0, J6=J6,
            )
            diff = float(np.max(np.abs(result["qd_des"] - oracle_qd_des)))
            max_qd_des_diff = max(max_qd_des_diff, diff)
            qd_des = result["qd_des"]
            tau = KV * (qd_des - data.qvel[:6]) + data.qfrc_bias[:6]
            tau = np.clip(tau, -TORQUE_LIMIT_NM, TORQUE_LIMIT_NM)
        else:
            oracle_tau = _oracle_joint_lqr(
                K=K, q_eq=q_eq, pend_qpos_adr=pend_qpos_adr,
                q_full=q_full, qvel_full=qvel_full, phi_up=phi_up, model=model,
            )
            diff = float(np.max(np.abs(result["tau"] - oracle_tau)))
            max_tau_diff = max(max_tau_diff, diff)
            tau = result["tau"]

        data.ctrl[:6] = np.asarray(tau, dtype=np.float64).reshape(6)
        mujoco.mj_step(model, data)
        steps_done += 1
        qd_peak = max(qd_peak, float(np.max(np.abs(data.qvel[:6]))))

        if result["phase"] == "lqr":
            phi_now = wrap_pi(float(data.qpos[pend_qpos_adr]) - inverted_angle)
            max_abs_phi_after_switch = max(max_abs_phi_after_switch, abs(phi_now))
            hold_steps += 1
            if hold_steps >= int(hold_s * RATE_HZ):
                break

    final_abs_phi = abs(wrap_pi(float(data.qpos[pend_qpos_adr]) - inverted_angle))
    switched = supervisor.switch_info is not None
    entry_abs_phi = abs(supervisor.switch_info["phi_from_inverted_rad"]) if switched else 0.0
    bounded = max_abs_phi_after_switch <= max(HOLD_TOL_RAD, entry_abs_phi) + 1e-9
    converged = final_abs_phi <= HOLD_TOL_RAD
    held = bool(switched and hold_steps >= int(hold_s * RATE_HZ) and bounded and converged)

    return {
        "switched": switched,
        "switch_info": supervisor.switch_info,
        "final_abs_phi_rad": final_abs_phi,
        "flip_and_hold": bool(held),
        "qd_peak_radps": qd_peak,
        "max_abs_phi_after_switch_rad": max_abs_phi_after_switch,
        "max_qd_des_diff": max_qd_des_diff,
        "max_tau_diff": max_tau_diff,
        "steps_completed": steps_done,
        "hold_steps": hold_steps,
    }


@pytest.fixture(scope="module")
def _scenario():
    """Everything shared by both the reference run and the harness:
    compiled model, equilibria, pendulum constants, DE-tuned pump params,
    and the joint-space torque-LQR gain -- built exactly the way
    pendulum_velpump_torque_hold.py's own main() builds them, at
    R_WEIGHT=100.0 (the AGENTS.md-validated default for this pose/asset)."""
    model = compose_ur5e_pendulum_model(pendulum_xml=str(REALROD_PENDULUM_XML))
    arm_q = np.asarray(ARM_Q0, dtype=np.float64).reshape(6)
    hanging_angle, inverted_angle = resolve_equilibria(model, arm_q)
    constants = derive_pendulum_constants(model, arm_q)
    c0 = float(measure_pivot_coupling(model, arm_q, hanging_angle, DRIVE))
    pump_params = load_pump_params(DEFAULT_PARAMS_JSON)
    K, q_eq, diag = linearize_and_design_lqr(
        model, inverted_angle, arm_q=arm_q, r_weight=R_WEIGHT,
        zero_hinge_frictionloss_for_linearization=True,
    )
    n_unstable = int(np.sum(np.abs(diag["eigvals_discrete"]) >= 1.0))
    assert n_unstable == 0, "LQR design must be stabilizing for this test to be meaningful"
    return {
        "model": model, "arm_q": arm_q,
        "hanging_angle": hanging_angle, "inverted_angle": inverted_angle,
        "constants": constants, "c0": c0, "pump_params": pump_params,
        "K": K, "q_eq": q_eq,
    }


def test_cartpole_extraction_matches_source(_scenario):
    s = _scenario
    model = s["model"]

    t0 = time.monotonic()
    harness_out = _run_harness(
        model,
        pump_params=s["pump_params"], K=s["K"], q_eq=s["q_eq"],
        hanging_angle=s["hanging_angle"], inverted_angle=s["inverted_angle"],
        omega=float(s["constants"].omega_natural_radps),
        mgr=float(s["constants"].mgr_nm), i_pivot=float(s["constants"].i_pivot_kgm2),
        e_top=float(s["constants"].e_top_j), c0=s["c0"], arm_q=s["arm_q"],
        duration_s=DURATION_S, hold_s=HOLD_S,
    )
    t1 = time.monotonic()

    # -- Check 1: per-step formula parity (the actual extraction proof) --
    # "ideally bit-for-bit" -- report what was actually measured rather than
    # assume it. Both the extracted classes and the oracle are float64 numpy
    # evaluating the identical sequence of operations from the identical
    # inputs, so exact (or near machine-epsilon) agreement is expected; the
    # required bound per the task is atol<=1e-6.
    assert harness_out["max_qd_des_diff"] <= 1.0e-6, (
        f"per-step qd_des diff {harness_out['max_qd_des_diff']!r} exceeds 1e-6 -- "
        "the pump-branch extraction changed the arithmetic"
    )
    assert harness_out["max_tau_diff"] <= 1.0e-6, (
        f"per-step joint_lqr tau diff {harness_out['max_tau_diff']!r} exceeds 1e-6 -- "
        "the joint_lqr-branch extraction changed the arithmetic"
    )

    # A run that never switches, or never enters the hold, proves nothing
    # about catch/hold parity -- fail loudly rather than silently pass on a
    # degenerate rollout.
    assert harness_out["switched"], "harness rollout never reached the switch gate"
    assert harness_out["hold_steps"] >= int(HOLD_S * RATE_HZ), (
        "harness rollout did not complete the requested hold duration"
    )

    # -- Check 2: whole-trajectory parity against the actual unmodified
    # source function, run once here with the identical setup. --
    out_ref = run_velpump_torque_hold(
        model,
        pump_params=s["pump_params"], K=s["K"], q_eq=s["q_eq"],
        hanging_angle=s["hanging_angle"], inverted_angle=s["inverted_angle"],
        omega=float(s["constants"].omega_natural_radps),
        mgr=float(s["constants"].mgr_nm), i_pivot=float(s["constants"].i_pivot_kgm2),
        e_top=float(s["constants"].e_top_j), coupling_c0=s["c0"], arm_q=s["arm_q"],
        duration_s=DURATION_S, hold_s=HOLD_S,
        s_switch=S_SWITCH, phi_switch_max_rad=PHI_SWITCH_MAX_RAD,
        thetadot_switch_max_radps=THETADOT_SWITCH_MAX_RADPS,
        hold_tol_rad=HOLD_TOL_RAD,
        enforce_contact_guard=False,  # the harness above doesn't check this either -- see module docstring
        catch_mode="joint_lqr",
    )
    t2 = time.monotonic()

    assert out_ref["guard_fired"] is False, (
        f"reference run tripped a guard ({out_ref['guard_reason']}) -- not a valid "
        "parity baseline; the harness comparison below assumes a clean reference run"
    )
    assert out_ref["switched"], "reference run never reached the switch gate"

    switch_dt = abs(harness_out["switch_info"]["t_s"] - out_ref["switch"]["t_s"])
    switch_phi_diff = abs(
        harness_out["switch_info"]["phi_from_inverted_rad"]
        - out_ref["switch"]["phi_from_inverted_rad"]
    )
    final_phi_diff = abs(harness_out["final_abs_phi_rad"] - out_ref["final_abs_phi_rad"])
    qd_peak_diff = abs(harness_out["qd_peak_radps"] - out_ref["qd_peak_radps"])

    print(
        "\n=== cartpole extraction parity ===\n"
        f"  harness build+run time   = {t1 - t0:.2f} s\n"
        f"  reference run time       = {t2 - t1:.2f} s\n"
        f"  max |qd_des diff| (pump) = {harness_out['max_qd_des_diff']:.3e} rad/s\n"
        f"  max |tau diff| (lqr)     = {harness_out['max_tau_diff']:.3e} N*m\n"
        f"  switch time  : harness={harness_out['switch_info']['t_s']:.4f}s  "
        f"ref={out_ref['switch']['t_s']:.4f}s  diff={switch_dt:.3e}s\n"
        f"  phi@switch   : harness={harness_out['switch_info']['phi_from_inverted_rad']:+.6f}  "
        f"ref={out_ref['switch']['phi_from_inverted_rad']:+.6f}  diff={switch_phi_diff:.3e} rad\n"
        f"  final |phi|  : harness={harness_out['final_abs_phi_rad']:.6f}  "
        f"ref={out_ref['final_abs_phi_rad']:.6f}  diff={final_phi_diff:.3e} rad\n"
        f"  qd_peak      : harness={harness_out['qd_peak_radps']:.6f}  "
        f"ref={out_ref['qd_peak_radps']:.6f}  diff={qd_peak_diff:.3e} rad/s\n"
        f"  flip_and_hold: harness={harness_out['flip_and_hold']}  ref={out_ref['held']}\n"
    )

    # Same deterministic physics + mathematically identical control law ->
    # expect near machine-precision agreement on the switch step itself.
    # A loose-but-real bound: within one control step in time, and a tight
    # absolute bound on the state at that step.
    assert switch_dt <= CONTROL_DT + 1.0e-9, f"switch time diverged by {switch_dt}s"
    assert switch_phi_diff <= 1.0e-6, f"phi at switch diverged by {switch_phi_diff} rad"
    assert final_phi_diff <= 1.0e-3, f"final |phi| diverged by {final_phi_diff} rad"
    assert qd_peak_diff <= 1.0e-3, f"qd_peak diverged by {qd_peak_diff} rad/s"
    assert harness_out["flip_and_hold"] == bool(out_ref["held"]), (
        "harness and reference disagree on flip_and_hold"
    )
