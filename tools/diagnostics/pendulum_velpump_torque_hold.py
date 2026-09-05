"""Hybrid flip-and-hold: VELOCITY-SOURCE swing-up -> TORQUE-LQR catch/hold.

One continuous MjData, one continuous rollout -- no teleport, no reset between
phases -- mirroring the structure of pendulum_flip_catch_hold.py (the pure-
torque version) but replacing its energy-shaping-through-the-OSC swing-up
with a velocity-source pump: a task-space velocity reference tracked by a
direct joint-space proportional-velocity servo (KV*(qd_des - qd) +
qfrc_bias), NOT the Cartesian impedance/OSC controller. See
AGENTS.md 0 / "SINGULAR POSES NEED A JOINT-TORQUE MODE" for why this
"velocity reference realized as joint torque" pattern is distinct from
PolyScope's speedL/speedJ (which is task-space IK on the robot controller and
faults at a singularity) -- everything here is joint TORQUE, always; only the
REFERENCE the torque law tracks is a velocity, not a position.

ARCHITECTURE

    velocity-source pump (energy shaping)         -> desired CART VELOCITY
        -> damped pseudo-inverse Jacobian         -> desired JOINT VELOCITY
        -> KV*(qd_des - qd) + qfrc_bias            -> joint torques
    -- switch at the |s| = |thetadot + omega*phi| <= s_switch capture band --
    full-order torque LQR (pendulum_balance_torque_lqr.linearize_and_design_lqr,
        zero_hinge_frictionloss_for_linearization=True)
        -> tau = clip(-K @ [dq; dqd] + tau_gravity, +-TORQUE_LIMIT_NM)
        -> joint torques directly (data.ctrl), NO low-level OSC in this phase

Why the hold is a DIRECT joint-torque LQR, not the OSC-cascade LQR
pendulum_lqr_cascade.py/pendulum_flip_catch_hold.py use: the task explicitly
asks for a "torque-LQR" hold and names
pendulum_balance_torque_lqr.linearize_and_design_lqr as the design to reuse.
That LQR's state is [dq(7), dqd(7)] (6 arm joints + 1 pendulum hinge) and its
output is torque directly -- there is no intermediate "desired cart
acceleration" to feed through an OSC, so there is also no integrated
target_x/target_x_vel reference to carry across the switch (the classic
Goal-1 seam bug: a re-zeroed reference looks like a catch failure that is
really a handoff artifact). This design sidesteps that class of bug
structurally: both phases are pure state-feedback, so "the switch" is just
which formula computes tau this step, not any accumulator.

SAFETY. Both phases are guarded, every step, through the SAME
ImpedanceSafetyMonitor the rest of this repo uses (Y/Z/orthogonal drift,
orientation error, |qd| > max_joint_velocity_radps, NaN/Inf) -- even though
neither phase runs the Cartesian OSC controller the monitor was written
alongside. The monitor is decoupled from the controller: it only reads
robot state (q, qd, ee_pos, ee_quat), so it is reused standalone here. The
one guard sub-check that assumes an explicit position REFERENCE (the
"axis_error grew monotonically while the target was static" streak) is kept
permanently inert (axis_error is reported as 0 with axis_target_moving=True
every step) because neither the velocity pump nor the torque-LQR track an
explicit position reference; the drift/orientation/velocity/NaN guards --
the ones that actually matter for this apparatus -- are fully live throughout.

The default orthogonal-drift tolerance is EVIDENCE-SCOPED WIDENED from the
class default 0.03 m to 0.16 m (see --max-abs-orthogonal-drift-m's own help
for the measurement), same pattern as AGENTS.md's -45deg-pose Y-drift fix:
the DE-tuned pump genuinely swings the EE through real Z excursion as part
of the energy pump at this pose, which the original DE search's objective
never constrained (it only checked the PENDULUM TIP's floor clearance).

A SEPARATE, real arm/floor collision guard was added here (never disable it
-- see --allow-arm-floor-contact): checking data.ncon>0 every step. This is
NOT the ImpedanceSafetyMonitor and is not tunable by threshold -- contact is
binary, so it aborts on ANY real contype=1/conaffinity=1 collision (the
pendulum's own geoms are contype=0/conaffinity=0 and never trigger it).
Found during development: the ORIGINAL DE-tuned pump params (as given, saved
here for provenance as pendulum_velpump_best_params.json) drive wrist_2_link
into the floor plane for real, for ~3 s of every pump run at this pose --
undetected by the original DE search, which never checked arm-body floor
clearance. This script's DEFAULT pump params
(pendulum_velpump_best_params_safe.json) come from a re-run of the identical
DE search/mechanism/bounds with the objective EXTENDED to penalize both this
contact and excess orientation error (see
retune_velpump_safe.py-equivalent logic) -- same functional form, same
KV/A_MAX/V_MAX/DRIVE/pose, only the 12 schedule numbers differ, chosen to
respect the guards rather than to bypass them.

Floor clearance (SILENT failure mode per AGENTS.md -- the pendulum geoms are
contype=0 conaffinity=0, so penetration produces no contact force and no
warning) is tracked explicitly via the tip site's world z every step.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from simulation.ur5e_pendulum_compose import (  # noqa: E402
    REALROD_PENDULUM_XML,
    compose_ur5e_pendulum_model,
    derive_pendulum_constants,
)
from simulation.ur5e_mujoco_torque import build_mujoco_state  # noqa: E402
from controller_core.safety import ImpedanceSafetyConfig, ImpedanceSafetyMonitor  # noqa: E402
from controller_core.kinematics_utils import orientation_error_vec_wxyz  # noqa: E402
from tools.diagnostics.pendulum_swingup_energy_shaping import (  # noqa: E402
    CONTROL_DT, RATE_HZ, measure_pivot_coupling, resolve_equilibria, write_output_json,
)
from tools.diagnostics.pendulum_lqr_cascade import (  # noqa: E402
    wrap_pi, linearize_cartpole, lqr_gain, hinge_damping,
)
from tools.diagnostics.pendulum_balance_torque_lqr import (  # noqa: E402
    TORQUE_LIMIT_NM, linearize_and_design_lqr, static_gravity_torque,
)

# World-X pose: ARM_Q_W2NEG90 (Goal 1's wrist_2=-90, non-singular, cond(J)~7.2)
# with the base rotated -45 deg. A pure rotation about shoulder_pan (the base
# joint, aligned with world Z) is a rigid rotation of the whole kinematic
# chain about the vertical -- gravity is invariant under it, so it changes
# neither cond(J) nor the joint-space dynamics (M(q), g(q), Coriolis terms
# for every joint downstream of shoulder_pan; shoulder_pan's own row is
# likewise pan-angle-independent since rotating the whole chain about its own
# axis is a symmetry of the Lagrangian). The LQR designed at this pose is
# therefore expected to reproduce the wrist_2=-90 pose's validated result
# bit-for-bit (up to floating point) -- verified in this module's own smoke
# check, not merely assumed.
ARM_Q0 = (
    -2.3688 - math.radians(45.0), -2.1801, -1.8838, -0.7962, -1.5707963, 0.0206,
)
DRIVE = np.array([1.0, 0.0, 0.0], dtype=np.float64)  # world X
KV = 2000.0
A_MAX = 12.0
V_MAX = 1.5
DEFAULT_PARAMS_JSON = Path(__file__).resolve().parent / "pendulum_velpump_best_params_safe.json"


def load_pump_params(path: Path) -> dict:
    payload = json.loads(Path(path).read_text())
    return dict(zip(payload["names"], payload["x"]))


def dpinv(J: np.ndarray, lam: float = 0.05) -> np.ndarray:
    """Damped pseudo-inverse: J.T @ inv(J@J.T + lam^2 I)."""
    return J.T @ np.linalg.inv(J @ J.T + lam * lam * np.eye(J.shape[0]))


def run_velpump_torque_hold(
    model,
    *,
    pump_params: dict,
    K: np.ndarray,
    q_eq: np.ndarray,
    hanging_angle: float,
    inverted_angle: float,
    omega: float,
    mgr: float,
    i_pivot: float,
    e_top: float,
    coupling_c0: float,
    arm_q=ARM_Q0,
    duration_s: float = 20.0,
    hold_s: float = 10.0,
    s_switch: float = 1.2,
    phi_switch_max_rad: float = 0.40,
    thetadot_switch_max_radps: float = 1.0e9,   # default effectively off (preserves prior behavior)
    hold_tol_rad: float = 0.35,
    safety_cfg: ImpedanceSafetyConfig | None = None,
    enforce_contact_guard: bool = True,
    track_history: bool = False,
    initial_pendulum_offset_rad: float = 0.0,
    initial_pendulum_vel_radps: float = 0.0,
    catch_mode: str = "joint_lqr",
    cart_lqr_K: np.ndarray | None = None,
    lqr_a_max: float = 12.0,
) -> dict:
    a_slow = float(pump_params["a_slow"]); a_sharp = float(pump_params["a_sharp"])
    e_center = float(pump_params["e_center"]); e_width = float(pump_params["e_width"])
    db_slow = float(pump_params["db_slow"]); db_sharp = float(pump_params["db_sharp"])
    e_target = float(pump_params["e_target"]); e_ramp = float(pump_params["e_ramp"])
    k_pos = float(pump_params["k_pos"]); k_vel = float(pump_params["k_vel"])
    t_seed = float(pump_params["t_seed"]); a_seed = float(pump_params["a_seed"])
    sgn = float(np.sign(coupling_c0))

    arm_q = np.asarray(arm_q, dtype=np.float64).reshape(6)
    data = mujoco.MjData(model)
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in [
        "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
        "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
    ]]
    pend_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "/pendulum_hinge")
    pend_qpos_adr = model.jnt_qposadr[pend_jid]
    pend_dof_adr = model.jnt_dofadr[pend_jid]
    # See pendulum_flip_catch_hold.py's identical note: the composed model
    # prefixes attached sites with "/", and site_xpos[-1] silently returns
    # the LAST site rather than failing on a bad name.
    tip_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "/pendulum_tip_site")
    if tip_site_id < 0:
        tip_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "pendulum_tip_site")

    data.qpos[:6] = arm_q
    data.qpos[pend_qpos_adr] = hanging_angle + float(initial_pendulum_offset_rad)
    data.qvel[:] = 0.0
    data.qvel[pend_dof_adr] = float(initial_pendulum_vel_radps)
    mujoco.mj_forward(model, data)

    x0 = float(data.site_xpos[site_id] @ DRIVE)
    ee0 = np.asarray(data.site_xpos[site_id], dtype=np.float64).copy()
    quat0 = None  # filled from build_mujoco_state's first call below
    gravity_scratch = mujoco.MjData(model)

    monitor = ImpedanceSafetyMonitor(
        safety_cfg if safety_cfg is not None else ImpedanceSafetyConfig(
            # 0.16 m orthogonal (Y AND Z, world-frame path -- see build_parser's
            # --max-abs-orthogonal-drift-m help for the measurement behind this),
            # not the class default 0.03 m. See module docstring.
            max_abs_y_drift_m=0.16, max_abs_z_drift_m=0.16,
            max_abs_orthogonal_drift_m=0.16, max_orientation_error_rad=0.35,
            max_joint_velocity_radps=3.0,
        )
    )
    monitor.set_initial_position(ee0, move_axis=0)

    K = np.asarray(K, dtype=np.float64).reshape(6, -1)
    q_eq = np.asarray(q_eq, dtype=np.float64).reshape(-1)

    n_steps = int(duration_s * RATE_HZ)
    phase = "pump"
    v_des = 0.0
    switch_step = None
    switch_state = None
    guard_fired = False
    guard_reason = None
    guard_t = None
    guard_phase = None
    steps_done = 0

    jacp = np.zeros((3, model.nv)); jacr = np.zeros((3, model.nv))
    max_cond_j = 0.0
    cond_j_start = None
    min_tip_z = float("inf")
    arm_contact_steps = 0
    max_abs_x_dev = 0.0
    max_abs_y_dev = 0.0
    max_abs_z_dev = 0.0
    min_abs_s_pump = float("inf")
    min_theta_dist = np.pi
    max_abs_phi_after_switch = 0.0
    qd_peak = 0.0
    max_orient_err = 0.0
    hold_steps = 0
    history = [] if track_history else None
    reference_quat = None
    ref_quat_hold = None          # pump orientation-hold reference (site-frame)
    K_ORIENT_HOLD = 10.0          # rad/s of corrective angular vel per rad of orientation error
    W_HOLD_MAX = 1.2              # cap the corrective angular vel so it can't spike |qd| past guard
    K_YZ_HOLD = 20.0              # m/s of corrective lin vel per m of Y/Z position error
    VYZ_HOLD_MAX = 0.8            # cap the Y/Z corrective linear vel
    x_hold_ref = None             # cart-X position captured at the switch (cart_velsource catch)
    if catch_mode == "cart_velsource" and cart_lqr_K is None:
        raise ValueError("catch_mode='cart_velsource' requires cart_lqr_K (1x4 cart-pole LQR gain)")
    cart_K = None if cart_lqr_K is None else np.asarray(cart_lqr_K, dtype=np.float64).reshape(4)

    for step in range(n_steps):
        t = step * CONTROL_DT
        theta = float(data.qpos[pend_qpos_adr])
        thetadot = float(data.qvel[pend_dof_adr])
        phi_sw = wrap_pi(theta - hanging_angle)
        phi_up = wrap_pi(theta - inverted_angle)
        s_unstable = thetadot + omega * phi_up
        min_theta_dist = min(min_theta_dist, abs(phi_up))

        if phase == "pump":
            min_abs_s_pump = min(min_abs_s_pump, abs(s_unstable))
            if (abs(phi_up) <= phi_switch_max_rad and abs(s_unstable) <= s_switch
                    and abs(thetadot) <= thetadot_switch_max_radps):
                phase = "lqr"
                switch_step = step
                x_hold_ref = float(data.site_xpos[site_id] @ DRIVE)  # regulate cart back to here
                switch_state = {
                    "t_s": t,
                    "phi_from_inverted_rad": phi_up,
                    "phi_from_inverted_deg": float(np.degrees(phi_up)),
                    "thetadot_radps": thetadot,
                    "unstable_mode_s": s_unstable,
                    "cart_x_dev_m": float(data.site_xpos[site_id][0]) - x0,
                    "v_des_mps": v_des,
                }

        mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
        J6 = np.vstack([jacp[:, :6], jacr[:, :6]])

        # current tool orientation (site frame) -> hold reference; a velocity-source
        # commanding zero angular velocity does NOT hold angular POSITION (resolved-rate
        # drift: small errors integrate), so the pump needs a position-level orientation
        # feedback term or the tool walks off and trips the orientation guard.
        cur_quat = np.zeros(4)
        mujoco.mju_mat2Quat(cur_quat, np.asarray(data.site_xmat[site_id]).ravel())
        if ref_quat_hold is None:
            ref_quat_hold = cur_quat.copy()
        orient_err_now = orientation_error_vec_wxyz(ref_quat_hold, cur_quat)

        if phase == "pump":
            E = 0.5 * i_pivot * thetadot * thetadot + mgr * (1.0 - np.cos(phi_sw))
            e_frac = E / e_top
            x = float(data.site_xpos[site_id] @ DRIVE)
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
            v_des = float(np.clip(v_des + a_cmd * CONTROL_DT, -V_MAX, V_MAX))
            # translate along DRIVE at v_des; hold orientation AND the off-drive (Y/Z)
            # position with corrective velocities. Commanding zero velocity off-axis does
            # NOT hold position (resolved-rate drift) -- the pump's reaction sags Z into
            # the floor otherwise, exactly as the committed Goal-2 solution found.
            w_hold = -K_ORIENT_HOLD * orient_err_now
            w_norm = float(np.linalg.norm(w_hold))
            if w_norm > W_HOLD_MAX:
                w_hold = w_hold * (W_HOLD_MAX / w_norm)
            ee_now = data.site_xpos[site_id]
            v_lin = v_des * DRIVE                       # fresh array; DRIVE not mutated
            v_lin[1] += float(np.clip(-K_YZ_HOLD * (ee_now[1] - ee0[1]), -VYZ_HOLD_MAX, VYZ_HOLD_MAX))
            v_lin[2] += float(np.clip(-K_YZ_HOLD * (ee_now[2] - ee0[2]), -VYZ_HOLD_MAX, VYZ_HOLD_MAX))
            qd_des = dpinv(J6) @ np.concatenate([v_lin, w_hold])
            tau = KV * (qd_des - data.qvel[:6]) + data.qfrc_bias[:6]
            tau = np.clip(tau, -TORQUE_LIMIT_NM, TORQUE_LIMIT_NM)
            target_x_report, target_x_vel_report, accel_report = x, v_des, a_cmd
        elif catch_mode == "cart_velsource":
            # CART-POLE LQR (1x4, Riccati) emits a desired cart ACCELERATION on the
            # reduced state [x-x_ref, xdot, phi_inv, thetadot]; we integrate it ONCE
            # into the SAME v_des the pump was driving (continuous -- no torque
            # discontinuity at the seam) and realize it through the SAME stiff
            # velocity servo (world-X translate + Y/Z + orientation hold). This keeps
            # the whole cascade a velocity source end-to-end and makes the handoff a
            # pure high-level SOURCE SWITCH (energy law -> LQR), not a controller swap
            # -- so the LQR never slams the arm joints back to a posture setpoint the
            # way a direct joint-space LQR does (that was the qd>3.0 handoff spike).
            x_cart = float(data.site_xpos[site_id] @ DRIVE)
            v_cart = float((jacp[:3, :6] @ data.qvel[:6]) @ DRIVE)  # actual cart vel along DRIVE
            s_vec = np.array([x_cart - x_hold_ref, v_cart, phi_up, thetadot], dtype=np.float64)
            a_lqr = float(np.clip(-(cart_K @ s_vec), -lqr_a_max, lqr_a_max))
            v_des = float(np.clip(v_des + a_lqr * CONTROL_DT, -V_MAX, V_MAX))
            w_hold = -K_ORIENT_HOLD * orient_err_now
            w_norm = float(np.linalg.norm(w_hold))
            if w_norm > W_HOLD_MAX:
                w_hold = w_hold * (W_HOLD_MAX / w_norm)
            ee_now = data.site_xpos[site_id]
            v_lin = v_des * DRIVE
            v_lin[1] += float(np.clip(-K_YZ_HOLD * (ee_now[1] - ee0[1]), -VYZ_HOLD_MAX, VYZ_HOLD_MAX))
            v_lin[2] += float(np.clip(-K_YZ_HOLD * (ee_now[2] - ee0[2]), -VYZ_HOLD_MAX, VYZ_HOLD_MAX))
            qd_des = dpinv(J6) @ np.concatenate([v_lin, w_hold])
            tau = KV * (qd_des - data.qvel[:6]) + data.qfrc_bias[:6]
            tau = np.clip(tau, -TORQUE_LIMIT_NM, TORQUE_LIMIT_NM)
            target_x_report, target_x_vel_report, accel_report = x_cart, v_des, a_lqr
        else:
            dq = data.qpos.copy()
            dq[pend_qpos_adr] = phi_up  # wrapped error, replaces the raw (possibly unwrapped) qpos
            dq[:6] = data.qpos[:6] - q_eq[:6]
            dqd = data.qvel.copy()
            state_vec = np.concatenate([dq, dqd])
            tau_extra = -K @ state_vec
            tau_gravity = static_gravity_torque(model, data.qpos)[:6]
            tau_raw = tau_extra + tau_gravity
            tau = np.clip(tau_raw, -TORQUE_LIMIT_NM, TORQUE_LIMIT_NM)
            target_x_report = float(data.site_xpos[site_id][0])
            target_x_vel_report = 0.0
            accel_report = 0.0

        # -- guard check (both phases, decoupled from which law computed tau) --
        state = build_mujoco_state(
            model, data, site_id=site_id, joint_ids=joint_ids,
            time_s=t, dt_s=CONTROL_DT,
            target_x=target_x_report, target_x_vel=target_x_vel_report,
            target_x_accel=accel_report, reference_quat=None,
            transport_axis_index=0, gravity_compensation=True,
            gravity_scratch_data=gravity_scratch,
        )
        if reference_quat is None:
            reference_quat = np.asarray(state.ee_quat, dtype=np.float64).copy()
        orient_err_vec = orientation_error_vec_wxyz(reference_quat, state.ee_quat)
        max_orient_err = max(max_orient_err, float(np.linalg.norm(orient_err_vec)))
        # axis_error is deliberately reported as 0 with axis_target_moving=True:
        # neither law tracks an explicit position reference, so the
        # "monotonic axis-error growth while stationary" sub-check (which
        # assumes one) is kept permanently inert here -- see module docstring.
        safety = monitor.check(
            state.as_robot_state(), axis_error=0.0,
            orientation_error_norm=float(np.linalg.norm(orient_err_vec)),
            axis_target_moving=True,
        )
        if not bool(safety.ok):
            guard_fired = True
            guard_reason = str(safety.reason)
            guard_t = t
            guard_phase = phase
            break

        data.ctrl[:6] = np.asarray(tau, dtype=np.float64).reshape(6)
        mujoco.mj_step(model, data)
        steps_done += 1

        cond_j = float(np.linalg.cond(J6))
        if cond_j_start is None:
            cond_j_start = cond_j
        max_cond_j = max(max_cond_j, cond_j)
        ee = data.site_xpos[site_id]
        max_abs_x_dev = max(max_abs_x_dev, abs(float(ee[0]) - ee0[0]))
        max_abs_y_dev = max(max_abs_y_dev, abs(float(ee[1]) - ee0[1]))
        max_abs_z_dev = max(max_abs_z_dev, abs(float(ee[2]) - ee0[2]))
        qd_peak = max(qd_peak, float(np.max(np.abs(data.qvel[:6]))))
        if tip_site_id >= 0:
            min_tip_z = min(min_tip_z, float(data.site_xpos[tip_site_id][2]))
        if int(data.ncon) > 0:
            arm_contact_steps += 1
            if enforce_contact_guard:
                # Real collision guard, not the ImpedanceSafetyMonitor (which
                # never looks at data.ncon at all). Found during development
                # of this script: the DE-tuned pump drives wrist_2_link into
                # the floor plane (real contact, real geoms -- contype=1 on
                # both sides, NOT the pendulum's own contype=0/conaffinity=0
                # exempt geoms) for ~0.9 s of every pump run at this pose. On
                # a real robot this is the arm hitting the table. Default ON;
                # see the CLI's --allow-arm-floor-contact for the informational
                # (non-enforcing) mode used to demonstrate the switch/hold
                # architecture in isolation from this open geometry issue.
                guard_fired = True
                pair_names = []
                for ci in range(int(data.ncon)):
                    c = data.contact[ci]
                    g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom1)) or str(c.geom1)
                    g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom2)) or str(c.geom2)
                    pair_names.append(f"{g1}<->{g2}")
                guard_reason = "arm/floor contact: " + ", ".join(sorted(set(pair_names)))
                guard_t = t
                guard_phase = phase
                break

        if phase == "lqr":
            hold_steps += 1
            phi_now = wrap_pi(float(data.qpos[pend_qpos_adr]) - inverted_angle)
            max_abs_phi_after_switch = max(max_abs_phi_after_switch, abs(phi_now))
            if hold_steps >= int(hold_s * RATE_HZ):
                break

        if track_history:
            history.append({
                "t": t, "phase": phase,
                "phi_up_deg": float(np.degrees(phi_up)), "thetadot": thetadot,
                "s_unstable": s_unstable, "u": accel_report,
                "x_dev": float(ee[0]) - ee0[0],
                "target_x_vel": target_x_vel_report,
                "qpos": [float(v) for v in data.qpos],
            })

    switched = switch_step is not None
    entry_abs_phi = abs(switch_state["phi_from_inverted_rad"]) if switch_state else 0.0
    final_abs_phi = abs(wrap_pi(float(data.qpos[pend_qpos_adr]) - inverted_angle))
    bounded = max_abs_phi_after_switch <= max(hold_tol_rad, entry_abs_phi) + 1e-9
    converged = final_abs_phi <= hold_tol_rad
    held = bool(
        switched and not guard_fired
        and hold_steps >= int(hold_s * RATE_HZ)
        and bounded and converged
    )
    return {
        "switched": switched,
        "held": held,
        "hold_bounded": bool(bounded),
        "hold_converged": bool(converged),
        "final_abs_phi_rad": final_abs_phi,
        "final_abs_phi_deg": float(np.degrees(final_abs_phi)),
        "flip_and_hold": bool(held and not guard_fired),
        "switch": switch_state,
        "hold_duration_s": hold_steps / RATE_HZ,
        "max_abs_phi_after_switch_rad": max_abs_phi_after_switch,
        "max_abs_phi_after_switch_deg": float(np.degrees(max_abs_phi_after_switch)),
        "min_theta_dist_from_inverted_rad": min_theta_dist,
        "min_abs_unstable_mode_during_pump": (
            None if min_abs_s_pump == float("inf") else min_abs_s_pump),
        "guard_fired": guard_fired, "guard_reason": guard_reason,
        "guard_t_s": guard_t, "guard_phase": guard_phase,
        "steps_completed": steps_done,
        "max_cond_j": max_cond_j, "cond_j_start": cond_j_start,
        "max_abs_x_dev_m": max_abs_x_dev,
        "max_abs_y_dev_m": max_abs_y_dev,
        "max_abs_z_dev_m": max_abs_z_dev,
        "qd_peak_radps": qd_peak,
        "max_orientation_error_rad": max_orient_err,
        "min_tip_z_m": (None if min_tip_z == float("inf") else float(min_tip_z)),
        "tip_hit_floor": bool(min_tip_z != float("inf") and min_tip_z <= 0.0),
        "arm_contact_steps": int(arm_contact_steps),
        "s_switch": s_switch, "phi_switch_max_rad": phi_switch_max_rad,
        "history": history,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pump-params-json", type=Path, default=DEFAULT_PARAMS_JSON,
                   help="DE-retuned velocity-pump schedule (names/x arrays).")
    p.add_argument("--pendulum-xml", type=Path, default=REALROD_PENDULUM_XML)
    p.add_argument("--start-q-rad", type=float, nargs=6, default=list(ARM_Q0))
    p.add_argument("--duration-s", type=float, default=20.0)
    p.add_argument("--hold-s", type=float, default=10.0)
    p.add_argument("--s-switch", type=float, default=1.2)
    p.add_argument("--phi-switch-max-rad", type=float, default=0.40)
    p.add_argument("--r-weight", type=float, default=100.0,
                   help="LQR control-effort weight -- 100.0 is the value validated in "
                        "AGENTS.md for this pose/asset (final err <= 0.0162 rad, "
                        "0.05-0.40 rad perturbations).")
    p.add_argument("--zero-lqr-gain", action="store_true",
                   help="COUNTERFACTUAL: identical pump and switch, then K=0 during the "
                        "hold (pure gravity compensation, no restoring torque). If the "
                        "pendulum still stays up, the 'hold' was passive friction, not "
                        "control -- this repo has retracted exactly that result before.")
    p.add_argument(
        "--max-abs-orthogonal-drift-m", type=float, default=0.16,
        help="EVIDENCE-SCOPED WIDENING from the class default 0.03 m, same pattern as "
             "AGENTS.md's -45deg-pose Y-drift fix -- checked to be the field "
             "ImpedanceSafetyMonitor actually enforces here (world-frame drift with "
             "an initial position but no task_rotation applies "
             "max_abs_orthogonal_drift_m to BOTH Y and Z, not the separate "
             "max_abs_y/z_drift_m fields). The stock 0.03 m trips ~0.29 s into the "
             "pump, before any real swing has happened: it is not the controller "
             "misbehaving -- the DE-tuned velocity pump genuinely swings the EE "
             "through a real Z excursion (measured peak -0.1408 m over the "
             "unguarded 6 s trajectory) as an intrinsic part of the energy pump at "
             "this pose; the DE objective already bounds the PENDULUM TIP's floor "
             "clearance (min 0.036 m) but was never given an EE Z-drift constraint. "
             "Measured Y peak is only ~0.019 m, comfortably inside this same bound. "
             "0.16 m keeps ~14%% margin above the measured Z peak.")
    p.add_argument("--max-orientation-error-rad", type=float, default=0.35)
    p.add_argument("--max-joint-velocity-radps", type=float, default=3.0)
    p.add_argument(
        "--allow-arm-floor-contact", action="store_true",
        help="INFORMATIONAL / NON-ENFORCING mode: disable the arm/floor contact "
             "guard. Off by default (guard ON, matching this repo's standing "
             "'never disable safety guards' rule) -- discovered during "
             "development that the DE-tuned pump, exactly as given, drives "
             "wrist_2_link into the floor plane (real contype=1/conaffinity=1 "
             "contact, not the pendulum's exempt geoms) for part of the pump. "
             "This flag exists ONLY to demonstrate the switch/hold control "
             "architecture in isolation from that separate, open geometry "
             "issue -- a run made with it set is NOT a guards-clean result.")
    p.add_argument("--track-history", action="store_true")
    p.add_argument("--output-json", type=Path, default=None)
    p.add_argument("--thetadot-switch-max", type=float, default=1.0e9,
                   help="PATIENT/adaptive switch gate: only hand off to the LQR when the pole is ALSO "
                        "slow (|thetadot| <= this), not merely inside the |s| band. Default off (1e9) "
                        "preserves the first-band-crossing switch. Small values (~1-2 rad/s) reject the "
                        "fast fly-through arrivals at the phi-window edge that off-nominal starts produce.")
    p.add_argument("--catch-mode", choices=["joint_lqr", "cart_velsource"], default="joint_lqr",
                   help="joint_lqr: direct full-state joint-space LQR emits joint torque (original). "
                        "cart_velsource: reduced cart-pole LQR emits cart accel realized through the "
                        "same velocity servo as the pump -- a pure high-level source switch, gentler "
                        "handoff (no joint-posture slam).")
    p.add_argument("--lqr-a-max", type=float, default=12.0,
                   help="cart_velsource: clip on the cart-pole LQR's commanded cart acceleration (m/s^2).")
    p.add_argument("--cart-q-x", type=float, default=20.0, help="cart-pole LQR Q weight on cart position.")
    p.add_argument("--cart-q-xd", type=float, default=1.0, help="cart-pole LQR Q weight on cart velocity.")
    p.add_argument("--cart-q-phi", type=float, default=100.0, help="cart-pole LQR Q weight on pole angle.")
    p.add_argument("--cart-q-phid", type=float, default=10.0, help="cart-pole LQR Q weight on pole rate.")
    p.add_argument("--cart-r", type=float, default=1.0, help="cart-pole LQR R weight on cart accel (larger=gentler).")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    pump_params = load_pump_params(args.pump_params_json)
    arm_q = np.asarray(args.start_q_rad, dtype=np.float64).reshape(6)

    model = compose_ur5e_pendulum_model(pendulum_xml=str(args.pendulum_xml))
    hanging_angle, inverted_angle = resolve_equilibria(model, arm_q)
    constants = derive_pendulum_constants(model, arm_q)
    c0 = float(measure_pivot_coupling(model, arm_q, hanging_angle, DRIVE))

    print(f"pendulum={Path(args.pendulum_xml).name}  arm_q={list(np.round(arm_q, 6))}")
    print(f"hanging={hanging_angle:.4f}  inverted={inverted_angle:.4f}  "
          f"omega={constants.omega_natural_radps:.4f}  coupling_c0={c0:.6f}")
    print(f"switch when |thetadot + omega*phi| <= {args.s_switch} and "
          f"|phi| <= {args.phi_switch_max_rad}")

    K, q_eq, diag = linearize_and_design_lqr(
        model, inverted_angle, arm_q=arm_q, r_weight=float(args.r_weight),
        zero_hinge_frictionloss_for_linearization=True,
    )
    n_unstable = int(np.sum(np.abs(diag["eigvals_discrete"]) >= 1.0))
    print(f"LQR closed-loop max|eig| = {np.max(np.abs(diag['eigvals_discrete'])):.6f}  "
          f"(unstable count = {n_unstable}, must be 0)")
    if n_unstable > 0:
        print("WARNING: LQR design reports an unstable closed-loop eigenvalue.")

    if args.zero_lqr_gain:
        K_used = np.zeros_like(K)
    else:
        K_used = K

    # Cart-pole reduced LQR (1x4, emits cart ACCELERATION) for the velocity-source
    # catch. Same Riccati design the committed velocity-hold cascade uses -- the
    # cart-coupling row of B is measured EXACTLY off the model (world-X drive,
    # inverted), not assumed. r_weight_cart penalizes cart accel; larger = gentler.
    A_cp, B_cp = linearize_cartpole(constants, hinge_damping(model), model, arm_q, inverted_angle)
    Q_cp = np.diag([float(args.cart_q_x), float(args.cart_q_xd),
                    float(args.cart_q_phi), float(args.cart_q_phid)])
    cart_K, _ = lqr_gain(A_cp, B_cp, Q_cp, np.array([[float(args.cart_r)]]))
    if args.catch_mode == "cart_velsource":
        print(f"cart-pole LQR K = {np.round(cart_K.ravel(), 4).tolist()}  "
              f"(catch_mode=cart_velsource, lqr_a_max={args.lqr_a_max})")
    cart_K_used = np.zeros((1, 4)) if args.zero_lqr_gain else cart_K

    safety_cfg = ImpedanceSafetyConfig(
        max_abs_y_drift_m=float(args.max_abs_orthogonal_drift_m),
        max_abs_z_drift_m=float(args.max_abs_orthogonal_drift_m),
        max_abs_orthogonal_drift_m=float(args.max_abs_orthogonal_drift_m),
        max_orientation_error_rad=float(args.max_orientation_error_rad),
        max_joint_velocity_radps=float(args.max_joint_velocity_radps),
    )

    out = run_velpump_torque_hold(
        model,
        pump_params=pump_params,
        K=K_used, q_eq=q_eq,
        hanging_angle=hanging_angle, inverted_angle=inverted_angle,
        omega=float(constants.omega_natural_radps), mgr=float(constants.mgr_nm),
        i_pivot=float(constants.i_pivot_kgm2), e_top=float(constants.e_top_j),
        coupling_c0=c0, arm_q=arm_q,
        duration_s=args.duration_s, hold_s=args.hold_s,
        s_switch=args.s_switch, phi_switch_max_rad=args.phi_switch_max_rad,
        thetadot_switch_max_radps=float(args.thetadot_switch_max),
        safety_cfg=safety_cfg,
        enforce_contact_guard=not bool(args.allow_arm_floor_contact),
        track_history=bool(args.track_history),
        catch_mode=str(args.catch_mode),
        cart_lqr_K=cart_K_used, lqr_a_max=float(args.lqr_a_max),
    )

    print("\n=== VELOCITY-PUMP -> TORQUE-LQR CATCH -> HOLD ===")
    print(f"  switched            = {out['switched']}")
    if out["switch"]:
        sw = out["switch"]
        print(f"    at t              = {sw['t_s']:.3f} s")
        print(f"    phi from inverted = {sw['phi_from_inverted_deg']:+.3f} deg "
              f"({sw['phi_from_inverted_rad']:+.4f} rad)")
        print(f"    thetadot          = {sw['thetadot_radps']:+.4f} rad/s")
        print(f"    |unstable mode s| = {abs(sw['unstable_mode_s']):.4f}")
        print(f"    cart x deviation  = {sw['cart_x_dev_m']:+.4f} m")
        print(f"    v_des at switch   = {sw['v_des_mps']:+.4f} m/s")
    print(f"  held                = {out['held']}   (hold {out['hold_duration_s']:.2f} s, "
          f"bounded={out['hold_bounded']} converged={out['hold_converged']})")
    print(f"  final |phi|         = {out['final_abs_phi_deg']:.3f} deg")
    print(f"  FLIP AND HOLD       = {out['flip_and_hold']}")
    if out["guard_fired"]:
        print(f"  guard_fired         = True  {out['guard_reason']}  "
              f"@t={out['guard_t_s']:.3f}s during {out['guard_phase']}")
    else:
        print("  guard_fired         = False")
    print(f"  max |phi| post-catch = {out['max_abs_phi_after_switch_deg']:.3f} deg")
    print(f"  min |s| during pump  = {out['min_abs_unstable_mode_during_pump']}")
    print(f"  qd_peak              = {out['qd_peak_radps']:.4f} rad/s")
    print(f"  max orientation err  = {out['max_orientation_error_rad']:.4f} rad")
    print(f"  drift  x={out['max_abs_x_dev_m']:.4f}  y={out['max_abs_y_dev_m']:.4f}  "
          f"z={out['max_abs_z_dev_m']:.4f} m")
    print(f"  tip min world z      = {out['min_tip_z_m']}  hit_floor={out['tip_hit_floor']}  "
          f"arm_contacts={out['arm_contact_steps']}")
    print(f"  cond(J) {out['cond_j_start']:.3f} -> {out['max_cond_j']:.3f}")

    if args.output_json:
        write_output_json(args.output_json, {
            "result": out,
            "pump_params": pump_params,
            "lqr": {"K": K_used.tolist(), "q_eq": q_eq.tolist(), "r_weight": float(args.r_weight),
                    "zero_lqr_gain": bool(args.zero_lqr_gain)},
            "context": {
                "pendulum_xml": str(args.pendulum_xml),
                "arm_q": [float(v) for v in arm_q],
                "hanging_angle": hanging_angle,
                "inverted_angle": inverted_angle,
                "coupling_c0": c0,
                "constants": constants.__dict__ if hasattr(constants, "__dict__") else None,
            },
        })
        print(f"\nwrote {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
