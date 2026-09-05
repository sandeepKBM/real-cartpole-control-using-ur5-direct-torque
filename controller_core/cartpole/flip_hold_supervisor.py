"""``FlipHoldSupervisor`` -- the STATE-MACHINE half of the velocity-swingup
-> torque-LQR-hold cascade, extracted pure-numpy from
``tools/diagnostics/pendulum_velpump_torque_hold.py::run_velpump_torque_hold``
(source lines ~260-370 as of the 2026-08-2x velpump-torque-hold script).

Owns:

* which PHASE is active (``"pump"`` while swinging up, ``"lqr"`` once
  caught -- named "lqr" rather than "catch" to match the source's own
  ``phase`` variable literally, since both catch modes below use that name);
* the ``v_des`` velocity-reference accumulator threaded through both
  velocity-source branches (pump, and the ``cart_velsource`` catch);
* ``x_hold_ref``, the cart position captured AT the switch (only used by
  the ``cart_velsource`` catch, which regulates back to it);
* the SWITCH GATE: hand off to the catch law when the pendulum is inside
  the LQR's measured 2-D capture envelope, i.e. ``|phi_up| <=
  phi_switch_max_rad`` AND ``|s| <= s_switch`` AND ``|thetadot| <=
  thetadot_switch_max_radps``, where ``s = thetadot + omega*phi_up`` is the
  inverted pendulum's UNSTABLE MODE (see AGENTS.md 0's
  "``min_theta_dist_from_inverted`` IS THE WRONG OBJECTIVE FOR A HANDOFF"
  section for why ``|s|``, not ``|phi_up|`` alone, is the governing
  quantity);
* the orientation-hold (``k_orient_hold``/``w_hold_max``) and off-drive
  Y/Z position-hold (``k_yz_hold``/``vyz_hold_max``) terms shared by BOTH
  velocity-source branches -- a velocity source commanding zero angular (or
  off-axis linear) velocity does NOT hold position (resolved-rate drift), so
  both branches need this position-level feedback or the tool walks off and
  trips the orientation/drift guards.

Does NOT own: MuJoCo sensing (site Jacobian, site pose, quaternions), the
safety monitor, ``mj_step``, or the velocity->torque servo realization
(``KV*(qd_des - qd) + qfrc_bias``) that turns this class's ``qd_des`` output
into actual joint torque -- all of that stays in the RT node / the MuJoCo
test harness that drives this class. See the source module's own docstring
for why the ``joint_lqr`` catch mode instead emits joint TORQUE directly
(it is a full-state joint-space LQR with no intermediate cart-acceleration
target, so there is no velocity/position reference to carry across the
switch for that branch -- the switch is then just "which formula computes
tau this step").

This module imports only numpy (plus the two sibling pure-numpy classes it
composes). No MuJoCo import anywhere in this package -- that is the point:
these classes must be reusable against real UR5e/RTDE state with no
``MjData`` in sight.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .cartpole_velsource_catch import CartpoleVelSourceCatch
from .velocity_pump import VelocityEnergyPump


def wrap_pi(angle: float) -> float:
    """Wrap an angle (rad) to ``(-pi, pi]``. Matches
    ``tools/diagnostics/pendulum_lqr_cascade.py::wrap_pi`` exactly --
    re-defined here (not imported) so this package has no dependency on
    ``tools/``."""
    return float(np.mod(angle + np.pi, 2.0 * np.pi) - np.pi)


def dpinv(J: np.ndarray, lam: float = 0.05) -> np.ndarray:
    """Damped pseudo-inverse: ``J.T @ inv(J@J.T + lam^2 I)``. Matches
    ``pendulum_velpump_torque_hold.py::dpinv`` exactly."""
    J = np.asarray(J, dtype=np.float64)
    return J.T @ np.linalg.inv(J @ J.T + lam * lam * np.eye(J.shape[0]))


class FlipHoldSupervisor:
    """See module docstring.

    Construction mirrors ``run_velpump_torque_hold``'s per-run setup:
    ``hanging_angle``/``inverted_angle``/``omega`` are measured once at
    design time off the compiled model (``resolve_equilibria``/
    ``derive_pendulum_constants``); the switch-gate and hold-gain
    constructor defaults are the exact values the source hardcodes as
    module-level ``K_ORIENT_HOLD``/``W_HOLD_MAX``/``K_YZ_HOLD``/
    ``VYZ_HOLD_MAX`` and the CLI's ``--s-switch``/``--phi-switch-max-rad``
    defaults.
    """

    #: Off-drive (Y, Z) hold indices into the 3-vector linear velocity.
    #: Hardcoded to (1, 2) because the SOURCE hardcodes them
    #: (``v_lin[1] += ...``, ``v_lin[2] += ...``) -- which implicitly
    #: assumes the drive axis is row 0 (world/tool X). Preserved verbatim
    #: rather than generalized: a non-X drive axis was never exercised by
    #: the source this class was extracted from, and silently
    #: "generalizing" it would be exactly the kind of unverified change
    #: this extraction exists to avoid.
    _OFF_DRIVE_INDICES = (1, 2)

    def __init__(
        self,
        pump: VelocityEnergyPump,
        *,
        hanging_angle: float,
        inverted_angle: float,
        omega: float,
        drive_axis: Optional[np.ndarray] = None,
        s_switch: float = 1.2,
        phi_switch_max_rad: float = 0.40,
        thetadot_switch_max_radps: float = 1.0e9,
        k_orient_hold: float = 10.0,
        w_hold_max: float = 1.2,
        k_yz_hold: float = 20.0,
        vyz_hold_max: float = 0.8,
        dpinv_lam: float = 0.05,
        catch_mode: str = "joint_lqr",
        cart_catch: Optional[CartpoleVelSourceCatch] = None,
        joint_lqr_K: Optional[np.ndarray] = None,
        joint_lqr_q_eq: Optional[np.ndarray] = None,
        joint_lqr_pend_dof_index: int = 6,
        joint_lqr_torque_limit_nm: Optional[np.ndarray] = None,
    ) -> None:
        if catch_mode not in ("joint_lqr", "cart_velsource"):
            raise ValueError(
                f"catch_mode must be 'joint_lqr' or 'cart_velsource', got {catch_mode!r}"
            )
        if catch_mode == "cart_velsource" and cart_catch is None:
            raise ValueError(
                "catch_mode='cart_velsource' requires cart_catch (a CartpoleVelSourceCatch)"
            )
        if catch_mode == "joint_lqr" and (
            joint_lqr_K is None or joint_lqr_q_eq is None or joint_lqr_torque_limit_nm is None
        ):
            raise ValueError(
                "catch_mode='joint_lqr' requires joint_lqr_K, joint_lqr_q_eq, and "
                "joint_lqr_torque_limit_nm"
            )

        self.pump = pump
        self.hanging_angle = float(hanging_angle)
        self.inverted_angle = float(inverted_angle)
        self.omega = float(omega)
        self.drive_axis = (
            np.array([1.0, 0.0, 0.0], dtype=np.float64)
            if drive_axis is None
            else np.asarray(drive_axis, dtype=np.float64).reshape(3).copy()
        )
        self.s_switch = float(s_switch)
        self.phi_switch_max_rad = float(phi_switch_max_rad)
        self.thetadot_switch_max_radps = float(thetadot_switch_max_radps)
        self.k_orient_hold = float(k_orient_hold)
        self.w_hold_max = float(w_hold_max)
        self.k_yz_hold = float(k_yz_hold)
        self.vyz_hold_max = float(vyz_hold_max)
        self.dpinv_lam = float(dpinv_lam)

        self.catch_mode = catch_mode
        self.cart_catch = cart_catch
        self.joint_lqr_K = (
            None if joint_lqr_K is None else np.asarray(joint_lqr_K, dtype=np.float64)
        )
        self.joint_lqr_q_eq = (
            None
            if joint_lqr_q_eq is None
            else np.asarray(joint_lqr_q_eq, dtype=np.float64).reshape(-1)
        )
        self.joint_lqr_pend_dof_index = int(joint_lqr_pend_dof_index)
        self.joint_lqr_torque_limit_nm = (
            None
            if joint_lqr_torque_limit_nm is None
            else np.asarray(joint_lqr_torque_limit_nm, dtype=np.float64)
        )

        # -- mutable rollout state, mirroring the source's local variables --
        self.phase = "pump"
        self.v_des = 0.0
        self.x_hold_ref: Optional[float] = None
        self.switch_info: Optional[dict] = None

    def _velocity_source_qd(
        self,
        ee_pos: np.ndarray,
        ee0: np.ndarray,
        w_hold: np.ndarray,
        J6: np.ndarray,
    ) -> np.ndarray:
        """Shared tail of the pump and cart_velsource branches: translate
        along ``drive_axis`` at ``self.v_des``, hold orientation (``w_hold``,
        already computed by the caller) AND the off-drive Y/Z position, then
        resolve through the damped pseudo-inverse Jacobian. Matches the
        source's duplicated ``v_lin``/``qd_des`` block in both branches,
        factored here into one helper since the two copies were byte-for-byte
        identical in the source."""
        v_lin = self.v_des * self.drive_axis  # fresh array; drive_axis not mutated
        ee_pos = np.asarray(ee_pos, dtype=np.float64)
        ee0 = np.asarray(ee0, dtype=np.float64)
        for idx in self._OFF_DRIVE_INDICES:
            v_lin[idx] += float(
                np.clip(
                    -self.k_yz_hold * (ee_pos[idx] - ee0[idx]),
                    -self.vyz_hold_max,
                    self.vyz_hold_max,
                )
            )
        J6 = np.asarray(J6, dtype=np.float64)
        return dpinv(J6, self.dpinv_lam) @ np.concatenate([v_lin, w_hold])

    def step(
        self,
        *,
        theta: float,
        thetadot: float,
        x_cart: float,
        x0: float,
        ee_pos: np.ndarray,
        ee0: np.ndarray,
        orient_err_vec: np.ndarray,
        J6: np.ndarray,
        t: float,
        qvel6: Optional[np.ndarray] = None,
        q_full: Optional[np.ndarray] = None,
        qvel_full: Optional[np.ndarray] = None,
        tau_gravity: Optional[np.ndarray] = None,
    ) -> dict:
        """One supervisor step.

        Required for every call: ``theta``/``thetadot`` (pendulum hinge
        state), ``x_cart``/``x0`` (current/initial cart position along
        ``drive_axis``), ``ee_pos``/``ee0`` (current/initial 3-vector tool
        position, for the Y/Z hold), ``orient_err_vec`` (3-vector
        orientation error against whatever reference the CALLER is holding
        -- see below), ``J6`` (the stacked 6x6 [linear; angular] site
        Jacobian w.r.t. the 6 arm joints), and ``t`` (elapsed time, s, for
        the pump's seed-kick window).

        ``orient_err_vec`` is computed by the caller (e.g. via
        ``controller_core.kinematics_utils.orientation_error_vec_wxyz``
        against a reference quaternion captured once at the start of the
        rollout) rather than by this class, so this package stays free of
        quaternion-reference bookkeeping -- this class only owns the GAIN
        and clip applied to whatever error vector it is handed.

        Additional args required only by the active catch mode:
        ``qvel6`` (6,) for ``cart_velsource`` (to compute the actual cart
        velocity via ``J6[:3,:] @ qvel6``); ``q_full``/``qvel_full``/
        ``tau_gravity`` for ``joint_lqr`` (the full [arm; pendulum] state and
        the externally-supplied static gravity torque -- see
        ``pendulum_balance_torque_lqr.static_gravity_torque``'s own note on
        why this must be the STATIC gravity torque, not the live
        velocity-coupled ``qfrc_bias``).

        Returns a dict:
            ``phase``: "pump" or "lqr" (the phase THIS step's law ran in --
                already updated if the switch fired this step, matching the
                source's own same-step behavior).
            ``v_des``: the velocity-reference accumulator after this step
                (``None``-meaningless for ``joint_lqr`` catch, which doesn't
                use it, but the accumulator value is still returned as
                whatever it was left at when ``joint_lqr`` was entered).
            ``qd_des``: (6,) desired joint velocity, for the pump and
                ``cart_velsource`` branches; ``None`` for ``joint_lqr``
                (which emits ``tau`` directly instead).
            ``tau``: (6,) desired joint torque, for ``joint_lqr`` only;
                ``None`` otherwise (the velocity->torque servo realization
                for the other two branches is the caller's job).
            ``a_cmd_or_lqr``: the commanded cart acceleration (pump or
                ``cart_velsource``), or ``0.0`` for ``joint_lqr`` (which has
                no such quantity -- matches the source's own
                ``accel_report = 0.0`` in that branch).
            ``switched``: True only on the exact step the switch fired.
            ``s``: the unstable-mode value ``thetadot + omega*phi_up`` this
                step.
            ``phi_up``: ``wrap_pi(theta - inverted_angle)`` this step.
            ``switch_info``: dict captured at the switch (``None`` before
                it fires), mirroring the source's ``switch_state``.
        """
        phi_sw = wrap_pi(theta - self.hanging_angle)
        phi_up = wrap_pi(theta - self.inverted_angle)
        s_unstable = thetadot + self.omega * phi_up
        switched = False

        if self.phase == "pump" and (
            abs(phi_up) <= self.phi_switch_max_rad
            and abs(s_unstable) <= self.s_switch
            and abs(thetadot) <= self.thetadot_switch_max_radps
        ):
            self.phase = "lqr"
            switched = True
            self.x_hold_ref = float(x_cart)
            self.switch_info = {
                "t_s": t,
                "phi_from_inverted_rad": phi_up,
                "phi_from_inverted_deg": float(np.degrees(phi_up)),
                "thetadot_radps": thetadot,
                "unstable_mode_s": s_unstable,
                "cart_x_dev_m": float(x_cart) - x0,
                "v_des_mps": self.v_des,
            }

        # Orientation-hold term -- shared by pump AND cart_velsource; not
        # used by joint_lqr (which holds orientation via its own full-state
        # feedback, not a task-space velocity term).
        w_hold = -self.k_orient_hold * np.asarray(orient_err_vec, dtype=np.float64)
        w_norm = float(np.linalg.norm(w_hold))
        if w_norm > self.w_hold_max:
            w_hold = w_hold * (self.w_hold_max / w_norm)

        if self.phase == "pump":
            a_cmd, self.v_des = self.pump.step(theta, thetadot, phi_sw, x_cart, x0, self.v_des, t)
            qd_des = self._velocity_source_qd(ee_pos, ee0, w_hold, J6)
            return {
                "phase": "pump",
                "v_des": self.v_des,
                "qd_des": qd_des,
                "tau": None,
                "a_cmd_or_lqr": a_cmd,
                "switched": switched,
                "s": s_unstable,
                "phi_up": phi_up,
                "switch_info": self.switch_info,
            }

        if self.catch_mode == "cart_velsource":
            if qvel6 is None:
                raise ValueError("catch_mode='cart_velsource' requires qvel6 every step")
            jacp6 = np.asarray(J6, dtype=np.float64)[:3, :]
            v_cart = float((jacp6 @ np.asarray(qvel6, dtype=np.float64)) @ self.drive_axis)
            assert self.x_hold_ref is not None  # set at the switch, above or on a prior step
            a_lqr = self.cart_catch.accel(x_cart, self.x_hold_ref, v_cart, phi_up, thetadot)
            self.v_des = float(
                np.clip(self.v_des + a_lqr * self.pump.dt, -self.pump.v_max, self.pump.v_max)
            )
            qd_des = self._velocity_source_qd(ee_pos, ee0, w_hold, J6)
            return {
                "phase": "lqr",
                "v_des": self.v_des,
                "qd_des": qd_des,
                "tau": None,
                "a_cmd_or_lqr": a_lqr,
                "switched": switched,
                "s": s_unstable,
                "phi_up": phi_up,
                "switch_info": self.switch_info,
            }

        # -- joint_lqr: direct full-state joint-space LQR, emits tau, no
        # velocity-source servo at all --
        if q_full is None or qvel_full is None or tau_gravity is None:
            raise ValueError(
                "catch_mode='joint_lqr' requires q_full, qvel_full, and tau_gravity every step"
            )
        q_full = np.asarray(q_full, dtype=np.float64)
        qvel_full = np.asarray(qvel_full, dtype=np.float64)
        dq = q_full.copy()
        dq[self.joint_lqr_pend_dof_index] = phi_up  # wrapped error, replaces raw qpos
        dq[:6] = q_full[:6] - self.joint_lqr_q_eq[:6]
        dqd = qvel_full.copy()
        state_vec = np.concatenate([dq, dqd])
        tau_extra = -self.joint_lqr_K @ state_vec
        tau_raw = tau_extra + np.asarray(tau_gravity, dtype=np.float64)
        tau = np.clip(tau_raw, -self.joint_lqr_torque_limit_nm, self.joint_lqr_torque_limit_nm)
        return {
            "phase": "lqr",
            "v_des": self.v_des,
            "qd_des": None,
            "tau": tau,
            "a_cmd_or_lqr": 0.0,
            "switched": switched,
            "s": s_unstable,
            "phi_up": phi_up,
            "switch_info": self.switch_info,
        }
