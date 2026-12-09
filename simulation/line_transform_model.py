"""Measure the line-frame cart-pole transform ``k = c_X / c_L`` from a compiled MuJoCo model.

Uses ``measure_pivot_coupling`` (hinge generalised force per unit pivot acceleration at the HANGING
equilibrium) along base X and along line X at the start ``arm_q``. Nothing is hardcoded: ``k`` is a
property of (pose, asset, heading). The pure mapping lives in
``controller_core/cartpole/line_transform.py``; this is only the model-side measurement.
"""
from __future__ import annotations

import math
from typing import Optional

import mujoco
import numpy as np

from controller_core.cartpole.line_transform import LineTransform, line_transform_from_couplings
from controller_core.line_frame import reach_heading_rad

_LIFT_JOINT = "shoulder_lift_joint"
_SITE = "attachment_site"


def start_reach_heading_rad(model, arm_q) -> float:
    """Heading of the start reach direction (what ``heading: start_reach`` resolves to in the sim)."""
    data = mujoco.MjData(model)
    data.qpos[:6] = np.asarray(arm_q, dtype=np.float64).reshape(6)
    mujoco.mj_forward(model, data)
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, _LIFT_JOINT)
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, _SITE)
    return float(reach_heading_rad(np.asarray(data.xaxis[jid], dtype=np.float64).copy(),
                                   np.asarray(data.site_xpos[sid], dtype=np.float64)[:2]))


def compute_line_transform(model, arm_q, hanging_angle: float,
                           heading_rad: Optional[float] = None, *, ref_arm_q=None) -> LineTransform:
    """Static (pure pivot translation) ``LineTransform`` for line X at ``heading_rad`` (default: the start
    reach heading at ``arm_q``). ``c_L`` is measured at ``arm_q``; the reference coupling ``c_X`` (base X, the
    frame the law was fitted in) at ``ref_arm_q`` (default ``arm_q``) -- the pose the LAW WAS FITTED AT."""
    from tools.diagnostics.pendulum_swingup_energy_shaping import measure_pivot_coupling

    h = start_reach_heading_rad(model, arm_q) if heading_rad is None else float(heading_rad)
    if ref_arm_q is None:
        c_x = measure_pivot_coupling(model, arm_q, hanging_angle, [1.0, 0.0, 0.0])
    else:
        from tools.diagnostics import pendulum_goal1_cascade_sim as g1sim
        hang_ref, _ = g1sim.resolve_equilibria(model, np.asarray(ref_arm_q, dtype=np.float64).reshape(6))
        c_x = measure_pivot_coupling(model, np.asarray(ref_arm_q, dtype=np.float64).reshape(6), hang_ref,
                                     [1.0, 0.0, 0.0])
    c_l = measure_pivot_coupling(model, arm_q, hanging_angle, [math.cos(h), math.sin(h), 0.0])
    return line_transform_from_couplings(c_x, c_l, h)


# =====================================================================================================
# Closed-loop EFFECTIVE transform (user ruling 2026-12-08, "identify at each start")
#
# The static k = c_X / c_L (``compute_line_transform``: pure pivot translation) is ~15% too weak at
# Goal 1: in closed loop the tool also pitches about the hinge axis while it moves, which costs the
# line axis more push than base X. ``identify_effective_line_transform`` runs a short deterministic
# closed-loop sim (the real cascade-sim loop with a FAKE sinusoidal law, noise off, no delay, nominal
# friction) along base X and along line X at the MEASURED start pose and fits the complex gain
#     c_eff = Y(tau_arm) / Y(commanded accel),   tau_arm = -M[hinge, arm] . qacc[arm]
# at the drive frequency, then k = Re(c_ref,eff / c_L,eff). SIM ONLY; nothing here touches hardware.
# =====================================================================================================
import contextlib
import copy
import dataclasses
import hashlib
import time
from pathlib import Path

#: refuse unless |k_dyn / k_static| is inside this range (the dynamics may add ~15%, not a different regime)
RATIO_TO_STATIC_RANGE = (0.8, 1.5)
#: refuse when the phase of k_dyn = c_X,eff/c_L,eff is further than this from 0 / 180 deg
MAX_PHASE_OFF_REAL_DEG = 20.0
#: |k| above this is refused: the law-side limits (a_max, lqr_a_max, v_max, kick, leash) scale by |k| in
#: physical units and were validated only at |k| <= 1
K_ABS_MAX_LAW = 1.0
#: the start pose must match the law's fitted pose to this (any joint, rad) and the line heading to MAX_HEADING_DEG
REF_POSE_TOL_RAD = 0.03
MAX_HEADING_DEG = 2.0
DEFAULT_AMP_M = 0.06
DEFAULT_PERIODS = 12.0
_CONTROL_DT = 0.002


def _cfmt(z) -> str:
    z = complex(z)
    return f"{abs(z):.5f}@{math.degrees(np.angle(z)):+.1f}deg"


@dataclasses.dataclass(frozen=True)
class IdentifiedLineTransform(LineTransform):
    """``LineTransform`` whose ``k = Re(c_ref,eff / c_L,eff)`` was identified in closed loop.

    ``c_x`` / ``c_l`` hold the REAL parts of the effective couplings (so ``c_x / c_l`` is within a few
    percent of ``k``, exactly equal only when both phases coincide); the complex values, magnitudes,
    phases, the static k, the drive and the wall time are in ``identification``."""

    identification: dict = dataclasses.field(default_factory=dict, compare=False)

    def record(self) -> dict:
        out = super().record()
        out["mapping"] = out["mapping"] + "; k identified in closed loop (c_eff ratio)"
        out["method"] = "closed_loop_effective_coupling"
        out["identification"] = self.identification
        return out

    def describe(self) -> str:
        i = self.identification
        return (f"line-frame cart-pole transform (identified): k = Re(c_ref,eff/c_L,eff) = {self.k:+.4f}  "
                f"[static k = {i.get('k_static', float('nan')):+.4f}, ratio {i.get('k_dyn_over_static', float('nan')):.3f}, "
                f"wall {i.get('wall_time_s', float('nan')):.1f} s]")


def _cjson(z) -> dict:
    z = complex(z)
    return {"re": float(z.real), "im": float(z.imag), "abs": float(abs(z)),
            "phase_deg": float(math.degrees(np.angle(z)))}


def line_transform_from_effective_couplings(c_x_eff, c_l_eff, static: LineTransform, *,
                                            reference: dict | None = None, c_trans_x=None, c_trans_l=None, amp_m=None, omega=None,
                                            periods=None, wall_time_s=None, guards=None) -> IdentifiedLineTransform:
    """Pure decision step: complex effective couplings -> transform, or ``ValueError`` (every refusal).

    Refuses: non-finite input; sign of Re(k_dyn) different from the static k; phase of k_dyn more than
    ``MAX_PHASE_OFF_REAL_DEG`` from 0 / 180 deg; |k_dyn / k_static| outside ``RATIO_TO_STATIC_RANGE``;
    |k| outside ``K_ABS_RANGE``; any guard fired during identification (``guards``: truthy entries)."""
    from controller_core.cartpole.line_transform import K_ABS_RANGE, MIN_ABS_COUPLING

    for name, v in (("c_X,eff", c_x_eff), ("c_L,eff", c_l_eff)):
        z = complex(v)
        if not (math.isfinite(z.real) and math.isfinite(z.imag)):
            raise ValueError(f"effective coupling {name} is not finite ({v!r}); refusing the identified transform")
    if guards:
        raise ValueError(f"a guard fired during the line-transform identification ({guards}); refusing")
    c_x_eff, c_l_eff = complex(c_x_eff), complex(c_l_eff)
    if abs(c_l_eff) < MIN_ABS_COUPLING or abs(c_x_eff) < MIN_ABS_COUPLING:
        raise ValueError(f"|c_L,eff|={abs(c_l_eff):.3e} or |c_X,eff|={abs(c_x_eff):.3e} < {MIN_ABS_COUPLING:.1e}: "
                         "no measurable authority in the identification; refusing")
    ratio = c_x_eff / c_l_eff
    k_dyn = float(ratio.real)
    k_static = float(static.k)
    if not math.isfinite(k_dyn):
        raise ValueError(f"identified k is not finite ({k_dyn!r}); refusing")
    if math.copysign(1.0, k_dyn) != math.copysign(1.0, k_static):
        raise ValueError(f"identified k = {k_dyn:+.4f} has the opposite sign of the static k = {k_static:+.4f}; refusing")
    ph = math.degrees(abs(np.angle(ratio)))               # 0 .. 180
    off_real = min(ph, 180.0 - ph)
    if off_real > MAX_PHASE_OFF_REAL_DEG:
        raise ValueError(f"phase of c_ref,eff/c_L,eff = {math.degrees(np.angle(ratio)):+.1f} deg is {off_real:.1f} deg "
                         f"from the real axis (limit {MAX_PHASE_OFF_REAL_DEG} deg): the closed-loop coupling is not "
                         "in phase; refusing")
    rr = k_dyn / k_static
    if not (RATIO_TO_STATIC_RANGE[0] <= rr <= RATIO_TO_STATIC_RANGE[1]):
        raise ValueError(f"|k_dyn / k_static| = {rr:.3f} (k_dyn {k_dyn:+.4f}, k_static {k_static:+.4f}) is outside "
                         f"{RATIO_TO_STATIC_RANGE}; refusing")
    if not (K_ABS_RANGE[0] <= abs(k_dyn) <= K_ABS_RANGE[1]):
        raise ValueError(f"identified |k| = {abs(k_dyn):.4f} is outside {K_ABS_RANGE}; refusing")
    if abs(k_dyn) > K_ABS_MAX_LAW:
        raise ValueError(f"identified |k| = {abs(k_dyn):.4f} > {K_ABS_MAX_LAW}: the law-side limits scale by |k| "
                         "and were validated only at |k| <= 1; refusing")
    ident = {
        "method": "closed_loop_effective_coupling", "k_dyn": k_dyn, "k_static": k_static,
        "k_dyn_over_static": rr, "k_ratio": _cjson(ratio),
        "c_x_eff": _cjson(c_x_eff), "c_l_eff": _cjson(c_l_eff),
        "c_x_static": float(static.c_x), "c_l_static": float(static.c_l),
        "c_trans_x": None if c_trans_x is None else _cjson(c_trans_x),
        "c_trans_l": None if c_trans_l is None else _cjson(c_trans_l),
        "amp_m": amp_m, "omega_radps": omega, "freq_hz": None if omega is None else omega / (2 * math.pi),
        "periods": periods, "wall_time_s": wall_time_s, "reference": reference,
        "limits": {"ratio_to_static": list(RATIO_TO_STATIC_RANGE), "max_phase_off_real_deg": MAX_PHASE_OFF_REAL_DEG,
                   "k_abs_range": list(K_ABS_RANGE),
                   "k_abs_max_law": K_ABS_MAX_LAW},
    }
    return IdentifiedLineTransform(k=k_dyn, c_x=float(c_x_eff.real), c_l=float(c_l_eff.real),
                                   heading_rad=static.heading_rad, identification=ident)


# ------------------------------------------------------------------------------------ the drive run
@dataclasses.dataclass
class _FakeOut:
    target_x: float
    target_x_vel: float
    target_x_accel: float
    switched: bool = False
    phase: str = "swingup"
    s: float = 0.0
    phi_up: float = 0.0


class _SinusoidLaw:
    """Fake cascade: sinusoidal reference about x0, amplitude ramped in over RAMP_PERIODS (C1 window)."""
    RAMP_PERIODS = 2.0

    def __init__(self, drive_amp: float, drive_omega: float, sink: list, **kw):
        self.__dict__.update(kw)
        self.amp, self.drive_omega, self.sink = float(drive_amp), float(drive_omega), sink
        self.phase = "swingup"
        self.x0 = 0.0
        self.K = None
        self.lqr_a_max = None
        self.v_max = None

    def reset(self, x0):
        self.x0 = float(x0)

    def step(self, t, theta, thetadot, x_cart, v_cart):
        w, A = self.drive_omega, self.amp
        tr = self.RAMP_PERIODS * 2 * math.pi / w
        s = min(max(t / tr, 0.0), 1.0)
        r = 3 * s * s - 2 * s ** 3
        rd = (6 * s - 6 * s * s) / tr if 0.0 < t < tr else 0.0
        rdd = (6 - 12 * s) / tr ** 2 if 0.0 < t < tr else 0.0
        sn, cs = math.sin(w * t), math.cos(w * t)
        a = A * (rdd * sn + 2 * rd * w * cs - r * w * w * sn)
        self.sink.append(a)
        return _FakeOut(self.x0 + A * r * sn, A * (rd * sn + r * w * cs), a)


def _phasor(t, y, w) -> complex:
    """Least-squares phasor Y of ``y ~ Re(Y e^{jwt}) + c + d t`` over a window of whole periods."""
    t = np.asarray(t)
    y = np.asarray(y)
    A = np.column_stack([np.sin(w * t), np.cos(w * t), np.ones_like(t), t - t.mean()])
    a, b = np.linalg.lstsq(A, y, rcond=None)[0][:2]
    return complex(b, -a)


@contextlib.contextmanager
def _patched(obj, name, value):
    saved = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, saved)


def run_sinusoid_drive(model, arm_q, hanging_angle: float, inverted_angle: float, constants, config_path, *,
                       line: bool, heading_rad: float, omega_drive: float, amp_m: float, periods: float,
                       cascade_constants: dict | None = None, hinge_angle: float | None = None,
                       hinge_offset_rad: float = 0.0) -> dict:
    """One closed-loop rollout whose law is a pure sinusoid along base X (``line=False``, the config's line
    frame forced off) or along line X (``line=True``, the config must enable ``controller.line_frame``; the
    transform is k = 1 so the raw physical coupling is measured). Returns the fitted complex couplings.

    The pendulum hinge is HELD at ``hinge_angle`` (default the hanging equilibrium; ``hinge_offset_rad`` is a
    test knob) for the whole rollout -- qpos/qvel reset before every step -- so the drive coefficient does not go
    through a resonating cos(phi(t)). The hinge force the arm's motion produces is the inverse-dynamics force
    ``-(qfrc_inverse[hinge] - tau0)`` at that fixed angle (arm q / qd / qacc as simulated, hinge qvel = qacc = 0,
    hinge damping / frictionloss off, ``tau0`` = the static torque at the start), which includes the inertial,
    lever-arm, tool-rotation and gravity-direction terms.

    NOT thread-safe: it hooks ``mujoco.mj_step`` and ``Goal1Cascade`` for the duration of the call. Noise
    off, no actuation delay, nominal friction, no encoder, no rate guard. SIM ONLY."""
    import mujoco
    from tools.diagnostics import pendulum_goal1_cascade_sim as g1sim

    arm_q = np.asarray(arm_q, dtype=np.float64).reshape(6)
    h = float(heading_rad) if line else 0.0
    u = np.array([math.cos(h), math.sin(h), 0.0])
    rec = {k: [] for k in ("t", "tcp", "piv", "tau", "rot", "phi")}
    acmd: list = []
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "/pendulum_hinge")
    if jid < 0:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "pendulum_hinge")
    dof = int(model.jnt_dofadr[jid])
    qadr = int(model.jnt_qposadr[jid])
    bid = int(model.jnt_bodyid[jid])
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, _SITE)
    holder: dict = {}
    real_step = mujoco.mj_step
    phi_fix = float(hanging_angle if hinge_angle is None else hinge_angle) + float(hinge_offset_rad)
    inv_model = copy.copy(model)                       # hinge passive / friction off for the inverse dynamics
    inv_model.dof_damping[dof] = 0.0
    inv_model.dof_frictionloss[dof] = 0.0
    inv_data = mujoco.MjData(inv_model)

    def hooked(m, d, *a, **k):
        if m.nv != model.nv:
            real_step(m, d, *a, **k)
            return
        d.qpos[qadr] = phi_fix                          # hold the hinge
        d.qvel[dof] = 0.0
        phi0 = float(d.qpos[qadr])
        pre_q, pre_v = d.qpos.copy(), d.qvel.copy()     # qacc after the step belongs to THIS state
        real_step(m, d, *a, **k)
        inv_data.qpos[:] = pre_q
        inv_data.qvel[:] = pre_v
        inv_data.qacc[:] = d.qacc
        inv_data.qacc[dof] = 0.0
        mujoco.mj_inverse(inv_model, inv_data)
        if "tau0" not in holder:                        # static hinge torque at the fixed angle, arm at start
            inv_data.qvel[:] = 0.0
            inv_data.qacc[:] = 0.0
            mujoco.mj_inverse(inv_model, inv_data)
            holder["tau0"] = float(inv_data.qfrc_inverse[dof])
            inv_data.qvel[:] = pre_v
            inv_data.qacc[:] = d.qacc
            inv_data.qacc[dof] = 0.0
            mujoco.mj_inverse(inv_model, inv_data)
        tau = -(float(inv_data.qfrc_inverse[dof]) - holder["tau0"])
        n = d.xmat[bid].reshape(3, 3) @ m.jnt_axis[jid]
        R = d.site_xmat[sid].reshape(3, 3).copy()          # TOOL frame (not the swinging pendulum body)
        if "R0" not in holder:
            holder["R0"] = R
            holder["n0"] = n / np.linalg.norm(n)
            holder["x0"] = d.site_xpos[sid].copy()
            holder["pivot0"] = d.xanchor[jid].copy()
            mass, com = 0.0, np.zeros(3)                   # static g-vector at the start (hanging)
            for b in range(m.nbody):
                p, hit = b, False
                while p > 0:
                    if p == bid:
                        hit = True
                        break
                    p = int(m.body_parentid[p])
                if hit and m.body_mass[b] > 0:
                    mass += m.body_mass[b]
                    com += m.body_mass[b] * d.xipos[b]
            com /= mass
            holder["g"] = -mass * np.cross(holder["n0"], com - d.xanchor[jid])
        dR = R @ holder["R0"].T
        rv = np.zeros(3)
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, dR.reshape(9))
        mujoco.mju_quat2Vel(rv, q, 1.0)
        rec["t"].append(float(d.time) - m.opt.timestep)
        rec["tcp"].append(d.site_xpos[sid].copy())
        rec["piv"].append(d.xanchor[jid].copy())
        rec["tau"].append(tau)
        rec["rot"].append(rv.copy())
        rec["phi"].append(phi0)

    def make_law(**kw):
        return _SinusoidLaw(amp_m, omega_drive, acmd, **kw)

    identity = LineTransform(k=1.0, c_x=1.0, c_l=1.0, heading_rad=h if line else None)
    duration = float(periods) * 2 * math.pi / float(omega_drive)
    with _patched(g1sim, "Goal1Cascade", make_law), _patched(mujoco, "mj_step", hooked):
        r = g1sim.run_goal1_cascade_sim(
            model, frictionloss_scale=1.0, rod_scale=1.0, mode="flip_hold", swingup={}, K=[0, 0, 0, 0],
            lqr_a_max=1.0, hanging_angle=hanging_angle, inverted_angle=inverted_angle, constants=constants,
            config_path=config_path, arm_q=arm_q, duration_s=duration, hold_s=1.0, s_switch=1.0,
            phi_switch_max_rad=1.0, v_max=1.0, guard_profile="workspace", cascade_constants=cascade_constants,
            line_frame=bool(line), line_transform=identity if line else None,
            controller_overrides=None if line else {"line_frame": {"enabled": False}})

    t = np.array(rec["t"])
    T = 2 * math.pi / omega_drive
    n_all = len(t)
    a_cmd = np.array(acmd)[:n_all]
    k_per = int(round(T / _CONTROL_DT))
    start = int(round(4 * T / _CONTROL_DT))          # drop the 2-period ramp + settle
    nwin = ((n_all - start) // k_per) * k_per
    if nwin < 2 * k_per:
        raise ValueError(f"identification window too short ({nwin} steps of {n_all}; the rollout ended early: "
                         f"guard_fired={r.get('guard_fired')} {r.get('guard_reason')})")
    sl = slice(start, start + nwin)
    tw = t[sl]

    def Y(y):
        return _phasor(tw, np.asarray(y)[sl], omega_drive)

    tcp = np.array(rec["tcp"])
    piv = np.array(rec["piv"])
    rot = np.array(rec["rot"])
    tcp_u = (tcp - tcp[0]) @ u
    Ya = Y(a_cmd)
    Ytau = Y(rec["tau"])
    Yacc_piv = -omega_drive ** 2 * np.array([Y(piv[:, i]) for i in range(3)])
    Yacc_piv_u = complex(Yacc_piv @ u)
    Yacc_tcp_u = -omega_drive ** 2 * Y(tcp_u)
    Ytcp_pos_u = Y(tcp_u)
    Yrot_n = complex(np.array([Y(rot[:, i]) for i in range(3)]) @ holder["n0"])
    Qpred = complex(Yacc_piv @ holder["g"])
    c_eff = Ytau / Ya
    return {
        "arm": "line" if line else "base", "omega": float(omega_drive), "amp": float(amp_m),
        "guard_fired": bool(r.get("guard_fired")), "guard_reason": r.get("guard_reason"), "n_steps": n_all,
        "c_eff": c_eff, "c_eff_pivot": Ytau / Yacc_piv_u, "c_trans": Qpred / Ya, "c_rot": c_eff - Qpred / Ya,
        "acc_ratio_tcp": Yacc_tcp_u / Ya, "acc_ratio_pivot": Yacc_piv_u / Ya,
        "pivot_lateral_frac": float(np.linalg.norm(Yacc_piv - Yacc_piv_u * u) / max(abs(Yacc_piv_u), 1e-12)),
        "rot_about_hinge_per_m": Yrot_n / Ytcp_pos_u,
        "pivot_offset_world": (holder["pivot0"] - holder["x0"]).tolist(),
        "pivot_offset_along_u": float((holder["pivot0"] - holder["x0"]) @ u),
        "g_static_dot_u": float(holder["g"] @ u), "tcp_amp_m": float(abs(Ytcp_pos_u)),
        "hinge_axis": holder["n0"].tolist(), "heading_deg": math.degrees(h),
    }


def check_reference_pose(arm_q, ref_arm_q, heading_rad: float, ref_heading_rad: float) -> dict:
    """Refuse (ValueError) a start pose that is not the pose the law was fitted at: any joint more than
    ``REF_POSE_TOL_RAD`` off, or the line heading more than ``MAX_HEADING_DEG`` off the heading at the
    reference pose. Returns the numbers for the record."""
    dq = float(np.max(np.abs(np.asarray(arm_q, dtype=np.float64).reshape(6)
                             - np.asarray(ref_arm_q, dtype=np.float64).reshape(6))))
    dh = math.degrees(abs((float(heading_rad) - float(ref_heading_rad) + math.pi) % (2 * math.pi) - math.pi))
    if dq > REF_POSE_TOL_RAD:
        raise ValueError(f"start pose is {dq:.4f} rad (max joint) from the pose the law was fitted at "
                         f"(params bundle arm_q); tolerance {REF_POSE_TOL_RAD} rad; refusing")
    if dh > MAX_HEADING_DEG:
        raise ValueError(f"line heading {math.degrees(heading_rad):.2f} deg differs by {dh:.2f} deg from the "
                         f"heading at the law's fitted pose ({math.degrees(ref_heading_rad):.2f} deg); "
                         f"tolerance {MAX_HEADING_DEG} deg; refusing")
    return {"max_joint_diff_rad": dq, "heading_diff_deg": dh}


_REF_CACHE: dict = {}


def identify_effective_line_transform(model, arm_q, hanging_angle: float, heading_rad: float, *,
                                      inverted_angle: float, constants, config_path,
                                      ref_arm_q=None, cascade_constants: dict | None = None,
                                      amp_m: float = DEFAULT_AMP_M, omega: float | None = None,
                                      periods: float = DEFAULT_PERIODS, hinge_at: str = "hanging",
                                      hinge_offset_rad: float = 0.0) -> IdentifiedLineTransform:
    """Identify ``k = Re(c_ref,eff / c_L,eff)`` in a short deterministic closed-loop sim.

    ``c_L,eff``: line X at ``arm_q`` (the start pose, heading ``heading_rad``). ``c_ref,eff``: base X at
    ``ref_arm_q`` = the pose the LAW WAS FITTED AT (the params bundle's arm_q; default ``arm_q``). c_X depends
    on the pan angle and c_L does not, so the reference must be the fitted pose, not the start pose. With
    ``ref_arm_q`` given, the start pose is refused when any joint is > 0.03 rad or the heading > 2 deg off it.
    ``config_path`` is the LINE-frame stage/sim config (the base-X run is the same file with
    ``controller.line_frame`` forced off). ``omega`` (rad/s): drive frequency (callers pass the params
    bundle's ``constants.omega``; default the model's natural frequency); ``amp_m`` the TCP amplitude (0.06 m).
    ``hinge_at``: the equilibrium the hinge is held at during identification ("hanging", the default and the
    value used, or "inverted" for the comparison). The base-X run is cached per process. Raises ``ValueError`` on every refusal. SIM ONLY."""
    t0 = time.monotonic()
    from tools.diagnostics import pendulum_goal1_cascade_sim as g1sim

    arm_q = np.asarray(arm_q, dtype=np.float64).reshape(6)
    w = float(constants.omega_natural_radps if omega is None else omega)
    ref_q = arm_q if ref_arm_q is None else np.asarray(ref_arm_q, dtype=np.float64).reshape(6)
    ref_info = None
    if ref_arm_q is not None:
        ref_info = check_reference_pose(arm_q, ref_q, heading_rad, start_reach_heading_rad(model, ref_q))
    hang_ref, inv_ref = ((hanging_angle, inverted_angle) if ref_arm_q is None
                         else g1sim.resolve_equilibria(model, ref_q))
    static = compute_line_transform(model, arm_q, hanging_angle, heading_rad, ref_arm_q=ref_q)
    if hinge_at not in ("hanging", "inverted"):
        raise ValueError(f"hinge_at must be 'hanging' or 'inverted'; got {hinge_at!r}")
    hinge_ref = hang_ref if hinge_at == "hanging" else inv_ref
    hinge_line = hanging_angle if hinge_at == "hanging" else inverted_angle
    key = (hinge_at, float(hinge_offset_rad), tuple(np.round(ref_q, 5)), round(float(hang_ref), 6), model_fingerprint(model),
           str(Path(config_path).resolve()), round(float(amp_m), 6), round(w, 6), float(periods))
    if key not in _REF_CACHE:
        _REF_CACHE[key] = run_sinusoid_drive(
            model, ref_q, hang_ref, inv_ref, constants, config_path, line=False, heading_rad=0.0,
            omega_drive=w, amp_m=float(amp_m), periods=float(periods), cascade_constants=cascade_constants,
            hinge_angle=hinge_ref, hinge_offset_rad=hinge_offset_rad)
    base_run = _REF_CACHE[key]
    line_run = run_sinusoid_drive(
        model, arm_q, hanging_angle, inverted_angle, constants, config_path, line=True,
        heading_rad=float(heading_rad), omega_drive=w, amp_m=float(amp_m), periods=float(periods),
        cascade_constants=cascade_constants, hinge_angle=hinge_line, hinge_offset_rad=hinge_offset_rad)
    runs = {"base": base_run, "line": line_run}
    guards = [f"{a}: {r['guard_reason']}" for a, r in runs.items() if r["guard_fired"]]
    reference = {"ref_arm_q": [float(v) for v in ref_q], "start_arm_q": [float(v) for v in arm_q],
                 "base_x_run_at": "ref_arm_q", "line_x_run_at": "start_arm_q", "hinge_held_at": hinge_at,
                 "hinge_angle_base_rad": float(hinge_ref), "hinge_angle_line_rad": float(hinge_line),
                 **(ref_info or {})}
    return line_transform_from_effective_couplings(
        base_run["c_eff"], line_run["c_eff"], static, reference=reference,
        c_trans_x=base_run["c_trans"], c_trans_l=line_run["c_trans"], amp_m=float(amp_m), omega=w,
        periods=float(periods), wall_time_s=time.monotonic() - t0, guards=guards)


# ------------------------------------------------------------------------------------ cache + start-pose entry
_IDENT_CACHE: dict = {}


def model_fingerprint(model) -> str:
    """Cheap identity of the plant the identification ran on (masses, inertias, friction, damping, axes)."""
    h = hashlib.sha1()
    for arr in (model.body_mass, model.body_inertia, model.dof_frictionloss, model.dof_damping, model.jnt_axis):
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()[:16]


def identify_effective_line_transform_cached(model, arm_q, hanging_angle: float, heading_rad: float, *,
                                             config_path, cache: dict | None = None, **kw):
    """Same as ``identify_effective_line_transform``; memoised per process on (rounded arm_q, heading,
    plant fingerprint, config path, drive) because identification at one start pose is deterministic."""
    cache = _IDENT_CACHE if cache is None else cache
    key = (tuple(np.round(np.asarray(arm_q, dtype=np.float64).reshape(6), 5)), round(float(heading_rad), 6),
           round(float(hanging_angle), 6), model_fingerprint(model), str(Path(config_path).resolve()),
           round(float(kw.get("amp_m", DEFAULT_AMP_M)), 6),
           None if kw.get("omega") is None else round(float(kw["omega"]), 6),
           float(kw.get("periods", DEFAULT_PERIODS)),
           None if kw.get("ref_arm_q") is None else tuple(np.round(np.asarray(kw["ref_arm_q"], dtype=np.float64), 5)))
    if key not in cache:
        cache[key] = identify_effective_line_transform(
            model, arm_q, hanging_angle, heading_rad, config_path=config_path, **kw)
    return cache[key]


def identify_line_transform_at_start(arm_q, heading_rad: float, *, config_path, ref_arm_q=None,
                                     omega: float | None = None, asset: str | None = "realrod",
                                     amp_m: float = DEFAULT_AMP_M,
                                     periods: float = DEFAULT_PERIODS) -> IdentifiedLineTransform:
    """Real-stage entry: build the realrod rig at ``arm_q`` (model, equilibria, constants) and identify there.
    ``ref_arm_q``: the params bundle's arm_q (the pose the law was fitted at). ``omega``: the bundle's
    ``constants.omega`` (the drive frequency)."""
    if asset not in (None, "realrod"):
        raise ValueError(f"line-transform identification supports the realrod asset only; calibration asset={asset!r}")
    from tools.diagnostics import pendulum_goal1_cascade_sim as g1sim

    rig = g1sim.make_rig(arm_q=np.asarray(arm_q, dtype=np.float64).reshape(6))
    return identify_effective_line_transform(
        rig["model"], rig["arm_q"], rig["hanging_angle"], float(heading_rad), inverted_angle=rig["inverted_angle"],
        constants=rig["constants"], config_path=config_path, ref_arm_q=ref_arm_q, omega=omega, amp_m=amp_m,
        periods=periods)
