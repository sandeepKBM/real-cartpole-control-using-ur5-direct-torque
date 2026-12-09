"""Sim harness for the pure-numpy ``Goal1Cascade`` law with encoder emulation.

``run_goal1_cascade_sim`` is the MuJoCo loop of
``pendulum_flip_catch_hold.run_flip_catch_hold`` with the law replaced by
``controller_core.cartpole.goal1_cascade.Goal1Cascade``. With ``encoder=None``
the law sees TRUTH (hinge qpos/qvel) and the result is bit-identical to the
reference (parity test). With an ``encoder`` dict the law sees theta/thetadot
reconstructed from an emulated AMT22 chain:

  * hinge angle sampled at ``rate_hz`` (1 kHz) with a phase offset vs the 500 Hz
    control tick (cubic-Hermite interpolation of the 500 Hz truth history),
  * quantised to ``bits`` (14) -> integer unwrapped counts, physical direction
    ``sign`` and zero offset error ``zero_error_deg`` (calibration believes the
    hanging zero is ``zero_error_deg`` away from the truth); the calibration may
    additionally assume the wrong sign (``cal_sign``),
  * dropout probability per sample (lost line),
  * a delivery FIFO: arrival = sample time + latency_ms + U(0, jitter_ms),
    kept monotone (serial preserves order),
  * velocity from ``CausalLSSlope(n, order)`` over (sample time, counts), mapped
    through ``PendulumCalibration``.
The law at each control tick uses the newest DELIVERED sample (no extrapolation).
Cart x / v_cart come from the (truth) TCP state, as RTDE would supply.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import dataclasses
import json
import math
import os
import sys
import time as _time
from pathlib import Path

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from controller_core.cartpole.goal1_cascade import Goal1Cascade  # noqa: E402
from controller_core.cartpole.flip_hold_supervisor import wrap_pi  # noqa: E402
from controller_core.cartpole.real_contracts import (  # noqa: E402
    PendulumCalibration, RAD_PER_COUNT,
)
from controller_core.cartpole.velocity_estimators import CausalLSSlope  # noqa: E402
from controller_core.cartpole.state_predictor import PendulumDelayPredictor  # noqa: E402
from controller_core.workspace_points import PendulumGeometry, WorkspacePointModel  # noqa: E402
from controller_core.workspace_volume import anchor_volume_from_points  # noqa: E402
from simulation.ur5e_pendulum_compose import (  # noqa: E402
    REALROD_PENDULUM_XML, compose_ur5e_pendulum_model, derive_pendulum_constants,
)
from simulation.ur5e_mujoco_torque import (  # noqa: E402
    build_initial_state_and_adapter, build_mujoco_state, orientation_error_vec_wxyz,
)
from tools.diagnostics.pendulum_swingup_energy_shaping import (  # noqa: E402
    CONTROL_DT, RATE_HZ, load_config, resolve_equilibria, write_output_json,
)
from tools.diagnostics.pendulum_lqr_cascade import V_MAX_MPS  # noqa: E402

ARM_Q_W2NEG90 = (-2.3688, -2.1801, -1.8838, -0.7962, -1.5707963, 0.0206)
STOCK_CONFIG = REPO_ROOT / "config" / "ur5e_mujoco_torque_osc_tuned_friction_ff.yaml"

# Validated Goal 1 operating point (pinned in tests/mujoco/test_pendulum_flip_catch_hold.py).
SWINGUP = {
    "k_e": 277.74847428550635,
    "a_max": 7.143658540857182,
    "k_pos": 15.796749462795152,
    "k_vel": 8.179516700671257,
    "kick_amplitude_m": 0.1456982428474961,
    "kick_duration_s": 0.5951500761596191,
}
LQR_K = [-28.16284809807168, -100.16678005882562, 937.3280395379477, 53.96090342281156]
LQR_A_MAX = 9.992347443544016

# Damp gains chosen from the 2026-11-30 sweep (k_damp 0..10, 0.5 rad hanging swing, truth
# sensing): |u| <= a_max = 0.15 m/s^2 by clipping, max |x-x0| = 12.1 mm <= 15 mm.
DAMP_GAINS = {"k_damp": 1.0, "a_max": 0.15, "k_pos": 30.0, "k_vel": 12.0}

REALISTIC_ENCODER = {
    "bits": 14, "rate_hz": 1000.0, "phase_s": None,  # None -> U(0, 1 sample period) per seed
    "latency_ms": 2.0,
    "jitter_ms": 0.5, "dropout": 0.001, "ls_n": 8, "ls_order": 1,
    "zero_error_deg": 0.0, "sign": 1, "cal_sign": 1,
    "extrapolate_ms": 0.0,  # optional latency compensation: theta += thetadot * this
}

_JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
           "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]


def make_rig(pendulum_xml=REALROD_PENDULUM_XML, arm_q=ARM_Q_W2NEG90) -> dict:
    model = compose_ur5e_pendulum_model(pendulum_xml=str(pendulum_xml))
    arm_q = np.asarray(arm_q, dtype=np.float64)
    hanging, inverted = resolve_equilibria(model, arm_q)
    return {"model": model, "hanging_angle": hanging, "inverted_angle": inverted,
            "constants": derive_pendulum_constants(model, arm_q), "arm_q": arm_q}


def make_predictor(model, arm_q, hanging_angle: float, constants) -> PendulumDelayPredictor:
    """Predictor constants from the compiled model: ``c_cart`` MEASURED (hinge force per
    unit world-X pivot accel at hanging), damping/frictionloss read off the hinge dof."""
    from tools.diagnostics.pendulum_swingup_energy_shaping import measure_pivot_coupling
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "/pendulum_hinge")
    dof = int(model.jnt_dofadr[jid])
    return PendulumDelayPredictor(
        hanging_angle=hanging_angle, i_pivot=float(constants.i_pivot_kgm2),
        mgr=float(constants.mgr_nm),
        c_cart=measure_pivot_coupling(model, arm_q, hanging_angle, [1.0, 0.0, 0.0]),
        b_visc=float(model.dof_damping[dof]), coulomb=float(model.dof_frictionloss[dof]))


class EncoderEmulator:
    """Truth (500 Hz tick) -> delivered quantised samples -> (theta, thetadot) seen."""

    Z0 = 8000  # arbitrary true unwrapped count at hanging

    def __init__(self, cfg: dict, *, hanging_angle: float, inverted_angle: float,
                 seed: int, theta0: float, thetadot0: float):
        c = dict(REALISTIC_ENCODER)
        c.update(cfg)
        self.c = c
        if int(c["bits"]) != 14:
            raise ValueError("only the 14-bit AMT22 contract mapping is supported")
        self.rpc = 2.0 * math.pi / float(2 ** int(c["bits"]))
        self.hang = float(hanging_angle)
        self.sign = int(c["sign"])
        self.period = 1.0 / float(c["rate_hz"])
        self.rng = np.random.default_rng(int(seed))
        delta = int(round(math.radians(float(c["zero_error_deg"])) / self.rpc))
        # Calibration uses the contract mapping (always at the contract's RAD_PER_COUNT
        # for 14 bit); for other bit depths the harness scales rate through rpc.
        self.cal = PendulumCalibration(
            zero_counts=self.Z0 + delta, sign=int(c["cal_sign"]),
            hanging_angle_sim=self.hang, inverted_angle_sim=float(inverted_angle),
            asset="sim", arm_q=[0.0] * 6, source="encoder_emulator")
        self.est = CausalLSSlope(int(c["ls_n"]), int(c["ls_order"]))
        self.next_j = 0           # index of next 1 kHz sample to generate
        self.phase = (float(self.rng.random() * self.period) if c["phase_s"] is None
                      else float(c["phase_s"]))
        self.last_arrival = -1e9
        self.pending = []         # list of (arrival, t_sample, counts) in order
        self.latest_counts = None
        self.latest_rate = None
        self.n_dropped = 0
        self.n_delivered = 0
        self._prev = None         # (T, theta, thd) at previous tick
        # Pre-roll: constant-velocity extrapolation to t<0 so the window is full at t=0.
        pre = 0.03
        self._pre = (theta0, thetadot0, pre)
        self.next_j = -int(math.ceil((pre - self.phase) / self.period))
        self._prev = (0.0, theta0, thetadot0)
        self._emit_until_pre(0.0)

    def _counts(self, theta: float) -> int:
        return int(round(self.sign * (theta - self.hang) / self.rpc)) + self.Z0

    def _enqueue(self, t_s: float, theta: float) -> None:
        if self.rng.random() < float(self.c["dropout"]):
            self.n_dropped += 1
            return
        lat = float(self.c["latency_ms"]) * 1e-3
        jit = float(self.c["jitter_ms"]) * 1e-3
        arr = t_s + lat + (self.rng.random() * jit if jit > 0 else 0.0)
        arr = max(arr, self.last_arrival)
        self.last_arrival = arr
        self.pending.append((arr, t_s, self._counts(theta)))

    def _emit_until_pre(self, t_end: float) -> None:
        th0, td0, _ = self._pre
        while True:
            tj = self.phase + self.next_j * self.period
            if tj > 0.0:
                break
            self._enqueue(tj, th0 + td0 * tj)
            self.next_j += 1

    def tick(self, t: float, theta: float, thetadot: float) -> tuple[float, float]:
        """Advance to control tick time ``t`` given the TRUE state there; return
        the (theta, thetadot) the law sees (SIM frame, via the calibration)."""
        T0, th0, td0 = self._prev
        if t > T0:
            h = t - T0
            while True:
                tj = self.phase + self.next_j * self.period
                if tj > t:
                    break
                if tj > T0:
                    u = (tj - T0) / h
                    h00 = 2 * u**3 - 3 * u**2 + 1
                    h10 = u**3 - 2 * u**2 + u
                    h01 = -2 * u**3 + 3 * u**2
                    h11 = u**3 - u**2
                    th = h00 * th0 + h10 * h * td0 + h01 * theta + h11 * h * thetadot
                    self._enqueue(tj, th)
                self.next_j += 1
        self._prev = (t, theta, thetadot)
        k = 0
        while k < len(self.pending) and self.pending[k][0] <= t:
            _, ts, cnt = self.pending[k]
            r = self.est.update(ts, cnt)
            self.latest_counts = cnt
            self.latest_rate = r
            self.n_delivered += 1
            k += 1
        del self.pending[:k]
        if self.latest_counts is None:
            return theta, thetadot  # nothing delivered yet (pre-roll should prevent this)
        th_seen = self.cal.theta_sim(float(self.latest_counts))
        td_seen = 0.0 if self.latest_rate is None else self.cal.thetadot_sim(self.latest_rate)
        td_seen *= (RAD_PER_COUNT / self.rpc)
        th_seen += td_seen * float(self.c.get("extrapolate_ms", 0.0)) * 1e-3
        return th_seen, td_seen


# ----------------------- real-arm conditions (WP3, 2026-12-03) ---------------------
#
# Everything below is ADDITIVE: with every new knob at its default the rollout is
# bit-identical to the pre-WP3 harness (tests/mujoco/test_goal1_cascade_sim_conditions.py,
# fixture generated from the unmodified harness).

_BUNDLE_SCHEMA_KEYS = ("constants", "swingup", "lqr", "switch")


def _numeric_only(d: dict) -> dict:
    """Drop non-numeric annotation keys (e.g. 'provenance'); same rule as
    ``hardware.pendulum_osc_transport._numeric`` (re-stated here because hardware/ is
    not imported by sim tooling)."""
    return {k: v for k, v in d.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}


def params_bundle_kwargs(bundle: dict | str | Path) -> dict:
    """Map a ``config/real_pendulum_goal1_params.json`` bundle to ``run_goal1_cascade_sim``
    kwargs, using the SAME fields ``hardware.pendulum_osc_transport.cascade_factory_from_params``
    feeds ``Goal1Cascade`` (swingup, lqr.K/a_max/v_max, switch.s_switch/phi_switch_max_rad,
    damp, constants).

    Returned keys: ``swingup, K, lqr_a_max, v_max, s_switch, phi_switch_max_rad, damp,
    cascade_constants``, plus ``estimator`` ({"n","order"}, NOT a run_goal1_cascade_sim
    kwarg: the caller maps it onto the encoder's ls_n/ls_order) and ``bundle_angles``
    (hanging/inverted angle the bundle assumes; informational, the plant's own
    equilibria are used for sim). Plain python (picklable, JSON-able)."""
    src = None
    if not isinstance(bundle, dict):
        src = str(bundle)
        bundle = json.loads(Path(bundle).read_text(encoding="utf-8"))
    missing = [k for k in _BUNDLE_SCHEMA_KEYS if k not in bundle]
    if missing:
        raise ValueError(f"params bundle missing sections {missing}")
    c, lqr, sw = bundle["constants"], bundle["lqr"], bundle["switch"]
    out = {
        "swingup": _numeric_only(bundle["swingup"]),
        "K": [float(v) for v in lqr["K"]],
        "lqr_a_max": float(lqr["a_max"]),
        "v_max": float(lqr["v_max"]),
        "s_switch": float(sw["s_switch"]),
        "phi_switch_max_rad": float(sw["phi_switch_max_rad"]),
        "damp": None if bundle.get("damp") is None else _numeric_only(bundle["damp"]),
        "cascade_constants": {k: float(c[k]) for k in ("omega", "i_pivot", "mgr", "e_top")},
        "estimator": (None if bundle.get("estimator") is None
                      else {"n": int(bundle["estimator"]["n"]),
                            "order": int(bundle["estimator"]["order"])}),
        "bundle_angles": {"hanging_angle_sim": float(bundle["hanging_angle_sim"]),
                          "inverted_angle_sim": float(bundle["inverted_angle_sim"])},
    }
    if src is not None:
        import hashlib
        out["bundle_source"] = {"path": src,
                                "sha256": hashlib.sha256(Path(src).read_bytes()).hexdigest()}
    return out


def split_bundle_kwargs(pk: dict) -> tuple[dict, dict | None]:
    """(kwargs for run_goal1_cascade_sim, estimator or None) from ``params_bundle_kwargs``."""
    run_kw = {k: v for k, v in pk.items() if k not in ("estimator", "bundle_angles")}
    bs = run_kw.pop("bundle_source", None)
    if bs is not None:
        run_kw["conditions_extra"] = {"params_bundle": bs,
                                      "bundle_angles": pk.get("bundle_angles")}
    return run_kw, pk.get("estimator")


def load_workspace_volume_yaml(path: str | Path) -> dict:
    """Read a YAML file with a top-level ``workspace_volume:`` mapping
    (``frame``/``margin_m``/``planes`` as in ``controller_core.workspace_volume``)."""
    import yaml
    doc = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or not isinstance(doc.get("workspace_volume"), dict):
        raise ValueError(f"{path}: needs a top-level 'workspace_volume:' mapping")
    return doc["workspace_volume"]


_PENDULUM_ROD_BODIES = ("pendulum_hub", "pendulum_rod")


def _pendulum_body_ids(model) -> list[int]:
    ids = []
    for base in _PENDULUM_ROD_BODIES:
        for name in (f"/{base}", base):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid >= 0:
                ids.append(bid)
                break
        else:
            raise ValueError(f"pendulum body {base!r} not found in model")
    return ids


@contextlib.contextmanager
def perturbed_model(model, *, frictionloss_scale: float = 1.0, rod_scale: float = 1.0,
                    frictionloss_scale_joints=None, damping_scale_joints=None,
                    nominal_out: dict | None = None):
    """Temporarily perturb ``model`` IN PLACE (the rig's model is shared across rollouts in a
    process, so restoration is part of the contract; done in ``finally``).

    * ``frictionloss_scale``: multiplies ``model.dof_frictionloss`` of the 6 ARM joints only
      (the hinge keeps its measured friction). Scales stiction the controller's friction
      feedforward (if on, it uses its own config constants) does not see.
    * ``rod_scale``: scales ``body_mass`` AND ``body_inertia`` of ``pendulum_hub`` and
      ``pendulum_rod`` together (== a density scale of the 0.12 m realrod). Chosen as the
      cleanest single knob: it moves ``mgr`` and ``I_pivot`` by exactly ``rod_scale`` while
      leaving ``omega = sqrt(mgr/I)`` and the geometry (tip z, hinge) unchanged, so it stresses
      the energy law / E_top calibration and the pivot reaction load on the arm, NOT the LQR's
      omega.

    What the arm's gravity feedforward sees under a rod perturbation: by default (``gravity_feedforward_model: live``) the adapter adds MuJoCo ``qfrc_bias``
    of the PERTURBED plant, so the feedforward tracks the true rod mass and a ``rod_scale`` world
    tests NO mass-identification error (``gravity_source: pinocchio`` is not consulted: the state
    already carries ``gravity_torque``). To get a real mismatch pass ``nominal_out={}``: it is filled
    with ``nominal_out["model"]`` = a deep copy of ``model`` taken on entry, BEFORE any perturbation,
    and the rollout builds its states with ``gravity_model=nominal_out["model"]``
    (``gravity_feedforward_model: nominal``). Nominal = the model as it was on entry (arm + tool +
    unperturbed rod, evaluated at the measured joint and hinge angles)."""
    fs = float(frictionloss_scale)
    rs = float(rod_scale)
    if fs <= 0.0 or rs <= 0.0:
        raise ValueError("frictionloss_scale and rod_scale must be > 0")
    saved_fric = None
    saved_damp = None
    saved_rod = None
    arm_dofs = None
    bids = None
    fj = None if frictionloss_scale_joints is None else np.asarray(frictionloss_scale_joints, float).reshape(6)
    dj = None if damping_scale_joints is None else np.asarray(damping_scale_joints, float).reshape(6)
    fj = None if fj is not None and np.all(fj == 1.0) else fj
    dj = None if dj is not None and np.all(dj == 1.0) else dj
    try:
        if nominal_out is not None:
            nominal_out["model"] = copy.deepcopy(model)
        if fs != 1.0 or fj is not None or dj is not None:
            arm_dofs = [int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)])
                        for n in _JOINTS]
        if fs != 1.0 or fj is not None:
            saved_fric = model.dof_frictionloss[arm_dofs].copy()
            model.dof_frictionloss[arm_dofs] = saved_fric * fs * (1.0 if fj is None else fj)
        if dj is not None:
            saved_damp = model.dof_damping[arm_dofs].copy()
            model.dof_damping[arm_dofs] = saved_damp * dj
        if rs != 1.0:
            bids = _pendulum_body_ids(model)
            saved_rod = [(model.body_mass[b].copy(), model.body_inertia[b].copy()) for b in bids]
            for b in bids:
                model.body_mass[b] = model.body_mass[b] * rs
                model.body_inertia[b] = model.body_inertia[b] * rs
        yield model
    finally:
        if saved_fric is not None:
            model.dof_frictionloss[arm_dofs] = saved_fric
        if saved_damp is not None:
            model.dof_damping[arm_dofs] = saved_damp
        if saved_rod is not None:
            for b, (m, i) in zip(bids, saved_rod):
                model.body_mass[b] = m
                model.body_inertia[b] = i


# ------------------ stage gain schedule + stage rate guards (WP7 arm A, 2026-12-03) -------------
#
# ADDITIVE: every knob below defaults to None/False and then the rollout is bit-identical to the
# pre-WP7 harness (tests/mujoco/test_goal1_catch_schedule.py).

#: Inner-loop gains a catch schedule may move. The translational six are the primary set.
#: CATCH_LOWER_ONLY_FIELDS (rotation / posture / joint damping / wrist-orientation PD) are also
#: accepted because a hold with tuned_v2's values was measured to fail even with truth sensing and
#: zero delay (outputs/goal1_catchsched_2026-12-03/fullcatch_probe.json). CAUTION: tuned_v2 raised
#: those gains to kill a REAL ~40 Hz rotation/vz oscillation the sim cannot reproduce, so lowering
#: them in the catch is a sim-to-real risk this harness cannot evaluate. ``kp_rot_wrist`` /
#: ``kd_rot_wrist`` are not in ``set_gains``; they are plain cfg fields read on every compute()
#: and are assigned directly (as lambda_diagonal_shaping is).
CATCH_XYZ_FIELDS = ("kp_x", "kd_x", "kp_y", "kd_y", "kp_z", "kd_z")
CATCH_LOWER_ONLY_FIELDS = ("kp_rot", "kd_rot", "kp_posture", "kd_posture", "kd_joint",
                           "kp_rot_wrist", "kd_rot_wrist")
_CATCH_CFG_ONLY_FIELDS = ("kp_rot_wrist", "kd_rot_wrist")
CATCH_GAIN_FIELDS = CATCH_XYZ_FIELDS + CATCH_LOWER_ONLY_FIELDS
CATCH_BLEND_SHAPES = ("linear", "smooth")


def blend_weight(t_since_switch_s: float, blend_s: float, shape: str = "linear") -> float:
    """Weight of the CATCH gains, 0 -> 1 over ``blend_s`` from the LQR switch.

    ``blend_s <= 0`` = hard switch (weight 1 from the switch tick on). ``linear``: u; ``smooth``:
    smoothstep 3u^2 - 2u^3 (zero slope at both ends)."""
    if shape not in CATCH_BLEND_SHAPES:
        raise ValueError(f"blend shape must be one of {CATCH_BLEND_SHAPES}; got {shape!r}")
    if float(blend_s) <= 0.0:
        return 1.0
    u = min(max(float(t_since_switch_s) / float(blend_s), 0.0), 1.0)
    return u if shape == "linear" else u * u * (3.0 - 2.0 * u)


CATCH_BLEND_METHODS = ("torque_blend", "gain_interp")


def validated_catch_schedule(sched: dict) -> dict:
    """Normalise a catch schedule: ``{"gains": {subset of CATCH_GAIN_FIELDS: float},
    "lambda_diagonal_shaping": bool | None, "blend_s": float >= 0, "blend_shape": str,
    "method": "torque_blend" | "gain_interp"}``. Unknown keys / gain names raise (a silently
    dropped key is the failure mode CLAUDE.md s7 warns about)."""
    allowed = {"gains", "lambda_diagonal_shaping", "blend_s", "blend_shape", "method"}
    unknown = set(sched) - allowed
    if unknown:
        raise ValueError(f"catch schedule: unknown keys {sorted(unknown)}")
    gains = dict(sched.get("gains") or {})
    bad = set(gains) - set(CATCH_GAIN_FIELDS)
    if bad:
        raise ValueError(f"catch schedule: gains not schedulable here {sorted(bad)}; "
                         f"allowed {CATCH_GAIN_FIELDS}")
    out_g = {}
    for k, v in gains.items():
        v = float(v)
        if not (math.isfinite(v) and v >= 0.0):
            raise ValueError(f"catch schedule: {k} must be finite and >= 0; got {v!r}")
        out_g[k] = v
    blend_s = float(sched.get("blend_s", 0.0))
    if not (math.isfinite(blend_s) and blend_s >= 0.0):
        raise ValueError(f"catch schedule: blend_s must be finite and >= 0; got {blend_s!r}")
    shape = str(sched.get("blend_shape", "linear"))
    if shape not in CATCH_BLEND_SHAPES:
        raise ValueError(f"catch schedule: blend_shape must be one of {CATCH_BLEND_SHAPES}")
    method = str(sched.get("method", "torque_blend"))
    if method not in CATCH_BLEND_METHODS:
        raise ValueError(f"catch schedule: method must be one of {CATCH_BLEND_METHODS}")
    lds = sched.get("lambda_diagonal_shaping")
    return {"gains": out_g, "lambda_diagonal_shaping": None if lds is None else bool(lds),
            "blend_s": blend_s, "blend_shape": shape, "method": method}


def _apply_catch_set(controller, sched: dict, gains: dict | None = None) -> None:
    g = dict(sched["gains"] if gains is None else gains)
    for k in _CATCH_CFG_ONLY_FIELDS:
        if k in g:
            setattr(controller.cfg, k, float(g.pop(k)))
    if g:
        controller.set_gains(g)
    if sched["lambda_diagonal_shaping"] is not None:
        controller.cfg.lambda_diagonal_shaping = bool(sched["lambda_diagonal_shaping"])


class _TorqueBlendController:
    """Stand-in for ``adapter.controller`` during a torque blend: both controllers compute on the
    same robot state; the returned output is the CATCH controller's with
    ``tau = (1 - w) tau_swingup + w tau_catch``."""

    def __init__(self, base, catch, sched: "CatchGainScheduler"):
        self.base, self.catch, self.sched = base, catch, sched
        self.cfg = catch.cfg

    def compute(self, robot_state):
        w = self.sched.w
        o_c = self.catch.compute(robot_state)
        if w is None or w >= 1.0:
            return o_c
        o_b = self.base.compute(robot_state)
        tau = (1.0 - w) * np.asarray(o_b.tau, float) + w * np.asarray(o_c.tau, float)
        import dataclasses
        return dataclasses.replace(o_c, tau=tau) if dataclasses.is_dataclass(o_c) else o_c


class CatchGainScheduler:
    """Moves the inner loop from the swing-up gain set to the catch set at the LQR switch, with
    no controller_core change. Two methods (``schedule["method"]``):

    * ``torque_blend`` (default): at the switch tick a SECOND controller instance is made
      (``copy.deepcopy`` of the live one, so posture anchor / hold reference / filter state are
      the same) and given the catch set (gains via its public ``set_gains()``,
      ``lambda_diagonal_shaping`` by assigning ``cfg.lambda_diagonal_shaping``). During the blend
      both compute on the same state and the commanded torque is ``(1-w) tau_A + w tau_B``; at
      ``w = 1`` the adapter's controller IS the catch instance and the swing-up one is dropped.
      Bumpless for the bool too.
    * ``gain_interp``: ONE controller; the 6 gains interpolated with ``set_gains()`` each tick;
      the bool cannot be interpolated and flips on the switch tick (start of the blend).
    """

    def __init__(self, adapter, schedule: dict):
        controller = adapter.controller
        if not hasattr(controller, "set_gains") or not hasattr(controller, "cfg"):
            raise TypeError(f"{type(controller).__name__} has no set_gains()/cfg: catch schedule "
                            "needs the impedance controller")
        self.adapter = adapter
        self.ctrl = controller
        self.s = validated_catch_schedule(schedule)
        self.base = {k: float(getattr(controller.cfg, k)) for k in self.s["gains"]}
        self.base_lds = bool(getattr(controller.cfg, "lambda_diagonal_shaping", False))
        self.t_switch: float | None = None
        self.w: float | None = None
        self.n_set = 0
        self.catch_ctrl = None

    def target(self, w: float) -> dict:
        return {k: self.base[k] + w * (v - self.base[k]) for k, v in self.s["gains"].items()}

    def start(self, t: float) -> None:
        self.t_switch = float(t)
        if self.s["method"] == "torque_blend":
            self.catch_ctrl = copy.deepcopy(self.ctrl)
            _apply_catch_set(self.catch_ctrl, self.s)
            self.adapter.controller = _TorqueBlendController(self.ctrl, self.catch_ctrl, self)

    def apply(self, t: float) -> float | None:
        """Set the inner loop for tick ``t``; returns the catch weight (None before the switch)."""
        if self.t_switch is None:
            return None
        w = blend_weight(t - self.t_switch, self.s["blend_s"], self.s["blend_shape"])
        self.w = w
        if self.s["method"] == "gain_interp":
            _apply_catch_set(self.ctrl, self.s, self.target(w))
        elif w >= 1.0 and isinstance(self.adapter.controller, _TorqueBlendController):
            self.adapter.controller = self.catch_ctrl
        self.n_set += 1
        return w

    def live_controller(self):
        c = self.adapter.controller
        return c.catch if isinstance(c, _TorqueBlendController) else c

    def blend_steps(self) -> int:
        return int(math.ceil(self.s["blend_s"] * RATE_HZ - 1e-9))


def stage_rate_limits(config_path: str | Path, stage: str = "r3_flip_hold"):
    """``CartesianMoveLimits`` of one ``envelopes:`` stage, built by the REAL hardware parser
    (``hardware.pendulum_osc_transport.load_pendulum_osc_config(...).envelope_for(stage)``).
    Pure parsing: nothing in that path opens a connection (RTDE classes load lazily)."""
    from hardware.pendulum_osc_transport import load_pendulum_osc_config
    return load_pendulum_osc_config(Path(config_path)).envelope_for(str(stage)).move_limits


def _rotvec_from_quat_wxyz(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    if w < 0.0:
        w, x, y, z = -w, -x, -y, -z
    s = math.sqrt(x * x + y * y + z * z)
    if s < 1e-12:
        return np.zeros(3)
    ang = 2.0 * math.atan2(s, w)
    return np.array([x, y, z]) / s * ang


class SimRateGuard:
    """The PRODUCTION ``hardware.safety.CartesianMoveMonitor`` run on the sim state each tick,
    with its wall clock replaced by the sim clock (same technique as
    ``tools/analyze_state_noise_capture.replay_monitor``; the patch is scoped to each call).
    TCP point = the attachment site the Jacobian is taken at (the real loop uses the PolyScope
    TCP ~31 mm further out: ASSUMED negligible for speed/accel). Only TRIPS (``reasons``) of the
    rate / integrity guards stop the rollout; tube checks are advisories under the workspace
    profile, exactly as on the real arm."""

    def __init__(self, limits, *, state0, hard: bool = True, line_frame=None):
        import types
        import hardware.safety as hs
        self._hs = hs
        self._clock = {"ns": 0}
        self._fake = types.SimpleNamespace(monotonic_ns=lambda: self._clock["ns"])
        self.hard = bool(hard)
        self.limits = limits
        # Line frame (opt-in): the monitor's tcp_pose / Jacobian are line-frame, but the workspace volume
        # (cylinder heading aside) is checked on BASE-frame points, as the real loops do.
        self.line_frame = line_frame
        self.n_checks = 0
        self.first_trip = None
        self.max = {"tcp_speed_mps": 0.0, "tcp_accel_mps2": 0.0, "qd_hf_rms_radps": 0.0,
                    "model_measured_mismatch_m": 0.0, "abs_qd_radps": 0.0}
        self.n_advisory = 0
        with self._patched():
            self.mon = hs.CartesianMoveMonitor(limits, jacobian_available=True)
            pose0 = self._pose(state0)
            self.mon.set_start(pose0, 0, model_reference_position=np.asarray(state0.ee_pos, float),
                               start_qd=np.asarray(state0.qd, float),
                               start_jacobian=np.asarray(state0.jacobian, float),
                               nominal_dt_s=CONTROL_DT)
        # The monitor's limits carry their own volume instance. Anchor an x_line_cylinder on the
        # point this guard checks (its default {"tcp": ee_pos}) at the start state, as every real
        # loop does before its first command; no-op for plane volumes.
        vol = getattr(limits, "workspace_volume", None)
        if vol is not None:
            _p0 = state0.ee_pos_base if (line_frame is not None and state0.ee_pos_base is not None) else state0.ee_pos
            anchor_volume_from_points(vol, {"tcp": np.asarray(_p0, float)}, force=True,
                                      heading_rad=None if line_frame is None else line_frame.heading_rad)
        self.pose0 = pose0

    @contextlib.contextmanager
    def _patched(self):
        saved = self._hs.time
        self._hs.time = self._fake
        try:
            yield
        finally:
            self._hs.time = saved

    @staticmethod
    def _pose(state) -> np.ndarray:
        return np.concatenate([np.asarray(state.ee_pos, float).reshape(3),
                               _rotvec_from_quat_wxyz(state.ee_quat)])

    def check(self, state, *, t: float, target_x: float, target_x_vel: float,
              orientation_error_rad: float) -> str | None:
        """Returns the trip reason (hard mode) or None."""
        self._clock["ns"] += int(round(CONTROL_DT * 1e9))
        target = self.pose0.copy()
        target[0] = float(target_x)
        with self._patched():
            d = self.mon.check(q=np.asarray(state.q, float), qd=np.asarray(state.qd, float),
                               tcp_pose=self._pose(state), target_tcp_pose=target,
                               orientation_error_rad=float(orientation_error_rad),
                               axis_target_moving=bool(abs(float(target_x_vel)) > 1e-9),
                               dt_s=CONTROL_DT, jacobian=np.asarray(state.jacobian, float),
                               **({} if self.line_frame is None or state.ee_pos_base is None else
                                  {"workspace_points": {"tcp": np.asarray(state.ee_pos_base, float)}}))
        self.n_checks += 1
        for k in ("tcp_speed_mps", "tcp_accel_mps2", "qd_hf_rms_radps", "model_measured_mismatch_m"):
            v = d.details.get(k)
            if v is not None and math.isfinite(float(v)):
                self.max[k] = max(self.max[k], float(v))
        self.max["abs_qd_radps"] = max(self.max["abs_qd_radps"],
                                       float(np.max(np.abs(np.asarray(state.qd, float)))))
        if getattr(d, "advisories", None):
            self.n_advisory += 1
        if d.reasons:
            reason = "rate_guard: " + "; ".join(d.reasons)
            if self.first_trip is None:
                self.first_trip = {"t_s": float(t), "reason": reason}
            return reason if self.hard else None
        return None

    def skip_ticks(self, n: int) -> None:
        """A late control cycle: the sim clock advances without a check (no state was read)."""
        self._clock["ns"] += int(round(CONTROL_DT * 1e9)) * int(n)

    def summary(self) -> dict:
        lim = self.limits
        return {"limits": {"qd_max_radps": float(lim.qd_max_radps),
                           "max_tcp_speed_mps": float(lim.max_tcp_speed_mps),
                           "max_tcp_accel_mps2": float(lim.max_tcp_accel_mps2),
                           "accel_gap_cycles": int(lim.accel_gap_cycles),
                           "max_qd_hf_rms_radps": (None if lim.max_qd_hf_rms_radps is None
                                                   else float(lim.max_qd_hf_rms_radps)),
                           "tcp_rate_source": str(lim.tcp_rate_source),
                           "guard_profile": str(lim.guard_profile)},
                "hard": self.hard, "n_checks": self.n_checks, "first_trip": self.first_trip,
                "max": dict(self.max), "n_advisory_cycles": self.n_advisory}


def _merge_controller_overrides(controller_cfg: dict, overrides: dict) -> dict:
    """Deep-copy ``controller_cfg`` and apply ``overrides`` (top-level keys replace; a ``gains``
    mapping is merged key by key)."""
    out = copy.deepcopy(controller_cfg)
    for k, v in overrides.items():
        if k == "gains":
            g = dict(out.get("gains") or {})
            g.update({gk: float(gv) for gk, gv in dict(v).items()})
            out["gains"] = g
        else:
            out[k] = copy.deepcopy(v)
    return out


def run_goal1_cascade_sim(model, *, frictionloss_scale: float = 1.0, rod_scale: float = 1.0,
                          **kwargs) -> dict:
    """Run one Goal 1 cascade rollout; see ``_run_goal1_cascade_sim`` for all kwargs.

    Condition knobs (all default to the historical behaviour):
      * ``actuation_delay_steps`` (int): adapter FIFO on the controller torque.
      * ``guard_profile`` (None|"workspace"|"legacy_tube") / ``workspace_volume`` (None|dict
        section|WorkspaceVolume): override the config's ``controller.safety`` keys; the volume
        is checked on the TCP (by the monitor) AND the pendulum tip (extra point).
      * ``frictionloss_scale`` / ``rod_scale``: see ``perturbed_model`` (restored afterwards).
      * ``cascade_constants`` ({omega,i_pivot,mgr,e_top}): what the LAW believes; the plant and
        the diagnostics keep ``constants`` (truth). Used for bundle-vs-plant mismatch.
      * ``conditions_extra`` (dict): merged into ``result["conditions"]``.
    """
    gff = kwargs.pop("gravity_feedforward_model", None)
    if gff is None:   # the config's own key (mujoco.gravity_feedforward_model), default live
        gff = load_config(kwargs.get("config_path", STOCK_CONFIG))["mujoco"].get(
            "gravity_feedforward_model", "live")
    if gff not in ("live", "nominal"):
        raise ValueError(f"gravity_feedforward_model must be 'live' or 'nominal'; got {gff!r}")
    nom_out = {} if gff == "nominal" else None
    if kwargs.get("line_frame"):
        # Line mode: the transform is IDENTIFIED (closed loop, nominal plant, no noise / delay) on the
        # UNPERTURBED model, before perturbed_model() below changes friction / rod; cached per process.
        # None -> identified, "static" -> pure translation, a LineTransform -> as given.
        lt_sel = kwargs.get("line_transform")
        if lt_sel is None:
            from simulation.line_transform_model import (identify_effective_line_transform_cached,
                                                         start_reach_heading_rad)
            cc_ = kwargs.get("cascade_constants")
            _model_arm_q = np.asarray(kwargs.get("arm_q", ARM_Q_W2NEG90), dtype=np.float64).reshape(6)
            kwargs["line_transform"] = identify_effective_line_transform_cached(
                model, _model_arm_q, kwargs["hanging_angle"], start_reach_heading_rad(model, _model_arm_q),
                inverted_angle=kwargs["inverted_angle"], constants=kwargs["constants"],
                config_path=kwargs.get("config_path", STOCK_CONFIG),
                omega=None if cc_ is None else float(cc_["omega"]))
    nspec = kwargs.pop("noise", None)
    if nspec is not None:
        # Real-arm noise model (simulation/real_arm_noise.py), opt-in: ``noise`` is a spec dict
        # {"model": path|None, "level": off|realistic|worst, "seed": int, "overrides": {...}} or an
        # EpisodeParams. Its per-episode friction scale multiplies ``frictionloss_scale``; its delay is
        # used unless the caller passed an explicit nonzero ``actuation_delay_steps``.
        from simulation.real_arm_noise import EpisodeParams, episode_from_spec
        noise_ep = nspec if isinstance(nspec, EpisodeParams) else episode_from_spec(nspec)
        if noise_ep is not None and noise_ep.level != "off":
            frictionloss_scale = float(frictionloss_scale) * float(noise_ep.friction_scale)
            if int(kwargs.get("actuation_delay_steps", 0)) == 0:
                kwargs["actuation_delay_steps"] = int(noise_ep.delay_steps)
        else:
            noise_ep = None
        kwargs["noise_episode"] = noise_ep
    pj = {}
    if nspec is not None and noise_ep is not None:
        pj = dict(frictionloss_scale_joints=noise_ep.friction_scale_joints,
                  damping_scale_joints=noise_ep.damping_scale_joints)
    with perturbed_model(model, frictionloss_scale=frictionloss_scale, rod_scale=rod_scale,
                         nominal_out=nom_out, **pj):
        if nom_out is not None:
            kwargs["gravity_model"] = nom_out["model"]
        out = _run_goal1_cascade_sim(model, **kwargs)
    if gff != "live":   # default path keeps the historical conditions dict byte-for-byte
        out["conditions"]["gravity_feedforward_model"] = gff
    out["conditions"]["frictionloss_scale"] = float(frictionloss_scale)
    out["conditions"]["rod_scale"] = float(rod_scale)
    return out


def _run_goal1_cascade_sim(
    model, *, mode: str = "flip_hold", swingup: dict = SWINGUP, K=LQR_K,
    lqr_a_max: float = LQR_A_MAX, hanging_angle: float, inverted_angle: float,
    constants, config_path: Path = STOCK_CONFIG, controller_kind: str = "impedance",
    arm_q=ARM_Q_W2NEG90, duration_s: float = 14.0, hold_s: float = 4.0,
    s_switch: float = 1.2, phi_switch_max_rad: float = 0.25, v_max: float = V_MAX_MPS,
    hold_tol_rad: float = 0.35, encoder: dict | None = None, seed: int = 0,
    damp: dict | None = None, start: dict | None = None, track_history: bool = False,
    predictor: dict | None = None, actuation_delay_steps: int = 0,
    guard_profile: str | None = None, workspace_volume=None,
    cascade_constants: dict | None = None, conditions_extra: dict | None = None,
    controller_overrides: dict | None = None, catch_schedule: dict | None = None,
    rate_guard: dict | None = None, extra_metrics: bool = False,
    switch_hook=None, fall_abort_rad: float | None = None,
    noise_episode=None, observed_state_hook=None, gravity_model=None,
    line_frame: bool = False, line_transform=None,
) -> dict:
    """``noise_episode`` (EpisodeParams from simulation/real_arm_noise.py, None = off = bit-identical):
    the cascade, the adapter's safety monitor and the production rate-guard replay read the CORRUPTED
    observed state (q / qd noise, deadband, stale repeats, TCP = FK of noisy q); the plant stays true.
    Late cycles hold the previous plant torque for k extra steps; the per-joint torque gain scales the
    controller torque on its way to the plant. ``result["noise"]`` carries the drawn parameters.
    ``observed_state_hook(state)`` (None = off): called once per executed control tick with the state the
    controller / adapter / rate guard read (the corrupted one when noise is on) -- search plumbing that must
    replay the production monitor on exactly that state.

    WP7 knobs (all default off = bit-identical):
    ``controller_overrides`` (dict merged into the config's ``controller:`` section, ``gains``
    merged key by key; e.g. ``{"friction_feedforward": True}``) applies to the WHOLE rollout.
    ``catch_schedule`` (see ``validated_catch_schedule``): swing-up runs the config's gains; from
    the LQR switch tick the inner-loop gains move to the catch set over ``blend_s``
    (``CatchGainScheduler``). ``rate_guard``: ``{"limits": CartesianMoveLimits}`` or
    ``{"config": path, "stage": "r3_flip_hold"}`` (+ ``"hard": bool``, default True) runs the
    production ``CartesianMoveMonitor`` every tick (``SimRateGuard``); a trip ends the rollout
    as a guard fire. ``extra_metrics``: torque-step / hold-tail / body-floor-clearance metrics
    in ``result["wp7"]``.
    ``switch_hook`` (search plumbing): called ONCE on the LQR switch tick, after the cascade
    stepped, as ``switch_hook({"t_s", "step"})``. If it returns a dict, the switch tick is
    RE-STEPPED from a copy of the cascade taken just before it, with any of ``K``,
    ``lqr_a_max``, ``v_max``, ``catch_schedule`` replaced -- i.e. the rollout continues exactly as
    if those had been the arguments from t=0 (none of them acts before the switch). Used with
    ``os.fork`` by ``tools/diagnostics/goal1_catchsched_search.py`` to share one swing-up between
    many catch candidates. ``fall_abort_rad``: end the rollout once |phi| from inverted exceeds
    it in the LQR phase (the real r3 stage aborts at ``fall_phi_rad``); such a rollout cannot be
    'held' anyway (held needs max|phi| <= max(hold_tol, entry)), so the outcome is unchanged.

    ``line_frame`` (default False = bit-identical; explicit opt-in, passed to the adapter builder as
    ``allow_line_frame``): the config must enable ``controller.line_frame``. Every cartesian quantity the
    controller, the guards and the cascade read is then in the line frame (line X = the start reach
    direction), and the law is wrapped in ``controller_core.cartpole.line_transform.LineFrameLaw`` with
    ``k = c_X / c_L`` measured on the model at the start pose, so its fitted parameters are unchanged.
    ``max_abs_x_dev_m`` / ``max_abs_y_dev_m`` / ``max_abs_z_dev_m`` are then line travel / sideways /
    vertical. ``result["line_frame"]`` carries the transform record. Not combinable with
    ``start["cart_vel_mps"]``. ``line_transform`` (only with ``line_frame``): a ``LineTransform`` instance
    (used as given); ``run_goal1_cascade_sim`` resolves ``None`` (default) to the CLOSED-LOOP IDENTIFIED k at
    the start pose (``simulation.line_transform_model.identify_effective_line_transform``, cached per
    process) and ``"static"`` to the pure-translation ``k = c_X / c_L``.

    ``start``: optional {"phi_up_rad", "thetadot"} (catch_only: from inverted) or
    {"phi_sw_rad", "thetadot"} (damp: from hanging) hand-placed pendulum state.

    ``predictor`` (additive; None/disabled = unchanged behaviour): {"enabled": bool,
    "assumed_latency_s": float}. Only meaningful with an ``encoder``: the seen
    (theta, thetadot) is rolled forward by the ASSUMED age with
    ``PendulumDelayPredictor`` using the commanded cart-accel history. The assumed
    age may differ from the encoder's true latency (mismatch tests)."""
    config = load_config(config_path)
    arm_q = np.asarray(arm_q, dtype=np.float64).reshape(6)
    cc = cascade_constants
    cascade = Goal1Cascade(
        hanging_angle=hanging_angle, inverted_angle=inverted_angle,
        omega=float(constants.omega_natural_radps if cc is None else cc["omega"]),
        i_pivot=float(constants.i_pivot_kgm2 if cc is None else cc["i_pivot"]),
        mgr=float(constants.mgr_nm if cc is None else cc["mgr"]),
        e_top=float(constants.e_top_j if cc is None else cc["e_top"]), swingup=swingup,
        K=np.asarray(K, dtype=np.float64), lqr_a_max=lqr_a_max, v_max=v_max,
        s_switch=s_switch, phi_switch_max_rad=phi_switch_max_rad, dt=CONTROL_DT,
        mode=mode, damp=damp)
    omega = float(constants.omega_natural_radps)
    mgr = float(constants.mgr_nm)
    i_pivot = float(constants.i_pivot_kgm2)

    data = mujoco.MjData(model)
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in _JOINTS]
    pend_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "/pendulum_hinge")
    pend_qpos_adr = model.jnt_qposadr[pend_jid]
    pend_dof_adr = model.jnt_dofadr[pend_jid]
    tip_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "/pendulum_tip_site")
    if tip_site_id < 0:
        tip_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "pendulum_tip_site")

    theta_start, thd_start = float(hanging_angle), 0.0
    if start is not None:
        thd_start = float(start.get("thetadot", 0.0))
        if "phi_up_rad" in start:
            theta_start = float(inverted_angle) + float(start["phi_up_rad"])
        elif "phi_sw_rad" in start:
            theta_start = float(hanging_angle) + float(start["phi_sw_rad"])
    data.qpos[:6] = arm_q
    data.qpos[pend_qpos_adr] = theta_start
    data.qvel[:] = 0.0
    data.qvel[pend_dof_adr] = thd_start
    mujoco.mj_forward(model, data)
    # Optional moving-cart start (additive, 2026-12-03): the real swing-up arrival has the
    # arm MID-STROKE. ``start["cart_vel_mps"]`` sets the arm joint velocities to the
    # minimum-norm solution of J6 qd = [v, 0, 0, 0, 0, 0] (world-X TCP velocity, no
    # rotation) and carries the same velocity into the cascade's reference (target_x_vel),
    # as the flip_hold path does across the switch. Absent -> bit-identical behaviour.
    start_cart_vel = None if start is None else start.get("cart_vel_mps")
    if start_cart_vel is not None and float(start_cart_vel) != 0.0:
        _jp = np.zeros((3, model.nv)); _jr = np.zeros((3, model.nv))
        _sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
        mujoco.mj_jacSite(model, data, _jp, _jr, _sid)
        _j6 = np.vstack([_jp[:, :6], _jr[:, :6]])
        _tw = np.array([float(start_cart_vel), 0, 0, 0, 0, 0], dtype=np.float64)
        data.qvel[:6] = np.linalg.lstsq(_j6, _tw, rcond=None)[0]
        mujoco.mj_forward(model, data)

    controller_cfg = config["controller"]
    if controller_overrides:
        controller_cfg = _merge_controller_overrides(controller_cfg, controller_overrides)
    if guard_profile is not None or workspace_volume is not None:
        controller_cfg = copy.deepcopy(controller_cfg)
        safety_sec = dict(controller_cfg.get("safety") or {})
        if guard_profile is not None:
            safety_sec["guard_profile"] = str(guard_profile)
        if workspace_volume is not None:
            safety_sec["workspace_volume"] = (
                workspace_volume.to_dict() if hasattr(workspace_volume, "to_dict")
                else copy.deepcopy(workspace_volume))
        controller_cfg["safety"] = safety_sec
    state0, adapter = build_initial_state_and_adapter(
        model, data, site_id, joint_ids, controller_cfg=controller_cfg,
        transport_axis_index=0, target_x_delta=0.0, controller_kind=str(controller_kind),
        force_hold_current_pose=False,
        gravity_mode=config["mujoco"].get("gravity_mode", "gravity_comp"),
        gravity_source=config["mujoco"].get("gravity_source", "pinocchio"),
        coriolis_feedforward=bool(config["mujoco"].get("coriolis_feedforward", True)),
        torque_limit_scale=1.0,
        gravity_feedforward_model="live" if gravity_model is None else "nominal",
        gravity_model=gravity_model,
        gravity_scratch_data=None if gravity_model is None else mujoco.MjData(gravity_model),
        allow_line_frame=bool(line_frame))
    lf = adapter.line_frame
    line_transform_arg, line_transform = line_transform, None
    if line_frame:
        if lf is None:
            raise ValueError("line_frame=True but the config does not enable controller.line_frame")
        if start_cart_vel is not None and float(start_cart_vel) != 0.0:
            raise ValueError("line_frame=True is not combinable with start['cart_vel_mps']")
        from simulation.line_transform_model import compute_line_transform
        from controller_core.cartpole.line_transform import LineFrameLaw
        if line_transform_arg is None or isinstance(line_transform_arg, str):
            if line_transform_arg not in (None, "static"):
                raise ValueError(f"line_transform must be a LineTransform, 'static' or None; got {line_transform_arg!r}")
            line_transform = compute_line_transform(model, arm_q, hanging_angle, lf.heading_rad)
        else:
            line_transform = line_transform_arg
            if lf.heading_rad is not None and getattr(line_transform, "heading_rad", None) is not None and abs(
                    float(line_transform.heading_rad) - float(lf.heading_rad)) > 1e-6:
                raise ValueError(f"line_transform heading {line_transform.heading_rad} != the config's line heading "
                                 f"{lf.heading_rad}")
        cascade = LineFrameLaw(cascade, line_transform)
    elif lf is not None:
        raise ValueError("config enables controller.line_frame but line_frame=False was requested")
    x0 = float(state0.ee_pos[0]); y0 = float(state0.ee_pos[1]); z0 = float(state0.ee_pos[2])
    # reused by every build_mujoco_state() tick; an MjData OF the gravity model when one is given
    grav_scratch = mujoco.MjData(model if gravity_model is None else gravity_model)
    cascade.reset(x0)
    if start_cart_vel is not None and float(start_cart_vel) != 0.0:
        cascade.target_x_vel = float(start_cart_vel)
    adapter.actuation_delay_steps = max(int(actuation_delay_steps), 0)
    nrt = None
    if noise_episode is not None and noise_episode.level != "off":
        from simulation.real_arm_noise import RealArmNoise, make_fk
        _fk = make_fk(model, site_id, joint_ids)
        if lf is not None:   # the noise model's FK is base-frame; the observed state must be line-frame
            def _fk_line(q6, _fk=_fk):
                _p, _qt, _j = _fk(q6)
                return lf.pos_to_line(_p), lf.quat_to_line(_qt), lf.jacobian_to_line(_j)
            nrt = RealArmNoise(noise_episode, fk=_fk_line)
        else:
            nrt = RealArmNoise(noise_episode, fk=_fk)
    eff_safety = adapter.safety_monitor.cfg
    # Same body/tool point code as the real loops (controller_core.workspace_points): FK of the
    # arm joints plus the pendulum at the angle the LAW SEES (encoder emulator output when one is
    # configured, else truth), with the encoder-zero uncertainty ball on the tip. Geometry from
    # the config's pendulum: section, defaults = the realrod asset.
    ws_model = WorkspacePointModel(pendulum=PendulumGeometry.from_section(config.get("pendulum") or {}))
    ws_seen = {"theta": float(theta_start)}
    if eff_safety.workspace_volume is not None:
        adapter.workspace_points_fn = lambda st: ws_model.point_set(st.q, ws_seen["theta"])
        # x_line_cylinder: centre it on the start tool point before the first step (no-op for planes).
        anchor_volume_from_points(eff_safety.workspace_volume, ws_model.point_set(state0.q, ws_seen["theta"]), force=True,
                                  heading_rad=None if lf is None else lf.heading_rad)
    ws_min_clearance = float("inf"); advisory_steps = 0; first_advisory = None

    # ---- WP7 (all None unless asked for) ----
    sched = None if catch_schedule is None else CatchGainScheduler(adapter, catch_schedule)
    rguard = None
    if rate_guard is not None:
        lim = rate_guard.get("limits")
        if lim is None:
            lim = stage_rate_limits(rate_guard["config"], rate_guard.get("stage", "r3_flip_hold"))
        rguard = SimRateGuard(lim, state0=state0, hard=bool(rate_guard.get("hard", True)), line_frame=lf)
    wp7 = bool(extra_metrics or sched is not None or rguard is not None)
    tau_cmd_hist = [] if wp7 else None
    phi_hold_hist = [] if wp7 else None
    w_hist = [] if wp7 else None
    switch_bump = None
    floor_ws = None
    min_body_clear = float("inf"); min_body_clear_moving = float("inf"); min_body_name = None
    # per-phase maxima: [swingup, after switch] of orientation error, |y-y0|, |z-z0|
    phase_env = {"orient": [0.0, 0.0], "y": [0.0, 0.0], "z": [0.0, 0.0]} if wp7 else None
    if wp7 and extra_metrics:
        floor_ws = WorkspacePointModel(
            pendulum=PendulumGeometry.from_section(config.get("pendulum") or {}))

    pred = None
    pred_tau = 0.0
    if predictor is not None and bool(predictor.get("enabled", False)) and encoder is not None:
        pred_tau = float(predictor.get("assumed_latency_s", 0.0))
        if pred_tau > 0.0:
            pred = make_predictor(model, arm_q, hanging_angle, constants)

    emu = None
    if encoder is not None:
        emu = EncoderEmulator(encoder, hanging_angle=hanging_angle,
                              inverted_angle=inverted_angle, seed=seed,
                              theta0=theta_start, thetadot0=thd_start)

    n_steps = int(duration_s * RATE_HZ)
    switch_step = None
    switch_state = None
    guard_fired = False; guard_reason = None; guard_t = None; guard_phase = None
    steps_done = 0
    jacp = np.zeros((3, model.nv)); jacr = np.zeros((3, model.nv))
    max_cond_j = 0.0; cond_j_start = None
    min_tip_z = float("inf"); arm_contact_steps = 0
    max_dx = max_dy = max_dz = 0.0
    min_theta_dist = np.pi; max_abs_phi_after_switch = 0.0; hold_steps = 0
    min_abs_s_swingup = float("inf")
    max_speed = 0.0; max_accel = 0.0; max_orient = 0.0
    max_qd = np.zeros(6); max_tau = np.zeros(6)
    fell_abort_t = None
    prev_v = None
    max_u = 0.0
    e_trace = []
    max_seen_err_theta = 0.0; max_seen_err_thd = 0.0
    history = [] if track_history else None
    hold_target_steps = int(hold_s * RATE_HZ)

    def _ee_line(p):   # base-frame site position -> the frame the metrics / references live in
        return np.asarray(p, dtype=np.float64) if lf is None else lf.pos_to_line(p)

    late_hold_left = 0
    for step in range(n_steps):
        t = step * CONTROL_DT
        if late_hold_left > 0:
            # late control cycle (real: host loop overran): the previous torque stays applied, no new
            # state read / control / guard check this tick; the plant keeps running.
            late_hold_left -= 1
            if rguard is not None:
                rguard.skip_ticks(1)
            data.ctrl[:6] = nrt.last_plant_tau
            mujoco.mj_step(model, data)
            steps_done += 1
            continue
        theta_true = float(data.qpos[pend_qpos_adr])
        thd_true = float(data.qvel[pend_dof_adr])
        if emu is None:
            theta, thetadot = theta_true, thd_true
        else:
            theta, thetadot = emu.tick(t, theta_true, thd_true)
            if pred is not None:
                theta, thetadot = pred.predict(t, theta, thetadot, pred_tau)
            max_seen_err_theta = max(max_seen_err_theta,
                                     abs(wrap_pi(theta - theta_true)))
            max_seen_err_thd = max(max_seen_err_thd, abs(thetadot - thd_true))
        ws_seen["theta"] = float(theta)
        phi_up_true = wrap_pi(theta_true - inverted_angle)
        phi_sw_true = wrap_pi(theta_true - hanging_angle)
        min_theta_dist = min(min_theta_dist, abs(phi_up_true))
        e_true = 0.5 * i_pivot * thd_true * thd_true + mgr * (1.0 - np.cos(phi_sw_true))
        e_trace.append(float(e_true))

        # Build the state first (targets patched below) to read the actual cart state.
        state = build_mujoco_state(
            model, data, site_id=site_id, joint_ids=joint_ids, time_s=t, dt_s=CONTROL_DT,
            target_x=x0, target_x_vel=0.0, target_x_accel=0.0,
            reference_quat=state0.ee_quat, transport_axis_index=0, gravity_compensation=True,
            gravity_scratch_data=grav_scratch, gravity_model=gravity_model,
            **({} if lf is None else {"line_frame": lf}))
        state_true = state
        if nrt is not None:
            state = nrt.observe(state)   # what the cascade, the adapter and the guards read
            if lf is not None:   # the base-frame point the workspace volume sees follows the observed pose
                state = dataclasses.replace(state, ee_pos_base=lf.vec_to_base(state.ee_pos))
        if observed_state_hook is not None:
            observed_state_hook(state)
        cascade_pre = (copy.deepcopy(cascade)
                       if switch_hook is not None and cascade.phase != "lqr" else None)
        out = cascade.step(t=t, theta=theta, thetadot=thetadot,
                           x_cart=float(state.ee_pos[0]), v_cart=float(state.ee_lin_vel[0]))
        if out.switched and switch_hook is not None:
            ov = switch_hook({"t_s": t, "step": step})
            if ov:
                unknown_ov = set(ov) - {"K", "lqr_a_max", "v_max", "catch_schedule"}
                if unknown_ov:
                    raise ValueError(f"switch_hook overrides: unknown keys {sorted(unknown_ov)}")
                cascade = cascade_pre
                if "K" in ov:
                    K = [float(v) for v in ov["K"]]
                    cascade.K = np.asarray(K, dtype=np.float64).reshape(1, 4)
                if "lqr_a_max" in ov:
                    lqr_a_max = float(ov["lqr_a_max"]); cascade.lqr_a_max = lqr_a_max
                if "v_max" in ov:
                    v_max = float(ov["v_max"]); cascade.v_max = v_max
                if "catch_schedule" in ov:
                    if sched is not None and sched.t_switch is not None:
                        raise RuntimeError("catch schedule already started")
                    sched = (None if ov["catch_schedule"] is None
                             else CatchGainScheduler(adapter, ov["catch_schedule"]))
                    wp7 = bool(wp7 or sched is not None)
                    if tau_cmd_hist is None and wp7:
                        raise RuntimeError("switch_hook catch_schedule needs extra_metrics or a "
                                           "rate guard (wp7 buffers) enabled from t=0")
                out = cascade.step(t=t, theta=theta, thetadot=thetadot,
                                   x_cart=float(state.ee_pos[0]), v_cart=float(state.ee_lin_vel[0]))
                if not out.switched:
                    raise RuntimeError("switch_hook re-step did not switch: state diverged")
        state.target_x = out.target_x
        state.target_x_vel = out.target_x_vel
        state.target_x_accel = out.target_x_accel
        if pred is not None:
            # The predictor's c_cart is the BASE-X coupling c_X (law units). In line mode the wrapper's
            # target_x_accel is PHYSICAL (a_L = k * a_cmd), so feed it a_L / k = a_cmd, as the real path does
            # (there the predictor sits inside Goal1Cascade, in law units).
            pred.record_accel(t, out.target_x_accel if line_transform is None
                              else out.target_x_accel / line_transform.k)
        phase = out.phase
        max_u = max(max_u, abs(out.target_x_accel))
        if phase == "swingup":
            min_abs_s_swingup = min(min_abs_s_swingup, abs(out.s))
        if out.switched:
            switch_step = step
            s_true = thd_true + omega * phi_up_true
            switch_state = {
                "t_s": t,
                "phi_from_inverted_rad": phi_up_true,
                "phi_from_inverted_deg": float(np.degrees(phi_up_true)),
                "thetadot_radps": thd_true,
                "unstable_mode_s": s_true,
                "seen_phi_from_inverted_rad": out.phi_up,
                "seen_unstable_mode_s": out.s,
                "cart_x_dev_m": float(_ee_line(data.site_xpos[site_id])[0]) - x0,
                "target_x_vel_mps": out.target_x_vel,
            }
            if sched is not None:
                if extra_metrics:
                    # What a HARD switch would cost at this exact state: controller torque with the
                    # full catch set minus with the swing-up set (deep copies; live one untouched).
                    rs_ = state.as_robot_state()
                    c_base = copy.deepcopy(sched.ctrl)
                    c_full = copy.deepcopy(sched.ctrl)
                    _apply_catch_set(c_full, sched.s)
                    tb = np.asarray(c_base.compute(rs_).tau, float).reshape(6)
                    tf = np.asarray(c_full.compute(rs_).tau, float).reshape(6)
                    switch_bump = [float(v) for v in np.abs(tf - tb)]
                sched.start(t)

        v_vec = np.asarray(state_true.ee_lin_vel, dtype=np.float64)
        max_speed = max(max_speed, float(np.linalg.norm(v_vec)))
        if prev_v is not None:
            max_accel = max(max_accel, float(np.linalg.norm(v_vec - prev_v)) / CONTROL_DT)
        prev_v = v_vec.copy()
        max_qd = np.maximum(max_qd, np.abs(np.asarray(state_true.qd, dtype=np.float64)))

        if sched is not None:
            w_now = sched.apply(t)
            if w_hist is not None:
                w_hist.append(w_now)
        if rguard is not None:
            rg_reason = rguard.check(state, t=t, target_x=out.target_x,
                                     target_x_vel=out.target_x_vel,
                                     orientation_error_rad=float(np.linalg.norm(
                                         orientation_error_vec_wxyz(state0.ee_quat, state.ee_quat))))
            if rg_reason is not None:
                guard_fired = True
                guard_reason = rg_reason
                guard_t = t; guard_phase = phase
                break
        tau, diag = adapter.step(state=state)
        if tau_cmd_hist is not None:
            tau_cmd_hist.append(np.asarray(diag.get("tau_controller_commanded",
                                                    diag["tau_controller"]), float).reshape(6))
        if not bool(diag.get("safety_ok", True)):
            guard_fired = True
            guard_reason = str(diag.get("safety_reason", ""))
            guard_t = t; guard_phase = phase
            break
        max_orient = max(max_orient, float(diag.get("orientation_error_norm", 0.0)))
        if phase_env is not None:
            _pi = 0 if switch_step is None else 1
            phase_env["orient"][_pi] = max(phase_env["orient"][_pi],
                                           float(diag.get("orientation_error_norm", 0.0)))
        wc = diag.get("workspace_min_clearance_m")
        if wc is not None:
            ws_min_clearance = min(ws_min_clearance, float(wc))
        if diag.get("safety_advisory_reason"):
            advisory_steps += 1
            if first_advisory is None:
                first_advisory = {"t_s": t, "reason": str(diag["safety_advisory_reason"])}
        tau_arr = np.asarray(tau, dtype=np.float64).reshape(6)
        if nrt is not None:
            tau_arr = nrt.plant_torque(tau_arr, diag["tau_controller"])
            late_hold_left = nrt.late_check()
        max_tau = np.maximum(max_tau, np.abs(tau_arr))

        data.ctrl[:6] = tau_arr
        mujoco.mj_step(model, data)
        steps_done += 1

        mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
        cond_j = float(np.linalg.cond(np.vstack([jacp[:, :6], jacr[:, :6]])))
        if cond_j_start is None:
            cond_j_start = cond_j
        max_cond_j = max(max_cond_j, cond_j)
        ee = _ee_line(data.site_xpos[site_id])
        max_dx = max(max_dx, abs(float(ee[0]) - x0))
        max_dy = max(max_dy, abs(float(ee[1]) - y0))
        max_dz = max(max_dz, abs(float(ee[2]) - z0))
        if phase_env is not None:
            _pi = 0 if switch_step is None else 1
            phase_env["y"][_pi] = max(phase_env["y"][_pi], abs(float(ee[1]) - y0))
            phase_env["z"][_pi] = max(phase_env["z"][_pi], abs(float(ee[2]) - z0))
        if tip_site_id >= 0:
            min_tip_z = min(min_tip_z, float(data.site_xpos[tip_site_id][2]))
        if int(data.ncon) > 0:
            arm_contact_steps += 1
        if floor_ws is not None:
            ps_ = floor_ws.point_set(data.qpos[:6], float(data.qpos[pend_qpos_adr]))
            cl_ = np.asarray(ps_.positions, float)[:, 2] - np.asarray(ps_.radii, float)
            i_ = int(np.argmin(cl_))
            if cl_[i_] < min_body_clear:
                min_body_clear = float(cl_[i_]); min_body_name = ps_.names[i_]
            mv_ = [c for n, c in zip(ps_.names, cl_) if n != "upper_arm_shoulder"]
            min_body_clear_moving = min(min_body_clear_moving, float(min(mv_)))

        if phase == "lqr":
            hold_steps += 1
            phi_now = wrap_pi(float(data.qpos[pend_qpos_adr]) - inverted_angle)
            max_abs_phi_after_switch = max(max_abs_phi_after_switch, abs(phi_now))
            if phi_hold_hist is not None:
                phi_hold_hist.append(abs(phi_now))
            if fall_abort_rad is not None and abs(phi_now) > float(fall_abort_rad):
                fell_abort_t = t
                break
            if hold_steps >= hold_target_steps:
                break
        if track_history:
            history.append({"t": t, "phase": phase, "phi_up_deg": float(np.degrees(phi_up_true)),
                            "thetadot": thd_true, "u": out.target_x_accel,
                            "target_x_vel": out.target_x_vel,
                            "x_dev": float(ee[0]) - x0,
                            "tau_ctrl_applied": list(diag["tau_controller"]),
                            "tau_ctrl_commanded": list(diag.get("tau_controller_commanded",
                                                                diag["tau_controller"]))})

    switched = switch_step is not None
    entry_abs_phi = abs(switch_state["phi_from_inverted_rad"]) if switch_state else 0.0
    final_abs_phi = abs(wrap_pi(float(data.qpos[pend_qpos_adr]) - inverted_angle))
    bounded = max_abs_phi_after_switch <= max(hold_tol_rad, entry_abs_phi) + 1e-9
    converged = final_abs_phi <= hold_tol_rad
    held = bool(switched and not guard_fired and hold_steps >= hold_target_steps
                and bounded and converged)
    e_arr = np.asarray(e_trace) if e_trace else np.zeros(1)
    tail = e_arr[-int(RATE_HZ):]
    result = {
        "mode": mode, "seed": int(seed),
        "switched": switched, "held": held,
        "hold_bounded": bool(bounded), "hold_converged": bool(converged),
        "final_abs_phi_rad": final_abs_phi, "final_abs_phi_deg": float(np.degrees(final_abs_phi)),
        "flip_and_hold": bool(held and not guard_fired),
        "switch": switch_state,
        "hold_duration_s": hold_steps / RATE_HZ,
        "max_abs_phi_after_switch_rad": max_abs_phi_after_switch,
        "min_theta_dist_from_inverted_rad": min_theta_dist,
        "min_abs_unstable_mode_during_swingup": (
            None if min_abs_s_swingup == float("inf") else min_abs_s_swingup),
        "guard_fired": guard_fired, "guard_reason": guard_reason,
        "guard_t_s": guard_t, "guard_phase": guard_phase,
        "steps_completed": steps_done,
        "max_cond_j": max_cond_j, "cond_j_start": cond_j_start,
        "min_tip_z_m": (None if min_tip_z == float("inf") else float(min_tip_z)),
        "tip_hit_floor": bool(min_tip_z != float("inf") and min_tip_z <= 0.0),
        "arm_contact_steps": int(arm_contact_steps),
        "energy_initial_j": float(e_arr[0]), "energy_final_j": float(e_arr[-1]),
        "energy_at_s_j": {str(ts): float(e_arr[min(int(ts * RATE_HZ), len(e_arr) - 1)])
                          for ts in (0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0)},
        "time_to_10pct_energy_s": next(
            (i / RATE_HZ for i, e in enumerate(e_arr) if e <= 0.1 * e_arr[0]
             and bool(np.all(e_arr[i:] <= 0.1 * e_arr[0] + 1e-12))), None),
        "max_abs_cart_accel_cmd_mps2": float(max_u),
        "energy_peak_j": float(e_arr.max()), "energy_tail_mean_j": float(tail.mean()),
        "envelope": {
            "max_tcp_speed_mps": max_speed, "max_tcp_accel_mps2": max_accel,
            "max_abs_qd_radps": [float(v) for v in max_qd],
            "max_abs_x_dev_m": max_dx, "max_abs_y_dev_m": max_dy, "max_abs_z_dev_m": max_dz,
            "max_orientation_error_rad": max_orient,
            "min_tip_z_m": (None if min_tip_z == float("inf") else float(min_tip_z)),
            "max_abs_tau_nm": [float(v) for v in max_tau],
            "switch_time_s": None if switch_state is None else switch_state["t_s"],
        },
        "encoder": None if emu is None else {
            "config": emu.c, "n_delivered": emu.n_delivered, "n_dropped": emu.n_dropped,
            "max_abs_theta_err_rad": max_seen_err_theta,
            "max_abs_thetadot_err_radps": max_seen_err_thd},
        "history": history,
        "conditions": {
            "config_path": str(config_path), "controller_kind": str(controller_kind),
            "actuation_delay_steps": int(adapter.actuation_delay_steps),
            "guard_profile": str(eff_safety.guard_profile),
            "workspace_volume": (None if eff_safety.workspace_volume is None
                                 else eff_safety.workspace_volume.to_dict()),
            "workspace_anchor_m": getattr(eff_safety.workspace_volume, "anchor_m", None),
            "workspace_min_clearance_m": (None if ws_min_clearance == float("inf")
                                          else ws_min_clearance),
            "tube_advisory_steps": int(advisory_steps), "tube_advisory_first": first_advisory,
            "swingup": {k: float(v) for k, v in dict(swingup).items()},
            "lqr_K": [float(v) for v in np.asarray(K, dtype=np.float64).reshape(-1)],
            "lqr_a_max": float(lqr_a_max), "v_max": float(v_max),
            "s_switch": float(s_switch), "phi_switch_max_rad": float(phi_switch_max_rad),
            "cascade_constants": {
                "omega": cascade.omega, "i_pivot": cascade.i_pivot,
                "mgr": cascade.mgr, "e_top": cascade.e_top},
            "plant_constants": {"omega": omega, "i_pivot": i_pivot, "mgr": mgr},
            **(conditions_extra or {}),
        },
    }
    if controller_overrides:
        result["conditions"]["controller_overrides"] = copy.deepcopy(controller_overrides)
    if fall_abort_rad is not None:
        result["fall_abort"] = {"phi_rad": float(fall_abort_rad), "t_s": fell_abort_t}
    if wp7:
        result["wp7"] = _wp7_metrics(
            sched=sched, rguard=rguard, tau_cmd_hist=tau_cmd_hist, phi_hold_hist=phi_hold_hist,
            w_hist=w_hist, switch_step=switch_step, switch_bump=switch_bump,
            min_body_clear=min_body_clear, min_body_clear_moving=min_body_clear_moving,
            min_body_name=min_body_name, extra_metrics=extra_metrics,
            controller=(adapter.controller if sched is None else sched.live_controller()))
        result["wp7"]["phase_envelope"] = {
            k: {"swingup": v[0], "after_switch": v[1]} for k, v in phase_env.items()}
    if line_transform is not None:   # key absent with the line frame off, so the legacy dict is unchanged
        result["line_frame"] = {**adapter.line_frame_record, "transform": line_transform.record()}
    if nrt is not None:   # key absent with noise off, so the off result is the legacy dict bit-for-bit
        result["noise"] = nrt.summary()
    return result


def _wp7_metrics(*, sched, rguard, tau_cmd_hist, phi_hold_hist, w_hist, switch_step, switch_bump,
                 min_body_clear, min_body_clear_moving, min_body_name, extra_metrics,
                 controller) -> dict:
    out: dict = {}
    if sched is not None:
        out["catch_schedule"] = {**sched.s, "base_gains": dict(sched.base),
                                 "base_lambda_diagonal_shaping": sched.base_lds,
                                 "started_t_s": sched.t_switch, "n_ticks_applied": sched.n_set,
                                 "final_gains": {k: float(getattr(controller.cfg, k))
                                                 for k in CATCH_GAIN_FIELDS},
                                 "final_lambda_diagonal_shaping": bool(
                                     getattr(controller.cfg, "lambda_diagonal_shaping", False))}
        ws_ = [w for w in (w_hist or []) if w is not None]
        out["catch_schedule"]["weight_first_last"] = ([ws_[0], ws_[-1]] if ws_ else None)
    if rguard is not None:
        out["rate_guard"] = rguard.summary()
    if extra_metrics:
        tau = np.asarray(tau_cmd_hist, float) if tau_cmd_hist else np.zeros((0, 6))
        dtau = np.abs(np.diff(tau, axis=0)) if len(tau) > 1 else np.zeros((0, 6))
        ts = {"switch_hard_bump_nm": switch_bump}
        if switch_step is not None and len(dtau):
            # dtau[k] = |tau[k+1] - tau[k]|; tick switch_step is the first with the new law, so
            # the window starts at dtau[switch_step - 1] (the step INTO the switch tick).
            nb = 0 if sched is None else sched.blend_steps()
            a = max(switch_step - 1, 0)
            b = min(switch_step + nb + 10, len(dtau))
            pre_a = max(switch_step - 1 - 250, 0)
            win = dtau[a:b]
            pre = dtau[pre_a:a]
            ts["blend_window_ticks"] = [int(a), int(b)]
            ts["max_step_dtau_blend_nm"] = ([float(v) for v in win.max(axis=0)] if len(win) else None)
            ts["max_step_dtau_pre_switch_500ms_nm"] = (
                [float(v) for v in pre.max(axis=0)] if len(pre) else None)
            ts["max_step_dtau_all_nm"] = [float(v) for v in dtau.max(axis=0)]
        out["torque_step"] = ts
        ph = np.asarray(phi_hold_hist or [], float)
        tail_n = int(RATE_HZ)
        settle = None
        if len(ph) and ph[-1] <= 0.05:
            over = np.nonzero(ph > 0.05)[0]
            settle = 0.0 if not len(over) else float((int(over[-1]) + 1) / RATE_HZ)
        out["hold"] = {
            "n_ticks": int(len(ph)),
            "tail_1s_max_abs_phi_rad": (float(ph[-tail_n:].max()) if len(ph) else None),
            "tail_1s_rms_phi_rad": (float(np.sqrt(np.mean(ph[-tail_n:] ** 2))) if len(ph) else None),
            # time after the switch from which |phi| stays <= 0.05 rad to the end of the hold
            "settle_0p05_s": settle,
        }
        out["floor"] = {
            "min_body_point_clearance_m": (None if min_body_clear == float("inf") else min_body_clear),
            "min_body_point_name": min_body_name,
            "min_moving_point_clearance_m": (None if min_body_clear_moving == float("inf")
                                             else min_body_clear_moving),
        }
    return out


# ------------------------------ campaign -----------------------------------

_RIG = None


def _rig():
    global _RIG
    if _RIG is None:
        _RIG = make_rig()
    return _RIG


def run_job(job: dict) -> dict:
    """Process-pool worker: job = kwargs for run_goal1_cascade_sim minus the rig."""
    rig = _rig()
    job = dict(job)
    tag = job.pop("tag")
    t0 = _time.time()
    out = run_goal1_cascade_sim(
        rig["model"], hanging_angle=rig["hanging_angle"], inverted_angle=rig["inverted_angle"],
        constants=rig["constants"], arm_q=rig["arm_q"], **job)
    out.pop("history", None)
    out["tag"] = tag
    out["wall_s"] = _time.time() - t0
    return out


def run_jobs(jobs: list[dict], workers: int) -> list[dict]:
    if workers <= 1:
        return [run_job(j) for j in jobs]
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(workers) as pool:
        return pool.map(run_job, jobs, chunksize=1)


def _enc(profile: str, **over) -> dict | None:
    if profile == "none":
        return None
    e = dict(REALISTIC_ENCODER)
    e.update({k: v for k, v in over.items() if v is not None})
    return e


def run_campaign(out_dir: Path, workers: int, which: str = "abcdef") -> dict:
    """Pre-registered sim campaign (see module docstring); one JSON per section."""
    out_dir.mkdir(parents=True, exist_ok=True)
    damp = dict(DAMP_GAINS)
    startc = {"phi_up_rad": 0.15, "thetadot": 0.0}
    startd = {"phi_sw_rad": 0.5, "thetadot": 0.0}
    sections: dict[str, list[dict]] = {}
    if "a" in which:
        sections["a_truth_flip_hold"] = [dict(tag="a", mode="flip_hold", encoder=None)]
    if "b" in which:
        sections["b_realistic_x10"] = [
            dict(tag=f"b_s{s}", mode="flip_hold", encoder=_enc("realistic"), seed=s)
            for s in range(10)]
    if "c" in which:
        sections["c_latency_sweep"] = [
            dict(tag=f"c_lat{lat}_n{n}_o{o}_s{s}", mode="flip_hold", seed=s,
                 encoder=_enc("realistic", latency_ms=float(lat), ls_n=n, ls_order=o))
            for lat in (0, 2, 4, 6, 8) for n in (4, 8, 16) for o in (1, 2) for s in range(5)]
    if "d" in which:
        sections["d_zero_error"] = [
            dict(tag=f"d_z{z:+d}_s{s}", mode="flip_hold", seed=s,
                 encoder=_enc("realistic", zero_error_deg=float(z)))
            for z in (-2, 2) for s in range(5)]
    if "e" in which:
        sections["e_catch_only_realistic"] = [
            dict(tag=f"e_{vn}_s{s}", mode="catch_only", seed=s, encoder=_enc("realistic"),
                 duration_s=7.0, start=st)
            for vn, st in (
                ("phi0.15_rest", startc),                                 # as specified: |s|=1.63 > 1.2
                ("phi0.10_rest", {"phi_up_rad": 0.10, "thetadot": 0.0}),  # |s|=1.08, inside band
                ("phi0.15_toward", {"phi_up_rad": 0.15, "thetadot": -1.0}))  # |s|=0.62
            for s in range(5)]
    if "f" in which:
        sections["f_damp"] = (
            [dict(tag="f_truth_free", mode="damp", encoder=None, duration_s=12.0, start=startd,
                  damp=dict(damp, k_damp=0.0)),
             dict(tag="f_truth_damp", mode="damp", encoder=None, duration_s=12.0, start=startd,
                  damp=damp)]
            + [dict(tag=f"f_real_damp_s{s}", mode="damp", seed=s, encoder=_enc("realistic"),
                    duration_s=12.0, start=startd, damp=damp) for s in range(5)])
    if "g" in which:  # BONUS: does simple theta extrapolation rescue the latency failures?
        sections["g_extrapolate_bonus"] = [
            dict(tag=f"g_lat{lat}_n{n}_o{o}_x{x}_s{s}", mode="flip_hold", seed=s,
                 encoder=_enc("realistic", latency_ms=float(lat), ls_n=n, ls_order=o,
                              extrapolate_ms=float(x)))
            for (lat, n, o, x) in ((2, 8, 2, 2.5), (2, 8, 2, 4.0), (2, 8, 1, 6.0),
                                   (2, 4, 1, 4.5), (4, 8, 2, 4.5), (4, 8, 2, 6.0))
            for s in range(5)]
    summary = {}
    for name, jobs in sections.items():
        t0 = _time.time()
        res = run_jobs(jobs, workers)
        write_output_json(out_dir / f"{name}.json", {"results": res, "n": len(res)})
        summary[name] = {"n": len(res), "wall_s": _time.time() - t0,
                         "n_flip_and_hold": sum(bool(r["flip_and_hold"]) for r in res)}
        print(name, summary[name], flush=True)
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["flip_hold", "catch_only", "damp"], default="flip_hold")
    p.add_argument("--encoder-profile", choices=["none", "realistic"], default="none")
    p.add_argument("--latency-ms", type=float, default=None)
    p.add_argument("--ls-n", type=int, default=None)
    p.add_argument("--ls-order", type=int, default=None)
    p.add_argument("--zero-error-deg", type=float, default=None)
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--duration-s", type=float, default=14.0)
    p.add_argument("--hold-s", type=float, default=4.0)
    p.add_argument("--phi-up-start-rad", type=float, default=0.15,
                   help="catch_only: hand-placed start angle from inverted")
    p.add_argument("--phi-sw-start-rad", type=float, default=0.5,
                   help="damp: hanging-swing start angle")
    p.add_argument("--damp-json", type=str, default=None,
                   help='damp gains as JSON, e.g. \'{"k_damp":..,"a_max":..,"k_pos":..,"k_vel":..}\'')
    p.add_argument("--config", type=Path, default=STOCK_CONFIG,
                   help="OSC config (default: the friction_ff config the sims were tuned on; the "
                        "real arm uses config/ur5e_real_pendulum_goal1_osc_tuned_v2.yaml)")
    p.add_argument("--params-json", type=Path, default=None,
                   help="params bundle (config/real_pendulum_goal1_params.json schema): swingup, "
                        "lqr K/a_max/v_max, switch, damp, constants (what the LAW believes) and "
                        "estimator n/order (default encoder ls_n/ls_order). Default: the "
                        "hard-coded validated constants in this module.")
    p.add_argument("--actuation-delay-steps", type=int, default=0,
                   help="controller-torque FIFO delay in 2 ms control steps (real loop ~3)")
    p.add_argument("--guard-profile", choices=["workspace", "legacy_tube"], default=None,
                   help="override the config's controller.safety.guard_profile")
    p.add_argument("--workspace-volume-yaml", type=Path, default=None,
                   help="YAML with a top-level 'workspace_volume:' mapping; checked on the TCP "
                        "and the pendulum tip")
    p.add_argument("--frictionloss-scale", type=float, default=1.0,
                   help="multiply the 6 arm joints' dof_frictionloss (restored after the rollout)")
    p.add_argument("--rod-scale", type=float, default=1.0,
                   help="scale pendulum hub+rod mass AND inertia (see perturbed_model)")
    p.add_argument("--gravity-ff-model", choices=["live", "nominal"], default=None,
                   help="gravity feedforward the adapter adds: live (default; true plant payload) or "
                        "nominal (unperturbed rod; makes --rod-scale a real mass mismatch). Default: "
                        "the config's mujoco.gravity_feedforward_model, else live.")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--campaign", type=Path, default=None,
                   help="Run the pre-registered campaign (sections a-f) into this directory.")
    p.add_argument("--campaign-sections", default="abcdef")
    p.add_argument("--output-json", type=Path, default=None)
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    if a.campaign is not None:
        run_campaign(a.campaign, a.workers, a.campaign_sections)
        return 0
    run_kw: dict = {}
    est = None
    if a.params_json is not None:
        run_kw, est = split_bundle_kwargs(params_bundle_kwargs(a.params_json))
    ls_n = a.ls_n if a.ls_n is not None else (None if est is None else est["n"])
    ls_order = a.ls_order if a.ls_order is not None else (None if est is None else est["order"])
    enc = _enc(a.encoder_profile, latency_ms=a.latency_ms, ls_n=ls_n, ls_order=ls_order,
               zero_error_deg=a.zero_error_deg)
    if a.workspace_volume_yaml is not None:
        run_kw["workspace_volume"] = load_workspace_volume_yaml(a.workspace_volume_yaml)
    run_kw["config_path"] = Path(a.config)
    run_kw["actuation_delay_steps"] = int(a.actuation_delay_steps)
    run_kw["frictionloss_scale"] = float(a.frictionloss_scale)
    run_kw["rod_scale"] = float(a.rod_scale)
    if a.gravity_ff_model is not None:
        run_kw["gravity_feedforward_model"] = a.gravity_ff_model
    if a.guard_profile is not None:
        run_kw["guard_profile"] = a.guard_profile
    start = None
    if a.mode == "catch_only":
        start = {"phi_up_rad": a.phi_up_start_rad, "thetadot": 0.0}
    elif a.mode == "damp":
        start = {"phi_sw_rad": a.phi_sw_start_rad, "thetadot": 0.0}
    bundle_damp = run_kw.pop("damp", None)
    damp = json.loads(a.damp_json) if a.damp_json else bundle_damp
    jobs = [dict(tag=f"cli_seed{s}", mode=a.mode, encoder=enc, seed=s, duration_s=a.duration_s,
                 hold_s=a.hold_s, start=start, damp=damp, **run_kw) for s in range(a.seeds)]
    res = run_jobs(jobs, a.workers)
    for r in res:
        sw = r["switch"]
        print(f"{r['tag']}: switched={r['switched']} flip_and_hold={r['flip_and_hold']} "
              f"final|phi|={r['final_abs_phi_deg']:.3f}deg guard={r['guard_fired']} "
              f"|s|_sw={None if sw is None else round(abs(sw['unstable_mode_s']), 3)} "
              f"peak_orient={r['envelope']['max_orientation_error_rad']:.3f} "
              f"delay={r['conditions']['actuation_delay_steps']} "
              f"profile={r['conditions']['guard_profile']}")
    if a.output_json:
        write_output_json(a.output_json, {"results": res})
        print(f"wrote {a.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
