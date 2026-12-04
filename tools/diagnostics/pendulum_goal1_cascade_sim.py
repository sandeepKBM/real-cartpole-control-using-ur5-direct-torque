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
from simulation.ur5e_pendulum_compose import (  # noqa: E402
    REALROD_PENDULUM_XML, compose_ur5e_pendulum_model, derive_pendulum_constants,
)
from simulation.ur5e_mujoco_torque import (  # noqa: E402
    build_initial_state_and_adapter, build_mujoco_state,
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
def perturbed_model(model, *, frictionloss_scale: float = 1.0, rod_scale: float = 1.0):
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
      omega. Pinocchio (the config's gravity source) is NOT perturbed: the arm's gravity
      feedforward keeps the NOMINAL rod mass, i.e. a real mass-identification error."""
    fs = float(frictionloss_scale)
    rs = float(rod_scale)
    if fs <= 0.0 or rs <= 0.0:
        raise ValueError("frictionloss_scale and rod_scale must be > 0")
    saved_fric = None
    saved_rod = None
    arm_dofs = None
    bids = None
    try:
        if fs != 1.0:
            arm_dofs = [int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)])
                        for n in _JOINTS]
            saved_fric = model.dof_frictionloss[arm_dofs].copy()
            model.dof_frictionloss[arm_dofs] = saved_fric * fs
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
        if saved_rod is not None:
            for b, (m, i) in zip(bids, saved_rod):
                model.body_mass[b] = m
                model.body_inertia[b] = i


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
    with perturbed_model(model, frictionloss_scale=frictionloss_scale, rod_scale=rod_scale):
        out = _run_goal1_cascade_sim(model, **kwargs)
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
) -> dict:
    """``start``: optional {"phi_up_rad", "thetadot"} (catch_only: from inverted) or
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
        torque_limit_scale=1.0)
    x0 = float(state0.ee_pos[0]); y0 = float(state0.ee_pos[1]); z0 = float(state0.ee_pos[2])
    cascade.reset(x0)
    if start_cart_vel is not None and float(start_cart_vel) != 0.0:
        cascade.target_x_vel = float(start_cart_vel)
    adapter.actuation_delay_steps = max(int(actuation_delay_steps), 0)
    eff_safety = adapter.safety_monitor.cfg
    # Same body/tool point code as the real loops (controller_core.workspace_points): FK of the
    # arm joints plus the pendulum at the angle the LAW SEES (encoder emulator output when one is
    # configured, else truth), with the encoder-zero uncertainty ball on the tip. Geometry from
    # the config's pendulum: section, defaults = the realrod asset.
    ws_model = WorkspacePointModel(pendulum=PendulumGeometry.from_section(config.get("pendulum") or {}))
    ws_seen = {"theta": float(theta_start)}
    if eff_safety.workspace_volume is not None:
        adapter.workspace_points_fn = lambda st: ws_model.point_set(st.q, ws_seen["theta"])
    ws_min_clearance = float("inf"); advisory_steps = 0; first_advisory = None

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
    prev_v = None
    max_u = 0.0
    e_trace = []
    max_seen_err_theta = 0.0; max_seen_err_thd = 0.0
    history = [] if track_history else None
    hold_target_steps = int(hold_s * RATE_HZ)

    for step in range(n_steps):
        t = step * CONTROL_DT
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
            reference_quat=state0.ee_quat, transport_axis_index=0, gravity_compensation=True)
        out = cascade.step(t=t, theta=theta, thetadot=thetadot,
                           x_cart=float(state.ee_pos[0]), v_cart=float(state.ee_lin_vel[0]))
        state.target_x = out.target_x
        state.target_x_vel = out.target_x_vel
        state.target_x_accel = out.target_x_accel
        if pred is not None:
            pred.record_accel(t, out.target_x_accel)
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
                "cart_x_dev_m": float(data.site_xpos[site_id][0]) - x0,
                "target_x_vel_mps": out.target_x_vel,
            }

        v_vec = np.asarray(state.ee_lin_vel, dtype=np.float64)
        max_speed = max(max_speed, float(np.linalg.norm(v_vec)))
        if prev_v is not None:
            max_accel = max(max_accel, float(np.linalg.norm(v_vec - prev_v)) / CONTROL_DT)
        prev_v = v_vec.copy()
        max_qd = np.maximum(max_qd, np.abs(np.asarray(state.qd, dtype=np.float64)))

        tau, diag = adapter.step(state=state)
        if not bool(diag.get("safety_ok", True)):
            guard_fired = True
            guard_reason = str(diag.get("safety_reason", ""))
            guard_t = t; guard_phase = phase
            break
        max_orient = max(max_orient, float(diag.get("orientation_error_norm", 0.0)))
        wc = diag.get("workspace_min_clearance_m")
        if wc is not None:
            ws_min_clearance = min(ws_min_clearance, float(wc))
        if diag.get("safety_advisory_reason"):
            advisory_steps += 1
            if first_advisory is None:
                first_advisory = {"t_s": t, "reason": str(diag["safety_advisory_reason"])}
        tau_arr = np.asarray(tau, dtype=np.float64).reshape(6)
        max_tau = np.maximum(max_tau, np.abs(tau_arr))

        data.ctrl[:6] = tau_arr
        mujoco.mj_step(model, data)
        steps_done += 1

        mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
        cond_j = float(np.linalg.cond(np.vstack([jacp[:, :6], jacr[:, :6]])))
        if cond_j_start is None:
            cond_j_start = cond_j
        max_cond_j = max(max_cond_j, cond_j)
        ee = data.site_xpos[site_id]
        max_dx = max(max_dx, abs(float(ee[0]) - x0))
        max_dy = max(max_dy, abs(float(ee[1]) - y0))
        max_dz = max(max_dz, abs(float(ee[2]) - z0))
        if tip_site_id >= 0:
            min_tip_z = min(min_tip_z, float(data.site_xpos[tip_site_id][2]))
        if int(data.ncon) > 0:
            arm_contact_steps += 1

        if phase == "lqr":
            hold_steps += 1
            phi_now = wrap_pi(float(data.qpos[pend_qpos_adr]) - inverted_angle)
            max_abs_phi_after_switch = max(max_abs_phi_after_switch, abs(phi_now))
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
    return result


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
