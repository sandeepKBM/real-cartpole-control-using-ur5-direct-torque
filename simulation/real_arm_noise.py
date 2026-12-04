"""Measured real-UR5e noise / delay / stale-read model for the MuJoCo sim path (opt-in, default OFF).

Source: ``simulation/real_arm_noise_model_measured.json`` (copy of
``outputs/real_noise_model_2026-12-03/noise_model_measured.json``, fitted by
``tools/analysis/fit_real_noise_model.py`` from saved real logs). Tags used below:
MEASURED (direct from logs), MODEL (derived through a stated model), ASSUMED (no data; any value
that is not in the JSON is listed in ``ASSUMED_VALUES`` and logged into every run record).

What it does (levels ``off | realistic | worst``):

* OBSERVATION corruption -- the controller AND the production guards read the corrupted state;
  the plant stays true.
    - q   : N(0, sigma_j) white, independent per joint, then quantised to the encoder LSB (MEASURED).
    - TCP : NOT separately noised -- ee_pos / ee_quat / Jacobian are the FK of the NOISY q
            (``make_fk``), ee velocities are J(q_noisy) @ qd_reported.
    - qd  : truth, no lag, exactly 0 below a deadband (MODEL), + small white noise when moving
            (MODEL); it is NOT a finite difference of the noisy q (MEASURED).
    - stale reads: with a per-episode repeat fraction p, the whole observation (q, qd, TCP) of the
            previous sample is delivered again; run lengths 1-4 (empirical, mostly 1).
* PLANT / TIMING conditions drawn per episode: actuation delay steps (MODEL map of the measured
  7.6-8.5 ms wrist lag), wrist torque gain (MEASURED 0.43-0.49 vs the payload-free local model;
  implementation as a torque gain ASSUMED frequency-independent), friction scale (sweep 0.5-1.4),
  late cycles (previous torque held for k extra 2 ms steps; P(late>1 ms)=2.4e-5 MEASURED).

Seeded: every draw comes from ``np.random.default_rng(seed)`` streams spawned in a fixed order, so
(model, level, seed, overrides) -> identical episode parameters and identical noise sequences.
``level == "off"`` returns an object whose ``observe`` is the identity (same object back).
"""
from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = REPO_ROOT / "simulation" / "real_arm_noise_model_measured.json"
LEVELS = ("off", "realistic", "worst")
CONTROL_DT_S = 0.002
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")

# Payload correction (MEASURED in this repo's MuJoCo model, realrod asset, Goal 1 pose, 2026-12-04, see
# docs of the WP report): diag(M_with_payload)/diag(M_local_no_payload) for the wrists. The real wrist
# accel was measured against the NO-payload local model, but the sim plant AND the sim controller
# already contain the 0.30 kg payload, so the extra torque gain to apply to the sim plant is
# g_extra = g_measured * ratio (otherwise the payload is double-counted).
PAYLOAD_INERTIA_RATIO = {"wrist_1": 1.0630, "wrist_2": 1.0528, "wrist_3": 1.0103}

#: Everything below that is NOT in the measured JSON. Logged into each episode record.
ASSUMED_VALUES = {
    "wrist_gain_frequency_independent": "ASSUMED: one scalar torque gain per wrist joint; the data is one 31-35 Hz event",
    "wrist_3_gain_equals_wrist_1_2": "ASSUMED: wrist_3 was not identified; draws the same factor as wrist_1/2",
    "shoulder_elbow_gain": "ASSUMED 1.0 (not identified)",
    "wrist_gain_worst_range": "MODEL: U(0.45, 1.0) per the JSON sim_recipe (low gain is STABILISING for delay loops; 1.0 is the stability-worst case)",
    "friction_scale_realistic": "ASSUMED U(0.75, 1.25) inside the data-implied 0.5-1.4 sweep (shoulder/elbow only)",
    "friction_scale_worst": "data-implied sweep U(0.5, 1.4) (shoulder/elbow only)",
    "wrist_friction": ("MEASURED range, MODEL mapping: the wrist frictionloss (sim 1.0 Nm) is replaced per episode and "
                       "per joint by the measured held-without-moving residual |tau| after firmware friction comp "
                       "(real runs use directTorque(friction_comp=True)); realistic U(p10, p90), worst U(p10, p100); "
                       "treating that hold residual as an equivalent Coulomb level is the MODEL step; it includes "
                       "local-model error"),
    "shoulder_elbow_friction": ("MEASURED hold residual exists (pan 1.3, lift 5.4, elbow 2.7 Nm median) but only "
                                "shoulder_lift has a Coulomb fit (6.4 Nm); their sim range is left at the scalar "
                                "friction_scale (not re-derived)"),
    "late_tail_shape": "ASSUMED uniform in (2, max] ms for the >2 ms tail (2 events in 292,639 cycles)",
    "stale_run_length": ("MEASURED counts {1: 4446, 3: 4, 4: 2} over 116 direct_torque runs (per-run repeat "
                         "fraction up to 0.25): no run of 2, so a repeated sample is always followed by a fresh one "
                         "and runs never abut"),
    "delay_range": "MODEL: realistic fixed 3 steps; worst U{3,4} (7.6-8.5 ms lag => d=3..4)",
    "qd_hard_deadband": "MODEL: hard threshold; real zero-fraction falls smoothly 94 % (<1 mrad/s) -> 59 % (1-2) -> 24 % (2-4) -> 9 % (4-8)",
    "mass_matrix_gravity_not_noised": "MODEL: M(q), gravity torque stay at true q (effect of 1e-5 rad is ~1e-5 relative)",
}


WRIST_SIM_FRICTIONLOSS_NM = 1.0   # assets/ur5e_torque/ur5e_torque.xml size1 class (checked by a mujoco test)


def _arr6(v, name) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64).reshape(-1)
    if a.size == 1:
        a = np.repeat(a, 6)
    if a.size != 6:
        raise ValueError(f"{name}: need 1 or 6 values, got {a.size}")
    return a.copy()


def load_noise_model(path: str | Path | None = None) -> dict:
    p = Path(path) if path is not None else DEFAULT_MODEL_PATH
    d = json.loads(p.read_text())
    if d.get("schema") != "real_noise_model/v1":
        raise ValueError(f"{p}: unexpected schema {d.get('schema')!r}")
    d["_path"] = str(p)
    return d


# overrides accepted by ``draw_episode`` (all optional; None / absent = the level's own value)
OVERRIDE_KEYS = (
    "q_std_scale",          # multiply the per-joint q std
    "q_std_rad",            # scalar or 6 values: replaces the q std
    "quantize",             # bool: apply the encoder-LSB quantisation (default True)
    "qd_deadband_radps",    # scalar or 6
    "qd_white_std_radps",   # scalar
    "stale_p",              # per-episode stale FRACTION (replaces the draw)
    "stale_run_probs",      # {1: .., 3: .., 4: ..}
    "late_p_scale",         # multiply P(late cycle)
    "delay_steps",          # int (fixed) -- or delay_range
    "delay_range",          # (lo, hi) inclusive integer range drawn per episode
    "wrist_gain",           # scalar or 6 (fixed) -- or wrist_gain_range
    "wrist_gain_range",     # (lo, hi) uniform per episode (applied to wrist_1..3)
    "friction_scale",       # fixed
    "friction_scale_range", # (lo, hi) uniform per episode
    "friction_scale_joints",  # 6 per-joint MULTIPLIERS on the sim frictionloss (stacks with friction_scale);
                              #   given explicitly it REPLACES the measured wrist-residual draw
    "damping_scale_joints",   # 6 per-joint multipliers on the sim joint damping (bisect knob; default 1)
    "disable",              # iterable of components to switch OFF:
                            #   q, qd, stale, late, delay, wrist_gain, friction
)


@dataclasses.dataclass
class EpisodeParams:
    level: str
    seed: int
    q_std_rad: np.ndarray
    q_quant_step_rad: np.ndarray        # zeros -> no quantisation
    qd_deadband_radps: np.ndarray
    qd_white_std_radps: float
    stale_fraction: float
    stale_run_lengths: tuple
    stale_run_probs: tuple
    p_late_per_cycle: float
    late_bins_ms: tuple                 # ((lo, hi, prob_given_late), ...)
    delay_steps: int
    wrist_gain: np.ndarray              # per joint torque gain on the CONTROLLER torque
    friction_scale: float
    disabled: tuple
    overrides: dict
    model_path: str
    friction_scale_joints: np.ndarray = dataclasses.field(default_factory=lambda: np.ones(6))
    damping_scale_joints: np.ndarray = dataclasses.field(default_factory=lambda: np.ones(6))

    def as_dict(self) -> dict:
        """JSON-able record logged into summaries / run records."""
        return {
            "level": self.level, "seed": int(self.seed), "model_path": self.model_path,
            "q_std_rad": self.q_std_rad.tolist(),
            "q_quant_step_rad": self.q_quant_step_rad.tolist(),
            "qd_deadband_radps": self.qd_deadband_radps.tolist(),
            "qd_white_std_radps": float(self.qd_white_std_radps),
            "stale_fraction": float(self.stale_fraction),
            "stale_start_prob_per_cycle": float(stale_start_prob(self.stale_fraction, self.stale_run_lengths,
                                                                 self.stale_run_probs)),
            "stale_run_lengths": list(self.stale_run_lengths),
            "stale_run_probs": [float(p) for p in self.stale_run_probs],
            "p_late_per_cycle": float(self.p_late_per_cycle),
            "late_bins_ms": [list(map(float, b)) for b in self.late_bins_ms],
            "actuation_delay_steps": int(self.delay_steps),
            "wrist_gain": self.wrist_gain.tolist(),
            "friction_scale": float(self.friction_scale),
            "friction_scale_joints": [float(v) for v in self.friction_scale_joints],
            "damping_scale_joints": [float(v) for v in self.damping_scale_joints],
            "disabled_components": list(self.disabled),
            "overrides": {k: (list(v) if isinstance(v, (tuple, np.ndarray)) else v)
                          for k, v in self.overrides.items() if k != "disable"},
            "assumed": dict(ASSUMED_VALUES),
        }


def stale_start_prob(fraction: float, run_lengths, run_probs) -> float:
    """Per-cycle probability of STARTING a stale run on an eligible cycle so that the long-run
    fraction of repeated samples equals ``fraction``. The cycle after a run is always fresh
    (MEASURED: real repeats never abut, see MODEL_NOTES["stale_run_length"]), so one renewal is
    L stale + 1 fresh + Geometric(s) further fresh cycles: f = E / (E + 1 + (1 - s)/s)
    =>  s = 1 / (1 + c) with c = E/f - E - 1. f >= E/(E+1) cannot be reached -> 1.0."""
    f = float(fraction)
    if f <= 0.0:
        return 0.0
    e = float(np.dot(np.asarray(run_lengths, float), np.asarray(run_probs, float)))
    c = e / f - e - 1.0
    return 1.0 if c <= 0.0 else 1.0 / (1.0 + c)


def _late_bins(model: dict, p_scale: float) -> tuple[float, tuple]:
    cp = model["control_period"]
    pg = {float(k): float(v) for k, v in cp["p_lateness_gt_ms"].items()}
    p_late = pg[1.0] * float(p_scale)
    mx = float(cp["lateness_ms"]["p100"])
    # conditional bins on a late event (lateness > 1 ms): (1,2], (2, max]
    p12 = (pg[1.0] - pg[2.0]) / pg[1.0]
    p2m = pg[2.0] / pg[1.0]
    return p_late, ((1.0, 2.0, p12), (2.0, mx, p2m))


def draw_episode(model: dict, level: str, seed: int, overrides: dict | None = None, *,
                 plant_has_payload: bool = True) -> EpisodeParams:
    """Per-episode parameter draw. ``level='off'`` gives the identity episode.

    ``plant_has_payload``: the wrist torque gain was MEASURED against the payload-free local model. A sim
    plant that already contains the 0.30 kg pendulum payload gets the payload-corrected gain
    (``PAYLOAD_INERTIA_RATIO``); a payload-free plant (e.g. scene.xml transport runs) gets the raw measured
    gain, so the payload is never double-counted."""
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}, got {level!r}")
    ov = dict(overrides or {})
    bad = set(ov) - set(OVERRIDE_KEYS)
    if bad:
        raise ValueError(f"unknown noise overrides {sorted(bad)}; allowed {OVERRIDE_KEYS}")
    disabled = set(ov.get("disable") or ())
    if level == "off":
        disabled = {"q", "qd", "stale", "late", "delay", "wrist_gain", "friction", "wrist_friction"}
    unknown = disabled - {"q", "qd", "stale", "late", "delay", "wrist_gain", "friction", "wrist_friction"}
    if unknown:
        raise ValueError(f"unknown components to disable: {sorted(unknown)}")
    lv = "realistic" if level == "off" else level
    rng = np.random.default_rng(np.random.SeedSequence(int(seed)))
    # one fixed-order sequence of per-episode draws (a component being disabled still consumes its
    # draw, so toggling one component never reshuffles the others)
    u_stale, u_delay, u_gain, u_fric = rng.random(4)
    # separate stream for the per-joint wrist friction draw: adding it must not reshuffle the draws above
    u_wf = np.random.default_rng(np.random.SeedSequence([int(seed), 7919])).random(3)

    jn = model["joint_order"]
    qstd = np.array([model["joint_position_noise"]["std_rad"][lv][j] for j in jn])
    if "q_std_rad" in ov and ov["q_std_rad"] is not None:
        qstd = _arr6(ov["q_std_rad"], "q_std_rad")
    qstd = qstd * float(ov.get("q_std_scale", 1.0))
    qstep = np.array([model["joint_position_noise"]["quantization_step_rad"][j] for j in jn])
    if not bool(ov.get("quantize", True)):
        qstep = np.zeros(6)
    if "q" in disabled:
        qstd = np.zeros(6)
        qstep = np.zeros(6)

    jv = model["joint_velocity"]
    dband = _arr6(ov["qd_deadband_radps"], "qd_deadband_radps") if ov.get("qd_deadband_radps") is not None \
        else np.full(6, float(jv["deadband_radps"][lv]))
    qdw = float(ov["qd_white_std_radps"]) if ov.get("qd_white_std_radps") is not None \
        else float(jv["white_std_radps"][lv])
    if "qd" in disabled:
        dband = np.zeros(6)
        qdw = 0.0

    sr = model["state_read"]
    if ov.get("stale_p") is not None:
        frac = float(ov["stale_p"])
    elif lv == "realistic":
        frac = float(sr["p_repeated_sample_per_cycle"]["realistic"])
    else:  # worst: per-episode U(0, worst)
        frac = float(u_stale) * float(sr["p_repeated_sample_per_cycle"]["worst"])
    if "stale" in disabled:
        frac = 0.0
    rp = ov.get("stale_run_probs") or {1: 4446.0, 3: 4.0, 4: 2.0}  # MEASURED run_length_counts
    lens = tuple(sorted(int(k) for k in rp))
    pr = np.array([float(rp[k]) if k in rp else float(rp[str(k)]) for k in lens])
    pr = tuple((pr / pr.sum()).tolist())

    p_late, bins = _late_bins(model, float(ov.get("late_p_scale", 1.0)))
    if "late" in disabled:
        p_late = 0.0

    ds = model["actuation"]["delay"]["sim_actuation_delay_steps"]
    if ov.get("delay_steps") is not None:
        delay = int(ov["delay_steps"])
    else:
        lo, hi = ov.get("delay_range") or ((int(ds["realistic"]),) * 2 if lv == "realistic"
                                           else (int(ds["realistic"]), int(ds["worst"])))
        delay = int(lo) + int(math.floor(u_delay * (int(hi) - int(lo) + 1)))
        delay = min(delay, int(hi))
    if "delay" in disabled:
        delay = 0

    # wrist torque gain on the CONTROLLER torque. MEASURED 0.4918 (wrist_1) / 0.4326 (wrist_2) against the
    # payload-free local model; payload-corrected for the sim plant (see PAYLOAD_INERTIA_RATIO).
    g = np.ones(6)
    tg = model["actuation"]["torque_to_accel_gain_vs_model"]
    meas = {"wrist_1": float(tg["wrist_1"]), "wrist_2": float(tg["wrist_2"])}
    corr = {k: meas[k] * (PAYLOAD_INERTIA_RATIO[k] if plant_has_payload else 1.0) for k in meas}
    if ov.get("wrist_gain") is not None:
        w = np.asarray(ov["wrist_gain"], float).reshape(-1)
        g[3:6] = w if w.size == 3 else w[0]
    else:
        if ov.get("wrist_gain_range") is not None:
            lo, hi = (float(x) for x in ov["wrist_gain_range"])
        elif lv == "realistic":
            lo, hi = min(corr.values()), max(corr.values())   # ~0.455 .. 0.518
        else:
            lo, hi = 0.45, 1.0
        gw = lo + u_gain * (hi - lo)
        g[3:6] = gw
    if "wrist_gain" in disabled:
        g = np.ones(6)

    if ov.get("friction_scale") is not None:
        fs = float(ov["friction_scale"])
    else:
        lo, hi = ov.get("friction_scale_range") or ((0.75, 1.25) if lv == "realistic" else (0.5, 1.4))
        fs = float(lo) + u_fric * (float(hi) - float(lo))
    fj = np.ones(6)
    if ov.get("friction_scale_joints") is not None:
        fj = np.asarray(ov["friction_scale_joints"], float).reshape(6)
    elif "friction" not in disabled and "wrist_friction" not in disabled:
        # measured wrist residual replaces the global scale on the wrists: effective multiplier = tau_j / 1.0 Nm,
        # divided by fs because the engines multiply fs * fj
        per = model.get("friction_residual_after_firmware_comp", {}).get("per_joint", {})
        for k, jn_ in enumerate(("wrist_1", "wrist_2", "wrist_3")):
            h = (per.get(jn_) or {}).get("held_without_moving_p99_abs_tau_nm")
            if not h:
                continue
            lo, hi = float(h["p10"]), float(h["p90" if lv == "realistic" else "p100"])
            fj[3 + k] = (lo + u_wf[k] * (hi - lo)) / WRIST_SIM_FRICTIONLOSS_NM / fs
    dj = np.ones(6)
    if ov.get("damping_scale_joints") is not None:
        dj = np.asarray(ov["damping_scale_joints"], float).reshape(6)
    if "friction" in disabled:
        fs = 1.0
        fj = np.ones(6)
        dj = np.ones(6)

    return EpisodeParams(friction_scale_joints=fj, damping_scale_joints=dj,
        level=level, seed=int(seed), q_std_rad=qstd, q_quant_step_rad=qstep, qd_deadband_radps=dband,
        qd_white_std_radps=qdw, stale_fraction=frac, stale_run_lengths=lens, stale_run_probs=pr,
        p_late_per_cycle=p_late, late_bins_ms=bins, delay_steps=delay, wrist_gain=g, friction_scale=fs,
        disabled=tuple(sorted(disabled)), overrides=ov, model_path=str(model.get("_path", "")))


def make_fk(model, site_id: int, joint_ids) -> Callable[[np.ndarray], tuple]:
    """``fk(q6) -> (ee_pos, ee_quat_wxyz, jacobian6x6)`` of the MuJoCo model at joint vector q6,
    on a private scratch MjData (the true data is never touched). Same site, same quaternion and
    Jacobian conventions as ``build_mujoco_state``."""
    import mujoco
    from controller_core.kinematics_utils import rotmat_to_quat
    scratch = mujoco.MjData(model)
    qadr = [int(model.jnt_qposadr[j]) for j in joint_ids]
    jp = np.zeros((3, model.nv))
    jr = np.zeros((3, model.nv))

    def fk(q6):
        for a, v in zip(qadr, q6):
            scratch.qpos[a] = v
        mujoco.mj_kinematics(model, scratch)
        mujoco.mj_comPos(model, scratch)
        pos = np.asarray(scratch.site_xpos[site_id], dtype=np.float64).copy()
        rot = np.asarray(scratch.site_xmat[site_id], dtype=np.float64).reshape(3, 3).copy()
        mujoco.mj_jacSite(model, scratch, jp, jr, site_id)
        return pos, rotmat_to_quat(rot), np.vstack([jp[:, :6], jr[:, :6]]).astype(np.float64)

    return fk


class RealArmNoise:
    """Runtime of one noisy episode. One instance per rollout (it holds the stale / late state).

    ``observe(state)`` -> the state the controller and the guards read. The input state is not
    modified. With level ``off`` (or every observation component disabled) the SAME object is
    returned, so an off run is the plain run.
    """

    def __init__(self, params: EpisodeParams, *, fk: Callable | None = None):
        self.p = params
        self.fk = fk
        ss = np.random.SeedSequence(int(params.seed)).spawn(4)
        self._rng_q = np.random.default_rng(ss[0])
        self._rng_qd = np.random.default_rng(ss[1])
        self._rng_stale = np.random.default_rng(ss[2])
        self._rng_late = np.random.default_rng(ss[3])
        self._start_p = stale_start_prob(params.stale_fraction, params.stale_run_lengths, params.stale_run_probs)
        self._stale_left = 0
        self._after_run = False      # the cycle after a stale run is always fresh (runs never abut)
        self._last: dict[str, Any] | None = None
        self.n_obs = 0
        self.n_stale = 0
        self.n_late_events = 0
        self.n_late_steps = 0
        self.stale_run_hist: dict[int, int] = {}
        self._cur_run = 0
        self._late_left = 0
        self.last_plant_tau: np.ndarray | None = None
        self.last_stale = False
        self._corrupts_obs = bool(np.any(params.q_std_rad > 0) or np.any(params.q_quant_step_rad > 0)
                                  or np.any(params.qd_deadband_radps > 0) or params.qd_white_std_radps > 0
                                  or params.stale_fraction > 0)

    # ------------------------------------------------------------------ observation
    @property
    def active(self) -> bool:
        return self.p.level != "off"

    def _fresh_obs(self, state) -> dict[str, Any]:
        p = self.p
        q_true = np.asarray(state.q, dtype=np.float64).reshape(6)
        qd_true = np.asarray(state.qd, dtype=np.float64).reshape(6)
        q = q_true + self._rng_q.normal(0.0, 1.0, size=6) * p.q_std_rad
        step = p.q_quant_step_rad
        nz = step > 0
        if np.any(nz):
            q = np.where(nz, np.round(q / np.where(nz, step, 1.0)) * np.where(nz, step, 1.0), q)
        qd = qd_true.copy()
        if p.qd_white_std_radps > 0.0:
            qd = qd + self._rng_qd.normal(0.0, p.qd_white_std_radps, size=6)
        qd = np.where(np.abs(qd_true) < p.qd_deadband_radps, 0.0, qd)
        if self.fk is not None:
            ee_pos, ee_quat, jac = self.fk(q)
        else:  # no FK available: keep the true TCP (documented fall-back; the loops always pass fk)
            ee_pos, ee_quat, jac = (np.asarray(state.ee_pos, float).copy(), np.asarray(state.ee_quat, float).copy(),
                                    np.asarray(state.jacobian, float).copy())
        return {"q": q, "qd": qd, "ee_pos": ee_pos, "ee_quat": ee_quat, "jacobian": jac,
                "ee_lin_vel": jac[:3, :] @ qd, "ee_ang_vel": jac[3:, :] @ qd}

    def observe(self, state):
        if not self.active or not self._corrupts_obs:
            self.last_stale = False
            return state
        self.n_obs += 1
        if self._last is not None and self._stale_left > 0:
            stale = True
            self._stale_left -= 1
        elif (self._last is not None and not self._after_run and self._start_p > 0.0
              and self._rng_stale.random() < self._start_p):
            stale = True
            lens, pr = self.p.stale_run_lengths, self.p.stale_run_probs
            run = int(lens[int(self._rng_stale.choice(len(lens), p=np.asarray(pr)))])
            self._stale_left = run - 1
        else:
            stale = False
        self._after_run = stale and self._stale_left == 0
        if stale:
            self.n_stale += 1
            self._cur_run += 1
        else:
            if self._cur_run:
                self.stale_run_hist[self._cur_run] = self.stale_run_hist.get(self._cur_run, 0) + 1
                self._cur_run = 0
            self._last = self._fresh_obs(state)
        self.last_stale = stale
        o = self._last
        return dataclasses.replace(
            state, q=o["q"].copy(), qd=o["qd"].copy(), ee_pos=o["ee_pos"].copy(), ee_quat=o["ee_quat"].copy(),
            ee_lin_vel=o["ee_lin_vel"].copy(), ee_ang_vel=o["ee_ang_vel"].copy(), jacobian=o["jacobian"].copy())

    # ------------------------------------------------------------------ timing / actuation
    def late_check(self) -> int:
        """Call once per controller tick. Returns the number of EXTRA physics steps the previous
        torque command is held (0 on a normal tick)."""
        if not self.active or self.p.p_late_per_cycle <= 0.0:
            return 0
        if self._rng_late.random() >= self.p.p_late_per_cycle:
            return 0
        u = self._rng_late.random()
        acc = 0.0
        lo, hi = self.p.late_bins_ms[-1][0], self.p.late_bins_ms[-1][1]
        for b_lo, b_hi, pr in self.p.late_bins_ms:
            acc += pr
            if u <= acc:
                lo, hi = b_lo, b_hi
                break
        late_ms = lo + self._rng_late.random() * (hi - lo)
        k = max(1, int(round(late_ms / (CONTROL_DT_S * 1e3))))
        self.n_late_events += 1
        self.n_late_steps += k
        return k

    def plant_torque(self, tau_total, tau_controller) -> np.ndarray:
        """Torque written to the plant: the controller part scaled by the per-joint gain
        (gravity / coriolis parts stay at gain 1, as PolyScope adds gravity itself). Identity when
        every gain is 1."""
        tau = np.asarray(tau_total, dtype=np.float64).reshape(6)
        g = self.p.wrist_gain
        if self.active and np.any(g != 1.0):
            tau = tau + (g - 1.0) * np.asarray(tau_controller, dtype=np.float64).reshape(6)
        self.last_plant_tau = tau.copy()
        return tau

    def summary(self) -> dict:
        hist = dict(self.stale_run_hist)
        if self._cur_run:
            hist[self._cur_run] = hist.get(self._cur_run, 0) + 1
        return {**self.p.as_dict(), "observed_cycles": int(self.n_obs), "stale_cycles": int(self.n_stale),
                "stale_fraction_observed": (self.n_stale / self.n_obs) if self.n_obs else 0.0,
                "stale_run_hist": {str(k): v for k, v in sorted(hist.items())},
                "late_events": int(self.n_late_events), "late_extra_steps": int(self.n_late_steps)}


# ----------------------------------------------------------------------------- CLI helpers
def add_noise_arguments(ap, *, include_seed: bool = True) -> None:
    """The shared ``--noise-*`` flags (engine, cascade harness, searches). ``include_seed=False`` when the
    caller already owns a ``--noise-seed`` (the rollout engine's legacy proxy seed)."""
    g = ap.add_argument_group("real-arm noise model (opt-in; default off = bit-identical)")
    g.add_argument("--noise-model", type=Path, default=None,
                   help="noise model JSON (default simulation/real_arm_noise_model_measured.json)")
    g.add_argument("--noise-level", choices=LEVELS, default="off")
    if include_seed:
        g.add_argument("--noise-seed", type=int, default=None, help="episode seed (default: the run's --seed, else 0)")
    g.add_argument("--noise-q-std-scale", type=float, default=None, help="multiply the measured q std")
    g.add_argument("--noise-no-quantize", action="store_true", help="skip encoder-LSB quantisation")
    g.add_argument("--noise-qd-deadband-radps", type=float, default=None)
    g.add_argument("--noise-qd-white-std-radps", type=float, default=None)
    g.add_argument("--noise-stale-p", type=float, default=None, help="per-episode stale-read FRACTION")
    g.add_argument("--noise-late-p-scale", type=float, default=None)
    g.add_argument("--noise-delay-steps", type=int, default=None, help="fixed actuation delay (2 ms steps)")
    g.add_argument("--noise-delay-range", type=int, nargs=2, default=None, metavar=("LO", "HI"))
    g.add_argument("--noise-wrist-gain", type=float, default=None, help="fixed wrist torque gain")
    g.add_argument("--noise-wrist-gain-range", type=float, nargs=2, default=None, metavar=("LO", "HI"))
    g.add_argument("--noise-friction-scale", type=float, default=None)
    g.add_argument("--noise-friction-scale-joints", type=float, nargs=6, default=None,
                   metavar=("J1", "J2", "J3", "J4", "J5", "J6"),
                   help="per-joint multipliers on the sim frictionloss (e.g. 1 1 1 0 0 0 = wrist friction off)")
    g.add_argument("--noise-damping-scale-joints", type=float, nargs=6, default=None,
                   metavar=("J1", "J2", "J3", "J4", "J5", "J6"), help="per-joint multipliers on joint damping")
    g.add_argument("--noise-friction-scale-range", type=float, nargs=2, default=None, metavar=("LO", "HI"))
    g.add_argument("--noise-disable", nargs="*", default=None,
                   choices=("q", "qd", "stale", "late", "delay", "wrist_gain", "friction", "wrist_friction"),
                   help="switch individual components OFF")


def noise_spec_from_args(a, default_seed: int = 0) -> dict | None:
    """argparse namespace -> picklable noise spec (None when the level is off / absent)."""
    level = getattr(a, "noise_level", "off")
    if level in (None, "off"):
        return None
    ov: dict[str, Any] = {}
    for key, attr in (("q_std_scale", "noise_q_std_scale"), ("qd_deadband_radps", "noise_qd_deadband_radps"),
                      ("qd_white_std_radps", "noise_qd_white_std_radps"), ("stale_p", "noise_stale_p"),
                      ("late_p_scale", "noise_late_p_scale"), ("delay_steps", "noise_delay_steps"),
                      ("wrist_gain", "noise_wrist_gain"), ("friction_scale", "noise_friction_scale")):
        v = getattr(a, attr, None)
        if v is not None:
            ov[key] = v
    for key, attr in (("delay_range", "noise_delay_range"), ("wrist_gain_range", "noise_wrist_gain_range"),
                      ("friction_scale_range", "noise_friction_scale_range"),
                      ("friction_scale_joints", "noise_friction_scale_joints"),
                      ("damping_scale_joints", "noise_damping_scale_joints")):
        v = getattr(a, attr, None)
        if v is not None:
            ov[key] = tuple(v)
    if getattr(a, "noise_no_quantize", False):
        ov["quantize"] = False
    if getattr(a, "noise_disable", None):
        ov["disable"] = tuple(a.noise_disable)
    seed = getattr(a, "noise_seed", None)
    return {"model": (None if getattr(a, "noise_model", None) is None else str(a.noise_model)),
            "level": str(level), "seed": int(default_seed if seed is None else seed), "overrides": ov}


def noise_spec_to_cli(spec: dict | None, *, include_seed: bool = True) -> list[str]:
    """Inverse of ``noise_spec_from_args``: the ``--noise-*`` flags of the rollout engine for a spec."""
    if spec is None:
        return []
    out = ["--noise-level", str(spec["level"])]
    if spec.get("model"):
        out += ["--noise-model", str(spec["model"])]
    if include_seed:
        out += ["--noise-seed", str(int(spec.get("seed", 0)))]
    ov = dict(spec.get("overrides") or {})
    flag = {"q_std_scale": "--noise-q-std-scale", "qd_deadband_radps": "--noise-qd-deadband-radps",
            "qd_white_std_radps": "--noise-qd-white-std-radps", "stale_p": "--noise-stale-p",
            "late_p_scale": "--noise-late-p-scale", "delay_steps": "--noise-delay-steps",
            "wrist_gain": "--noise-wrist-gain", "friction_scale": "--noise-friction-scale"}
    for k, f in flag.items():
        if ov.get(k) is not None:
            out += [f, str(ov[k])]
    for k, f in (("delay_range", "--noise-delay-range"), ("wrist_gain_range", "--noise-wrist-gain-range"),
                 ("friction_scale_range", "--noise-friction-scale-range"),
                 ("friction_scale_joints", "--noise-friction-scale-joints"),
                 ("damping_scale_joints", "--noise-damping-scale-joints")):
        if ov.get(k) is not None:
            out += [f, *[str(v) for v in ov[k]]]
    if ov.get("quantize") is False:
        out += ["--noise-no-quantize"]
    if ov.get("disable"):
        out += ["--noise-disable", *[str(v) for v in ov["disable"]]]
    return out


def episode_from_spec(spec: dict | None, *, plant_has_payload: bool = True) -> EpisodeParams | None:
    if spec is None:
        return None
    return draw_episode(load_noise_model(spec.get("model")), spec["level"], int(spec.get("seed", 0)),
                        spec.get("overrides"), plant_has_payload=plant_has_payload)


def graft_observation(state_with_targets, observed):
    """Put the observed measurement fields of ``observed`` onto ``state_with_targets`` (which carries the
    fresh targets / time / mass matrix). Used to hand the SAME sample to the guards after a step and to the
    controller on the next tick."""
    return dataclasses.replace(
        state_with_targets, q=observed.q.copy(), qd=observed.qd.copy(), ee_pos=observed.ee_pos.copy(),
        ee_quat=observed.ee_quat.copy(), ee_lin_vel=observed.ee_lin_vel.copy(),
        ee_ang_vel=observed.ee_ang_vel.copy(), jacobian=observed.jacobian.copy())
