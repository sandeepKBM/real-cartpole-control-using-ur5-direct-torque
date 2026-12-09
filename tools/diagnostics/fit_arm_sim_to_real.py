#!/usr/bin/env python3
"""Fit the MuJoCo torque-sim ARM model to saved REAL UR5e direct-torque runs.   SIM + SAVED DATA ONLY.

No robot, no ssh: this reads saved ``summary.json`` / ``trace.jsonl`` files (read-only) and replays each
run in MuJoCo under a candidate parameter set.

What is fitted (11 numbers; every bound is ASSUMED, marked below):

  frictionloss scale   shoulder_pan, shoulder_lift, elbow, wrist_1   (ln-scale)
  damping scale        shoulder_pan, shoulder_lift, elbow, wrist_1   (ln-scale)
  armature add         shoulder_lift, elbow                          (kg m^2, reflected rotor inertia)
  actuation delay      0..10 control steps of 2 ms on the CONTROLLER torque (FIFO, integer)

The candidate is turned into an ``ArmModelOverlay`` (simulation/arm_model_overlay.py) and replayed through
``tools/ur5e_mujoco_torque_experiments.py::run`` IN PROCESS with the run's own config / profile / parameters
and the real start q. Trace rows are collected in memory (the file writer is swapped for a collector); a test
verifies the collected rows equal the file trace.

Cost per run (all terms are dimensionless "fraction of the real signal", each clipped at TERM_CLIP):

  x   : RMS(line-X_sim - line-X_real) / max|line-X_real - x0|           (time-aligned on the real clock)   W_X   = 3.0
  q   : mean over (lift, elbow, wrist_1, pan) of RMS(dq_sim - dq_real) / max(RMS(dq_real), Q_FLOOR_RAD)    W_Q   = 1.0
  tau : mean over (lift, elbow, wrist_1) of RMS(tau_sim - tau_real) / max(RMS(tau_real), TAU_FLOOR_NM),
        both smoothed by a TAU_SMOOTH_SAMPLES moving average                                              W_TAU = 1.0
  sag : |sag_sim - sag_real| / max(sag_real, SAG_FLOOR_M),  sag = max |z - z0|                             W_SAG = 1.0

  run cost = sum(W_i * term_i) / sum(W_i)  +  W_TERM * (fraction of the real run the sim did NOT reach).
  fit cost = mean of the run costs over FIT_RUNS. There is no regulariser.

Torque convention: real ``tau_controller`` EXCLUDES gravity (PolyScope adds gravity in directTorque); the sim's
``tau_controller`` also excludes gravity (adapter: tau_applied = tau_controller + tau_gravity). With a delay the
sim logs the torque applied this step in ``tau_controller`` and the commanded one in
``tau_controller_commanded``; the REAL trace logs the commanded one, so the commanded one is compared.

Usage (see --help of each sub-command):
  eval   --params JSON|nominal   replay every run, print/write metrics
  fit    ...                     differential_evolution, then the before/after report
  report --params JSON           before/after table incl. held-out runs
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import io
import itertools
import json
import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one thread per worker process; parallelism comes from the pool

import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

REAL_ROOT = Path("/common/users/ss5772/real_Cartpole/outputs/real_hw/2026-12-08_thinkrobot")  # read-only

# --------------------------------------------------------------------------------------------- runs
FIT_RUNS = ("shake1", "F1_m20", "F4_p30", "L1b_minus20")
HOLDOUT_RUNS = ("shake2", "shake2_run1", "F2_p20", "F3_m30")
EXTRA_HOLDOUT_RUNS = ("LF1_minus20", "LF2_plus20", "L2b_plus38")  # extra generalisation check, never fitted
RUN_DIRS = {
    "shake1": "real_xline_lf/shake1",
    "shake2": "real_xline_lf/shake2",
    "shake2_run1": "overwritten_on_thinkrobot/shake2_run1_20-33",
    "F1_m20": "real_xline_lf/F1_m20",
    "F2_p20": "real_xline_lf/F2_p20",
    "F3_m30": "real_xline_lf/F3_m30",
    "F4_p30": "real_xline_lf/F4_p30",
    "LF1_minus20": "real_xline_lf/LF1_minus20",
    "LF2_plus20": "real_xline_lf/LF2_plus20",
    "L1b_minus20": "real_xline_tq/L1b_minus20",
    "L2b_plus38": "real_xline_tq/L2b_plus38",
}
ALL_RUNS = FIT_RUNS + HOLDOUT_RUNS + EXTRA_HOLDOUT_RUNS

# cost weights / floors (ASSUMED: chosen so every term is O(1) when the sim is "off by the signal's own size")
W_X, W_Q, W_TAU, W_SAG, W_TERM = 3.0, 1.0, 1.0, 1.0, 5.0
TERM_CLIP = 3.0
Q_FLOOR_RAD = 0.01  # 0.57 deg: pan moves 0.3 deg, normalising by it would let noise dominate
TAU_FLOOR_NM = 0.5
SAG_FLOOR_M = 0.002
TAU_SMOOTH_SAMPLES = 5  # 10 ms at 500 Hz
FAILED_CANDIDATE_COST = 100.0

# --------------------------------------------------------------------------------------- parameters
JOINTS4 = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint")
PARAM_NAMES = (
    "ln_fl_pan", "ln_fl_lift", "ln_fl_elbow", "ln_fl_wrist_1",
    "ln_damp_pan", "ln_damp_lift", "ln_damp_elbow", "ln_damp_wrist_1",
    "armature_add_lift", "armature_add_elbow",
    "delay_steps",
)
_LN = np.log
# ASSUMED bounds (nominal scale 1.0 = ln 0 inside every range; frictionloss pan/lift/elbow nominal 5.0/6.1/5.0 Nm,
# wrist_1 1.0 Nm; damping 0.4/0.4/0.4/0.15 Nm s/rad; armature 0.1 kg m^2 on every joint already).
PARAM_BOUNDS = (
    (_LN(0.25), _LN(6.0)), (_LN(0.25), _LN(6.0)), (_LN(0.25), _LN(6.0)),   # frictionloss scale pan/lift/elbow  ASSUMED
    (_LN(0.5), _LN(8.0)),                                                  # frictionloss scale wrist_1         ASSUMED (earlier hand fit ~x4)
    (_LN(0.25), _LN(6.0)), (_LN(0.25), _LN(6.0)), (_LN(0.25), _LN(6.0)),   # damping scale pan/lift/elbow       ASSUMED
    (_LN(0.25), _LN(6.0)),                                                 # damping scale wrist_1              ASSUMED
    (0.0, 3.0), (0.0, 3.0),                                                # armature ADD lift/elbow, kg m^2    ASSUMED (rotor*N^2 scale)
    (0.0, 10.0),                                                           # actuation delay, control steps     ASSUMED (0-20 ms)
)
INTEGRALITY = tuple([False] * 10 + [True])
NOMINAL_X = np.array([0.0] * 8 + [0.0, 0.0] + [0.0])


def params_to_overlay(x, name: str = "arm_fit") -> dict[str, Any]:
    x = np.asarray(x, dtype=float)
    fl = {j: float(np.exp(x[i])) for i, j in enumerate(JOINTS4)}
    dp = {j: float(np.exp(x[4 + i])) for i, j in enumerate(JOINTS4)}
    return {
        "name": name,
        "frictionloss_scale": fl,
        "damping_scale": dp,
        "armature_add": {"shoulder_lift_joint": float(x[8]), "elbow_joint": float(x[9])},
        "actuation_delay_steps": int(round(float(x[10]))),
    }


def overlay_to_params(ov: dict[str, Any]) -> np.ndarray:
    return np.array(
        [np.log(ov["frictionloss_scale"].get(j, 1.0)) for j in JOINTS4]
        + [np.log(ov["damping_scale"].get(j, 1.0)) for j in JOINTS4]
        + [ov["armature_add"].get("shoulder_lift_joint", 0.0), ov["armature_add"].get("elbow_joint", 0.0)]
        + [float(ov["actuation_delay_steps"])]
    )


# --------------------------------------------------------------------------------------- real data
@dataclass
class RunSpec:
    name: str
    config: str
    profile: str
    duration_s: float
    move_duration_s: float | None
    target_x_delta_m: float
    osc: tuple[float, float, int] | None
    axis: int
    start_q: list[float]


@dataclass
class Signals:
    """The arrays the cost needs, on the series' own clock. ``t_tau`` is the clock the torque belongs to."""
    t: np.ndarray
    q: np.ndarray
    qd: np.ndarray
    x: np.ndarray       # line-frame (or base) position, N x 3
    tau: np.ndarray     # commanded controller torque (no gravity)
    target_x: np.ndarray
    t_tau: np.ndarray
    terminated_early: str = ""


def load_real(name: str) -> tuple[RunSpec, Signals]:
    d = REAL_ROOT / RUN_DIRS[name]
    s = json.loads((d / "summary.json").read_text())
    rows = []
    with open(d / "trace.jsonl") as fh:
        for ln in fh:
            r = json.loads(ln)
            rows.append((r["time_s"], r["q"], r["qd"], r.get("line_pos") or r["ee_pos"], r["tau_controller"], r["target_x"]))
    t = np.array([r[0] for r in rows])
    sig = Signals(
        t=t, q=np.array([r[1] for r in rows]), qd=np.array([r[2] for r in rows]), x=np.array([r[3] for r in rows]),
        tau=np.array([r[4] for r in rows]), target_x=np.array([r[5] for r in rows]), t_tau=t.copy(),
    )
    prof = s["trajectory_profile"]
    osc = (float(s["osc_amplitude_m"]), float(s["osc_period_s"]), int(s["osc_cycles"])) if prof == "oscillate" else None
    spec = RunSpec(
        name=name, config=str(s["config_path"]), profile=prof, duration_s=float(s["duration_s"]),
        move_duration_s=None if prof == "oscillate" else float(s["move_duration_s"]),
        target_x_delta_m=float(s.get("target_x_delta_m") or 0.0), osc=osc,
        axis=int(s.get("transport_axis_index") or 0), start_q=[float(v) for v in sig.q[0]],
    )
    return spec, sig


@functools.lru_cache(maxsize=None)
def real_cached(name: str) -> tuple[RunSpec, Signals]:
    return load_real(name)


# ------------------------------------------------------------------------------------------ replay
class _MemTraceWriter:
    """Drop-in for ``controller_core.logging_utils.JsonlTraceWriter`` that keeps only what the cost needs."""

    sink: list[dict] = []

    def __init__(self, path):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def write_row(self, row):
        keep = {k: row[k] for k in ("time_s", "q", "qd", "tau_controller", "target_x") if k in row}
        keep["x"] = row.get("line_pos") or row["ee_pos"]
        keep["tau_cmd"] = row.get("tau_controller_commanded", row["tau_controller"])
        self.sink.append(keep)

    def close(self):
        pass


def _argv_for(spec: RunSpec, out_dir: Path, overlay_path: Path | None) -> list[str]:
    a = [
        "--mode", "x-transport-minjerk", "--config", str(REPO_ROOT / spec.config),
        "--start-q-rad", *[repr(v) for v in spec.start_q], "--controller-kind", "impedance",
        "--trajectory-profile", spec.profile, "--duration", repr(spec.duration_s),
        "--transport-axis-index", str(spec.axis), "--seed", "0", "--no-plot", "--output-dir", str(out_dir),
    ]
    if spec.profile == "oscillate":
        A, T, N = spec.osc
        a += ["--osc-amplitude-m", repr(A), "--osc-period-s", repr(T), "--osc-cycles", str(N),
              "--max-tcp-speed-mps", "1.05", "--max-tcp-accel-mps2", "6.0"]  # plan check only (guard flag is off)
    else:
        a += ["--move-duration", repr(spec.move_duration_s), "--target-x-delta", repr(spec.target_x_delta_m)]
    if overlay_path is not None:
        a += ["--arm-model-overlay", str(overlay_path)]
    return a


def replay(spec: RunSpec, overlay: dict[str, Any] | None, scratch_root: str | None = None) -> Signals:
    """Run the sim for ``spec`` under ``overlay`` (None = the shipped model) and return its Signals."""
    import ur5e_mujoco_torque_experiments as exp  # noqa: WPS433 (heavy import, once per process)

    work = Path(tempfile.mkdtemp(prefix="armfit_", dir=scratch_root))
    try:
        ov_path = None
        if overlay is not None:
            ov_path = work / "overlay.json"
            ov_path.write_text(json.dumps(overlay))
        argv = _argv_for(spec, work / "out", ov_path)
        _MemTraceWriter.sink = []
        old_argv, old_writer = sys.argv, exp.JsonlTraceWriter
        sys.argv = ["tools/ur5e_mujoco_torque_experiments.py"] + argv
        exp.JsonlTraceWriter = _MemTraceWriter
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc = exp.run()
        finally:
            sys.argv, exp.JsonlTraceWriter = old_argv, old_writer
        rows = _MemTraceWriter.sink
        if rc not in (0, 1) or not rows:
            raise RuntimeError(f"replay of {spec.name} failed (rc={rc}, rows={len(rows)})")
        summ = json.loads(next((work / "out").rglob("summary.json")).read_text())
        dt = float(summ["control_period_s"])
        t = np.array([r["time_s"] for r in rows])
        return Signals(
            t=t, q=np.array([r["q"] for r in rows]), qd=np.array([r["qd"] for r in rows]),
            x=np.array([r["x"] for r in rows]), tau=np.array([r["tau_cmd"] for r in rows]),
            target_x=np.array([r["target_x"] for r in rows]),
            t_tau=t - dt,  # row k's torque is computed from the state at the START of step k
            terminated_early="" if summ.get("termination_reason") in (None, "duration_complete") else str(summ["termination_reason"]),
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)


# --------------------------------------------------------------------------------------------- cost
def _smooth(a: np.ndarray, n: int = TAU_SMOOTH_SAMPLES) -> np.ndarray:
    if n <= 1:
        return a
    from scipy.ndimage import uniform_filter1d

    return uniform_filter1d(a, size=n, axis=0, mode="nearest")


def _on_real_clock(real: Signals, sim: Signals) -> dict[str, np.ndarray]:
    """Interpolate the sim onto the real run's own time stamps.

    q, qd and x come back RELATIVE to each series' own first sample (the sim's FK differs from the real arm's by
    a small constant offset; the cost compares motion, not absolute pose). The sim's t=0 sample is its first row.
    """
    tr = real.t
    ts = np.concatenate([[0.0], sim.t])
    out: dict[str, np.ndarray] = {}
    for key in ("q", "qd", "x"):
        arr = getattr(sim, key)
        full = np.vstack([arr[0:1], arr])
        rel = full - (full[0:1] if key != "qd" else 0.0)
        out[key] = np.stack([np.interp(tr, ts, rel[:, j]) for j in range(rel.shape[1])], axis=1)
    out["tau"] = np.stack([np.interp(tr, sim.t_tau, sim.tau[:, j]) for j in range(6)], axis=1)
    out["target_x"] = np.interp(tr, sim.t_tau, sim.target_x)
    return out


def run_cost_terms(real: Signals, sim: Signals) -> dict[str, float]:
    s = _on_real_clock(real, sim)
    t_end_sim = float(sim.t[-1])
    reach = float(np.clip(t_end_sim / max(float(real.t[-1]), 1e-9), 0.0, 1.0))
    m = real.t <= t_end_sim
    if m.sum() < 10:
        return {"x": TERM_CLIP, "q": TERM_CLIP, "tau": TERM_CLIP, "sag": TERM_CLIP, "missing": 1.0 - reach, "cost": FAILED_CANDIDATE_COST}

    def rms(a):
        return float(np.sqrt(np.mean(np.square(a))))

    xr = real.x[:, 0] - real.x[0, 0]
    xs = s["x"][:, 0]
    x_term = rms((xs - xr)[m]) / max(float(np.max(np.abs(xr))), 1e-3)
    dqr = real.q - real.q[0]
    dqs = s["q"]
    q_terms = [rms((dqs[:, j] - dqr[:, j])[m]) / max(rms(dqr[m, j]), Q_FLOOR_RAD) for j in (1, 2, 3, 0)]  # lift elbow w1 pan
    tr_s, ts_s = _smooth(real.tau), _smooth(s["tau"])
    tau_terms = [rms((ts_s[:, j] - tr_s[:, j])[m]) / max(rms(tr_s[m, j]), TAU_FLOOR_NM) for j in (1, 2, 3)]
    sag_r = float(np.max(np.abs(real.x[:, 2] - real.x[0, 2])))
    sag_s = float(np.max(np.abs(s["x"][m, 2])))
    sag_term = abs(sag_s - sag_r) / max(sag_r, SAG_FLOOR_M)
    terms = {
        "x": min(x_term, TERM_CLIP), "q": min(float(np.mean(q_terms)), TERM_CLIP),
        "tau": min(float(np.mean(tau_terms)), TERM_CLIP), "sag": min(sag_term, TERM_CLIP),
    }
    base = (W_X * terms["x"] + W_Q * terms["q"] + W_TAU * terms["tau"] + W_SAG * terms["sag"]) / (W_X + W_Q + W_TAU + W_SAG)
    terms["missing"] = 1.0 - reach
    terms["cost"] = float(base + W_TERM * (1.0 - reach))
    terms["q_by_joint"] = dict(zip(("lift", "elbow", "wrist_1", "pan"), q_terms))
    terms["tau_by_joint"] = dict(zip(("lift", "elbow", "wrist_1"), tau_terms))
    return terms


def trace_metrics(spec: RunSpec, sig: Signals) -> dict[str, float]:
    """Table metrics, on the series' own clock. Same definitions for real and sim."""
    t = sig.t
    x = sig.x[:, 0] - sig.x[0, 0]
    dt = float(np.median(np.diff(t)))
    tx = sig.target_x - sig.target_x[0]
    if spec.profile == "oscillate":  # an.py definition: cross-correlation lag of x behind the target, t < 4.5 s
        m = t < 4.5
        lags = np.arange(0, int(0.3 / dt))
        c = [np.dot(x[m][k:], tx[m][: m.sum() - k]) for k in lags]
        lag = float(lags[int(np.argmax(c))] * dt)
    else:  # time between the target and x reaching 50% of the commanded travel
        half = 0.5 * float(tx[-1])
        sgn = 1.0 if half >= 0 else -1.0
        it = int(np.argmax(sgn * (tx - half) >= 0))
        ix = int(np.argmax(sgn * (x - half) >= 0)) if np.any(sgn * (x - half) >= 0) else len(x) - 1
        lag = float(t[ix] - t[it])
    w1 = np.degrees(sig.q[:, 3] - sig.q[0, 3])
    tau_abs = np.abs(sig.tau).max(0)
    return {
        "stroke_plus_cm": float(x.max() * 100), "stroke_minus_cm": float(-x.min() * 100), "lag_ms": lag * 1e3,
        "peak_tau_lift_nm": float(tau_abs[1]), "peak_tau_elbow_nm": float(tau_abs[2]), "peak_tau_wrist1_nm": float(tau_abs[3]),
        "z_sag_mm": float(np.abs(sig.x[:, 2] - sig.x[0, 2]).max() * 1e3),
        "w1_max_deg": float(np.abs(w1).max()), "w1_end_deg": float(w1[-1]), "peak_qd_radps": float(np.abs(sig.qd).max()),
    }


# ------------------------------------------------------------------------------------ DE objective
_COUNTER = itertools.count()


def _eval_one(args) -> tuple[str, dict]:
    name, overlay, scratch_root = args
    spec, real = real_cached(name)
    sim = replay(spec, overlay, scratch_root)
    return name, {"terms": run_cost_terms(real, sim), "real_metrics": trace_metrics(spec, real),
                  "sim_metrics": trace_metrics(spec, sim), "terminated_early": sim.terminated_early,
                  "sim_end_s": float(sim.t[-1])}


def evaluate_overlay(overlay: dict[str, Any] | None, runs, scratch_root: str | None = None, workers: int = 1) -> dict[str, dict]:
    jobs = [(n, overlay, scratch_root) for n in runs]
    if workers > 1:
        import multiprocessing as mp

        with mp.get_context("fork").Pool(min(workers, len(jobs))) as pool:
            res = pool.map(_eval_one, jobs)
    else:
        res = [_eval_one(j) for j in jobs]
    return dict(res)


def objective(x) -> float:
    """Top-level (picklable) DE objective: mean run cost over FIT_RUNS. Any failure -> FAILED_CANDIDATE_COST."""
    try:
        ov = params_to_overlay(x)
        costs = []
        for name in FIT_RUNS:
            spec, real = real_cached(name)
            costs.append(run_cost_terms(real, replay(spec, ov, os.environ.get("ARMFIT_SCRATCH")))["cost"])
        return float(np.mean(costs))
    except Exception as exc:  # noqa: BLE001 -- a bad candidate must not kill the pool
        print(f"[objective] candidate failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return FAILED_CANDIDATE_COST


# ------------------------------------------------------------------------------------------- report
_TABLE_COLS = (
    ("stroke_plus_cm", "stroke+ cm", "{:.2f}"), ("stroke_minus_cm", "stroke- cm", "{:.2f}"), ("lag_ms", "lag ms", "{:.0f}"),
    ("peak_tau_lift_nm", "tau lift Nm", "{:.1f}"), ("peak_tau_elbow_nm", "tau elbow Nm", "{:.1f}"),
    ("peak_tau_wrist1_nm", "tau w1 Nm", "{:.1f}"), ("z_sag_mm", "Z sag mm", "{:.1f}"),
    ("w1_max_deg", "w1 max deg", "{:.1f}"), ("w1_end_deg", "w1 end deg", "{:.1f}"), ("peak_qd_radps", "peak qd", "{:.2f}"),
)


def markdown_table(before: dict, after: dict) -> str:
    hdr = "| run | set | source | " + " | ".join(c[1] for c in _TABLE_COLS) + " | cost |\n"
    hdr += "|" + "---|" * (len(_TABLE_COLS) + 4) + "\n"
    lines = [hdr.rstrip("\n")]
    # header separator already included above
    for name in before:
        grp = "FIT" if name in FIT_RUNS else ("HELD-OUT" if name in HOLDOUT_RUNS else "extra held-out")
        for src, d, with_cost in (("real", before[name]["real_metrics"], None), ("sim before", before[name]["sim_metrics"], before[name]["terms"]["cost"]),
                                  ("sim after", after[name]["sim_metrics"], after[name]["terms"]["cost"])):
            cells = " | ".join(fmt.format(d[k]) for k, _, fmt in _TABLE_COLS)
            cost = "" if with_cost is None else f"{with_cost:.3f}"
            lines.append(f"| {name} | {grp} | {src} | {cells} | {cost} |")
    return "\n".join(lines) + "\n"


def build_report(x_best, out_dir: Path, provenance: dict[str, Any], scratch_root: str | None = None, workers: int = 1) -> dict[str, Any]:
    ov_after = params_to_overlay(x_best, name="arm_fit_real_2026-12-08")
    before = evaluate_overlay(None, ALL_RUNS, scratch_root, workers)
    after = evaluate_overlay(ov_after, ALL_RUNS, scratch_root, workers)

    def mean_cost(res, names):
        return float(np.mean([res[n]["terms"]["cost"] for n in names]))

    summary = {
        "fit_runs": list(FIT_RUNS), "holdout_runs": list(HOLDOUT_RUNS), "extra_holdout_runs": list(EXTRA_HOLDOUT_RUNS),
        "mean_cost": {
            "fit": {"before": mean_cost(before, FIT_RUNS), "after": mean_cost(after, FIT_RUNS)},
            "holdout": {"before": mean_cost(before, HOLDOUT_RUNS), "after": mean_cost(after, HOLDOUT_RUNS)},
            "extra_holdout": {"before": mean_cost(before, EXTRA_HOLDOUT_RUNS), "after": mean_cost(after, EXTRA_HOLDOUT_RUNS)},
        },
        "per_run": {n: {"cost_before": before[n]["terms"]["cost"], "cost_after": after[n]["terms"]["cost"],
                        "terms_before": before[n]["terms"], "terms_after": after[n]["terms"],
                        "real": before[n]["real_metrics"], "sim_before": before[n]["sim_metrics"],
                        "sim_after": after[n]["sim_metrics"], "sim_end_s_before": before[n]["sim_end_s"],
                        "sim_end_s_after": after[n]["sim_end_s"], "terminated_early_after": after[n]["terminated_early"]}
                    for n in ALL_RUNS},
    }
    pinned = []
    for i, (nm, (lo, hi)) in enumerate(zip(PARAM_NAMES, PARAM_BOUNDS)):
        v = float(x_best[i])
        span = hi - lo
        if v <= lo + 0.02 * span:
            pinned.append({"param": nm, "value": v, "bound": "lower", "bound_value": lo})
        elif v >= hi - 0.02 * span:
            pinned.append({"param": nm, "value": v, "bound": "upper", "bound_value": hi})
    result = {
        "overlay": ov_after,
        "x_best": [float(v) for v in x_best], "param_names": list(PARAM_NAMES),
        "param_bounds": [[float(a), float(b)] for a, b in PARAM_BOUNDS],
        "bounds_pinned_within_2pct": pinned,
        "cost_weights": {"W_X": W_X, "W_Q": W_Q, "W_TAU": W_TAU, "W_SAG": W_SAG, "W_TERM": W_TERM, "TERM_CLIP": TERM_CLIP,
                         "Q_FLOOR_RAD": Q_FLOOR_RAD, "TAU_FLOOR_NM": TAU_FLOOR_NM, "SAG_FLOOR_M": SAG_FLOOR_M},
        "provenance": provenance, "summary": summary,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "fit_result.json").write_text(json.dumps(result, indent=2))
    (out_dir / "before_after_table.md").write_text(markdown_table(before, after))
    # the overlay the sim loads via --arm-model-overlay (plain overlay keys + provenance)
    (out_dir / "arm_model_overlay.json").write_text(json.dumps({**ov_after, "provenance": {
        "fit_runs": list(FIT_RUNS), "holdout_runs": list(HOLDOUT_RUNS), "source": "tools/diagnostics/fit_arm_sim_to_real.py",
        **{k: v for k, v in provenance.items() if k in ("seed", "popsize", "maxiter", "git_head")}}}, indent=2))
    return result


def _git_head() -> str:
    import subprocess

    try:
        return subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


# ------------------------------------------------------------------------------------------- main
def _load_x(arg: str) -> np.ndarray:
    if arg == "nominal":
        return NOMINAL_X.copy()
    d = json.loads(Path(arg).read_text())
    if "x_best" in d:
        return np.asarray(d["x_best"], float)
    return overlay_to_params(d.get("overlay", d))


def cmd_eval(a) -> int:
    ov = None if a.params == "nominal" else params_to_overlay(_load_x(a.params))
    res = evaluate_overlay(ov, a.runs or ALL_RUNS, workers=a.workers)
    for n, r in res.items():
        print(n, "cost %.3f" % r["terms"]["cost"], {k: round(v, 3) for k, v in r["terms"].items() if isinstance(v, float)})
        print("   real", {k: round(v, 2) for k, v in r["real_metrics"].items()})
        print("   sim ", {k: round(v, 2) for k, v in r["sim_metrics"].items()})
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))
    return 0


def cmd_report(a) -> int:
    x = _load_x(a.params)
    build_report(x, Path(a.out_dir), {"seed": None, "git_head": _git_head(), "note": "report only"}, os.environ.get("ARMFIT_SCRATCH"), a.workers)
    return 0


def cmd_fit(a) -> int:
    from scipy.optimize import differential_evolution
    from scipy.stats import qmc

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(PARAM_BOUNDS)
    lo = np.array([b[0] for b in PARAM_BOUNDS])
    hi = np.array([b[1] for b in PARAM_BOUNDS])
    npop = a.popsize * n
    if a.resume and (out_dir / "population.npz").exists():
        z = np.load(out_dir / "population.npz")
        init = z["population"]
        print(f"[fit] resuming from population.npz ({len(init)} members)", flush=True)
    else:
        init = lo + qmc.Sobol(d=n, scramble=True, seed=a.seed).random(npop) * (hi - lo)
        init[0] = NOMINAL_X  # the shipped model is always a member, so the fit cannot end worse than it
        hint = NOMINAL_X.copy()
        hint[3] = np.log(4.0)  # earlier hand fit: wrist_1 frictionloss ~x4 matched the real wrist_1 torque
        init[1] = hint
        init[:, 10] = np.round(init[:, 10])
    t0 = time.time()
    log = open(out_dir / "progress.jsonl", "a")
    state = {"gen": 0}

    def callback(intermediate_result):
        state["gen"] += 1
        el = time.time() - t0
        rec = {"gen": state["gen"], "elapsed_s": round(el, 1), "best_cost": float(intermediate_result.fun),
               "best_x": [float(v) for v in intermediate_result.x]}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        (out_dir / "best_so_far.json").write_text(json.dumps({**rec, "overlay": params_to_overlay(intermediate_result.x)}, indent=2))
        print(f"[fit] gen {state['gen']} t={el:.0f}s best={rec['best_cost']:.4f}", flush=True)
        return el > a.time_limit_s  # True stops the run cleanly

    import multiprocessing as mp

    # an explicit FORK pool (scipy's own workers=int pool follows the interpreter's default start method, which
    # can be forkserver and needs AF_UNIX sockets some hosts/sandboxes refuse). The pool is created BEFORE any
    # heavy import so workers start light and load their own copies lazily.
    with mp.get_context("fork").Pool(a.workers) as pool:
        res = differential_evolution(
            objective, PARAM_BOUNDS, seed=a.seed, popsize=a.popsize, maxiter=a.maxiter, init=init, tol=a.tol,
            mutation=(0.5, 1.0), recombination=0.7, polish=False, updating="deferred", workers=pool.map,
            integrality=list(INTEGRALITY), callback=callback, strategy="best1bin",
        )
    x_best = np.asarray(res.x, float)
    x_best[10] = np.round(x_best[10])
    np.savez(out_dir / "population.npz", population=res.population, energies=res.population_energies)
    prov = {"seed": a.seed, "popsize": a.popsize, "maxiter": a.maxiter, "workers": a.workers, "fit_cost": float(res.fun),
            "nfev": int(res.nfev), "nit": int(res.nit), "de_message": str(res.message), "wall_s": round(time.time() - t0, 1),
            "git_head": _git_head(), "host": os.uname().nodename, "slurm_cpus": os.environ.get("SLURM_CPUS_ON_NODE")}
    build_report(x_best, out_dir, prov, os.environ.get("ARMFIT_SCRATCH"), a.workers)
    (out_dir / "DONE").write_text("done\n")
    print("[fit] finished", json.dumps(prov), flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval", help="replay runs under a parameter set (JSON or 'nominal') and print metrics")
    e.add_argument("--params", default="nominal")
    e.add_argument("--runs", nargs="*", default=None)
    e.add_argument("--out", default=None)
    e.add_argument("--workers", type=int, default=1)
    r = sub.add_parser("report", help="before/after table incl. held-out runs for a saved fit_result.json / overlay JSON")
    r.add_argument("--params", required=True)
    r.add_argument("--out-dir", required=True)
    r.add_argument("--workers", type=int, default=1)
    f = sub.add_parser("fit", help="differential_evolution over the 11 parameters, then the report")
    f.add_argument("--out-dir", required=True)
    f.add_argument("--popsize", type=int, default=15)
    f.add_argument("--maxiter", type=int, default=60)
    f.add_argument("--workers", type=int, default=1)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--tol", type=float, default=0.002)
    f.add_argument("--time-limit-s", type=float, default=1e9, help="stop cleanly after the generation that crosses this")
    f.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv)
    return {"eval": cmd_eval, "report": cmd_report, "fit": cmd_fit}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
