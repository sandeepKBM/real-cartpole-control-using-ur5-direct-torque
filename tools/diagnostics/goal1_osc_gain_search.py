#!/usr/bin/env python3
"""Sim-only Optuna search for the OSC task gains at the Goal 1 start pose.

Why: on the real arm (2026-11-30, outputs/real_pendulum/xport_tq_p05) a +5 cm / 3 s
direct-torque X move at GOAL1_W2NEG90_Q stalled on stiction and dipped 18 mm in Z.
Sim reproduces it; ``lambda_diagonal_shaping`` removes the Z dip but X tracking stays
friction-limited. This searches the task-space acceleration gains (inertia-shaped OSC)
for tracking + low Y/Z/orientation drift, with every guard unchanged.

One trial = one gain vector, evaluated on every cell of
(target_x_delta in --deltas) x (move_duration in --move-durations), both signs, through
the normal sim rollout (tools/ur5e_mujoco_torque_experiments.py --mode
x-transport-minjerk) at --start-q-rad. Per-trial configs are written under the output
dir; no repo config is modified. Optuna ask/tell with a PROCESS pool (threads would
serialise on the GIL, CLAUDE.md §7). Results append to trials.jsonl (crash-safe);
re-running with the same --out resumes from it.

Score (lower is better). Any cell that does not end ``duration_complete`` (a guard
fired) costs 100. Otherwise per cell:
  3*|final_x_error|/|dx| + 1.5*max_abs_x_error/|dx|        (X tracking dominates: the
                                                             pendulum needs X)
  + max_abs_y_drift/5mm + max_abs_z_drift/5mm + max_abs_orientation_error/0.1rad
  + 20*max(0, max_abs_orientation_error - 0.15rad)/0.1rad   (margin to the 0.25 guard)
averaged over cells, plus a fast-oscillation term (real arm, 2026-11-30: sim-tuned gains
went into a ~40 Hz oscillation that sim without actuation delay could not see):
  hf = max over 1 s windows of the max-joint rms of (qd - 25 ms moving average)
  + hf/0.005 + 50*max(0, hf - 0.01)/0.01      [rad/s]
With --delays, every cell also runs at each actuation delay (control steps) and with the
sim TCP-accel guard (noise-robust preset) on, as on the real arm. On resume / --warm-start, stored trials are RE-SCORED from their
cells with the current formula, so a scoring change never mixes two objectives.

Offline only: never connects to hardware.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from simulation.real_arm_noise import noise_spec_from_args  # noqa: E402
PY = sys.executable
GOAL1_Q = [-2.3688, -2.1801, -1.8838, -0.7962, -1.5707963267948966, 0.0206]
BASE_CONFIG = REPO / "config" / "ur5e_real_pendulum_goal1_osc.yaml"
SPACE = {  # task-space ACCELERATION gains (task_space_inertia_shaping: true)
    "kp_x": (300.0, 4000.0, True),
    "kd_x": (20.0, 200.0, True),
    "kp_y": (80.0, 3000.0, True),
    "kd_y": (10.0, 150.0, True),
    "kp_z": (120.0, 3000.0, True),
    "kd_z": (15.0, 150.0, True),
    "kd_joint": (1.0, 12.0, False),
    "kp_posture": (3.0, 80.0, True),
    "kd_posture": (3.0, 25.0, False),
    # orientation: plain task rotation PD (kp_rot=0 in the base = damping only) and the
    # dedicated wrist-only orientation PD (wrist_orientation_task, CLAUDE.md §3)
    "kp_rot": (0.0, 60.0, False),
    "kd_rot": (2.0, 30.0, False),
    "kp_rot_wrist": (0.0, 60.0, False),
    "kd_rot_wrist": (0.0, 30.0, False),
}
CATEGORICAL = {"wrist_orientation_task": (False, True)}
DEFAULTS_FOR_OLD_TRIALS = {"kp_rot": 0.0, "kd_rot": 10.0, "kp_rot_wrist": 0.0, "kd_rot_wrist": 0.0,
                           "wrist_orientation_task": False}
FAIL_PENALTY = 100.0


def write_trial_config(base: dict, gains: dict, diag: bool, path: Path) -> None:
    cfg = json.loads(json.dumps(base))
    cfg["controller"]["gains"].update({k: float(v) for k, v in gains.items() if k in SPACE})
    cfg["controller"]["wrist_orientation_task"] = bool(gains.get("wrist_orientation_task", False))
    cfg["controller"]["lambda_diagonal_shaping"] = bool(diag)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))


def hf_osc_rms(trace: Path, period_s: float = 0.002, half_win: int = 12, win: int = 500) -> float:
    import numpy as np

    qd = np.array([json.loads(line)["qd"] for line in trace.read_text().splitlines()])
    if len(qd) < 2 * half_win + 2:
        return 0.0
    k = 2 * half_win + 1
    pad = np.pad(qd, ((half_win, half_win), (0, 0)), mode="edge")
    c = np.cumsum(np.vstack([np.zeros((1, qd.shape[1])), pad]), axis=0)
    hp = qd - (c[k:] - c[:-k]) / k
    win = min(win, len(hp))
    return float(max(np.sqrt(np.mean(hp[i:i + win] ** 2, axis=0)).max()
                     for i in range(0, len(hp) - win + 1, 100)))


def run_cell(cfg_path: Path, dx: float, move_s: float, hold_s: float, out: Path, seed: int,
             keep_traces: bool = False, delay: int = 0, noise_spec: dict | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", MUJOCO_GL="egl")
    cmd = [PY, str(REPO / "tools" / "ur5e_mujoco_torque_experiments.py"), "--mode", "x-transport-minjerk",
           "--config", str(cfg_path), "--start-q-rad", *[str(v) for v in GOAL1_Q],
           "--target-x-delta", str(dx), "--move-duration", str(move_s),
           "--duration", str(move_s + hold_s), "--seed", str(seed), "--no-plot", "--output-dir", str(out)]
    if delay:
        cmd += ["--actuation-delay-steps", str(delay), "--enable-tcp-accel-guard", "--tcp-accel-guard-noise-robust"]
    elif noise_spec is not None:  # the noise episode supplies the delay; the guard stays on as on the real arm
        cmd += ["--enable-tcp-accel-guard", "--tcp-accel-guard-noise-robust"]
    if noise_spec is not None:
        # real-arm noise model (simulation/real_arm_noise.py): noisy/stale observation, delay / wrist gain /
        # friction drawn per episode. The episode seed is --seed (the run seed) + the spec seed.
        from simulation.real_arm_noise import noise_spec_to_cli
        cmd += noise_spec_to_cli({**noise_spec, "seed": int(noise_spec.get("seed", 0)) + int(seed)})
    p = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=1800)
    summaries = sorted(out.glob("**/summary.json"))
    if not summaries:  # rc=1 alone is NOT an error: the rollout exits 1 when a guard fires
        return {"ok": False, "termination_reason": f"rollout_error rc={p.returncode}", "stderr": p.stderr[-400:]}
    s = json.loads(summaries[-1].read_text())
    keys = ("termination_reason", "achieved_x_delta_m", "final_x_error_m", "max_abs_x_error_m",
            "max_abs_y_drift_m", "max_abs_z_drift_m", "max_abs_orientation_error_rad", "max_abs_qd_radps")
    r = {k: s.get(k) for k in keys}
    r["ok"] = s.get("termination_reason") == "duration_complete"
    traces = sorted(out.glob("**/trace.jsonl"))
    r["hf_qd_rms"] = hf_osc_rms(traces[-1]) if traces else None
    r["delay"] = delay
    if not keep_traces:  # per-step traces are ~1 MB/cell; a search keeps summaries only (re-run a trial for its trace)
        for tr in out.glob("**/trace.jsonl"):
            tr.unlink()
    return r


def cell_cost(dx: float, r: dict) -> float:
    if not r.get("ok"):
        return FAIL_PENALTY
    a = abs(dx)
    orient = abs(r["max_abs_orientation_error_rad"])
    hf = float(r.get("hf_qd_rms") or 0.0)
    return (3.0 * abs(r["final_x_error_m"]) / a + 1.5 * abs(r["max_abs_x_error_m"]) / a
            + abs(r["max_abs_y_drift_m"]) / 0.005 + abs(r["max_abs_z_drift_m"]) / 0.005
            + orient / 0.1 + 20.0 * max(0.0, orient - 0.15) / 0.1
            + hf / 0.005 + 50.0 * max(0.0, hf - 0.01) / 0.01)


def rescore(rec: dict) -> float:
    return sum(cell_cost(c["dx"], c) for c in rec["cells"]) / len(rec["cells"])


def evaluate(trial_id: int, gains: dict, args_d: dict) -> dict:
    out = Path(args_d["out"]) / f"trial_{trial_id:05d}"
    out.mkdir(parents=True, exist_ok=True)
    base = yaml.safe_load(Path(args_d["base_config"]).read_text())
    cfg_path = out / "config.yaml"
    write_trial_config(base, gains, args_d["diag"], cfg_path)
    cells, costs = [], []
    t0 = time.time()
    for delay in args_d["delays"]:
        for move_s in args_d["move_durations"]:
            for mag in args_d["deltas"]:
                for sign in (1, -1):
                    dx = sign * mag
                    r = run_cell(cfg_path, dx, move_s, args_d["hold_s"], out / f"d{delay}_dx{dx:+.3f}_T{move_s:g}",
                                 args_d["seed"], args_d["keep_traces"], delay, args_d.get("noise_spec"))
                    r.update(dx=dx, move_s=move_s)
                    cells.append(r)
                    costs.append(cell_cost(dx, r))
    return {"trial": trial_id, "gains": gains, "score": sum(costs) / len(costs),
            "n_fail": sum(1 for c in cells if not c.get("ok")), "cells": cells, "wall_s": time.time() - t0}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in CATCH_COMMANDS:  # end-to-end catch objective (arm B); see catch_main
        return catch_main(argv)
    return transport_main(argv)


def transport_main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-trials", type=int, default=300)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base-config", type=Path, default=BASE_CONFIG)
    ap.add_argument("--no-diag", action="store_true", help="search WITHOUT lambda_diagonal_shaping")
    ap.add_argument("--deltas", type=float, nargs="+", default=[0.02, 0.05], help="magnitudes; both signs run")
    ap.add_argument("--move-durations", type=float, nargs="+", default=[1.0, 3.0])
    ap.add_argument("--hold-s", type=float, default=3.0)
    ap.add_argument("--keep-traces", action="store_true", help="keep per-cell trace.jsonl (~1 MB each)")
    from simulation.real_arm_noise import add_noise_arguments
    add_noise_arguments(ap)
    ap.add_argument("--delays", type=int, nargs="+", default=[0],
                    help="actuation delays (control steps) every cell is run at; >0 also enables the sim TCP-accel guard")
    ap.add_argument("--enqueue-config", type=Path, nargs="*", default=[],
                    help="configs whose gains are evaluated first as reference trials")
    ap.add_argument("--warm-start", type=Path, nargs="*", default=[],
                    help="other trials.jsonl files to re-score and seed TPE with (gains outside SPACE are skipped)")
    args = ap.parse_args(argv)

    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    args.out.mkdir(parents=True, exist_ok=True)
    log = args.out / "trials.jsonl"
    args_d = {"out": str(args.out), "base_config": str(args.base_config), "diag": not args.no_diag,
              "deltas": args.deltas, "move_durations": args.move_durations, "hold_s": args.hold_s, "seed": args.seed,
              "keep_traces": args.keep_traces, "delays": args.delays,
              "noise_spec": noise_spec_from_args(args, default_seed=0)}
    (args.out / "search_args.json").write_text(json.dumps({**args_d, "n_trials": args.n_trials,
                                                          "workers": args.workers, "space": SPACE}, indent=2))
    dists = {k: optuna.distributions.FloatDistribution(lo, hi, log=lg) for k, (lo, hi, lg) in SPACE.items()}
    dists.update({k: optuna.distributions.CategoricalDistribution(list(v)) for k, v in CATEGORICAL.items()})
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=args.seed, n_startup_trials=24))
    done = []

    def seed_from(path: Path, own: bool) -> int:
        n = 0
        for line in path.read_text().splitlines():
            rec = json.loads(line)
            if own:
                done.append(rec)
            if any(c["termination_reason"].startswith("rollout_error") for c in rec["cells"]):
                continue  # pre-fix runs where a guard trip was mis-read; no usable data
            g = {**DEFAULTS_FOR_OLD_TRIALS, **rec["gains"]}
            if not all(SPACE[k][0] <= g[k] <= SPACE[k][1] for k in SPACE):
                continue
            study.add_trial(optuna.trial.create_trial(params={k: g[k] for k in dists},
                                                      distributions=dists, value=rescore(rec)))
            n += 1
        return n

    if log.exists():
        print(f"resumed {seed_from(log, own=True)} trials from {log}", flush=True)
    for ws in args.warm_start:
        print(f"warm-started {seed_from(ws, own=False)} trials from {ws}", flush=True)
    next_id = max([r["trial"] for r in done], default=-1) + 1
    if not done:  # baseline first: the gains the real arm ran with today
        base_gains = yaml.safe_load(args.base_config.read_text())["controller"]["gains"]
        study.enqueue_trial({**{k: float(base_gains.get(k, DEFAULTS_FOR_OLD_TRIALS.get(k, 0.0))) for k in SPACE},
                             "wrist_orientation_task": False})
        for ec in args.enqueue_config:
            c = yaml.safe_load(ec.read_text())["controller"]
            study.enqueue_trial({**{k: float(c["gains"].get(k, DEFAULTS_FOR_OLD_TRIALS.get(k, 0.0))) for k in SPACE},
                                 "wrist_orientation_task": bool(c.get("wrist_orientation_task", False))})

    pending: dict = {}
    with cf.ProcessPoolExecutor(max_workers=args.workers) as pool:
        while next_id < args.n_trials or pending:
            while next_id < args.n_trials and len(pending) < args.workers:
                t = study.ask(dists)
                pending[pool.submit(evaluate, next_id, dict(t.params), args_d)] = t
                next_id += 1
            fin, _ = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
            for f in fin:
                t = pending.pop(f)
                try:
                    rec = f.result()
                except Exception as exc:  # noqa: BLE001 - one bad trial must not end the search
                    study.tell(t, state=optuna.trial.TrialState.FAIL)
                    print(f"trial failed: {exc!r}", flush=True)
                    continue
                rec["score"] = rescore(rec)
                study.tell(t, rec["score"])
                with log.open("a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                best = study.best_trial
                print(f"[{time.strftime('%H:%M:%S')}] trial {rec['trial']} score={rec['score']:.3f} "
                      f"fails={rec['n_fail']} wall={rec['wall_s']:.0f}s | best={best.value:.3f}", flush=True)
    return 0


# =====================================================================================
# End-to-end CATCH objective (arm B, 2026-12-03)
# =====================================================================================
#
# One inner-loop OSC gain set searched JOINTLY with the LQR K / a_max and the swing-up gains,
# scored end to end (swing-up -> switch at |s| <= 1.2 -> 10 s hold) through the real
# ``Goal1Cascade`` law in ``pendulum_goal1_cascade_sim.run_goal1_cascade_sim`` (called, never
# edited). Every rollout also REPLAYS the real arm's ``hardware.safety.CartesianMoveMonitor``
# built from the ``r3_flip_hold`` stage envelope of ``config/ur5e_real_pendulum_goal1_osc_tuned_v2_modelrate.yaml``
# (model TCP speed/accel, |qd|, high-frequency qd vibration guard) and the tip_floor rule, on the
# per-tick states recorded from the sim; a hard trip of any of them fails the rollout. The
# harness's own ``ImpedanceSafetyMonitor`` (|qd| 3.0, NaN, joint limits; tube = advisory under
# guard_profile workspace) is live inside the rollout. No guard is disabled anywhere.
#
# Sub-commands (first argv word): catch-probe, catch-search, catch-worker, catch-validate,
# catch-transport, catch-write. Offline only.

CATCH_COMMANDS = ("catch-probe", "catch-search", "catch-worker", "catch-validate", "catch-transport",
                  "catch-write")
TUNED_V2 = REPO / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v2.yaml"
MODELRATE = REPO / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v2_modelrate.yaml"
BUNDLE = REPO / "config" / "real_pendulum_goal1_params.json"
RATE_STAGE = "r3_flip_hold"
HOLD_S = 10.0
CONTROL_DT_S = 0.002
FALL_PHI_RAD = 0.7   # r3_flip_hold fall_phi_rad (envelope); also used for "time upright"
SETTLE_PHI_RAD = 0.05

# Search box. "log": the DE coordinate is log10(value). Upper bounds of kp_z/kd_z/kp_rot/kd_rot/
# kd_joint are tuned_v2's own values and kd_x <= 84 (real-arm oscillation constraint, brief
# 2026-12-03: the real tuned_v1 40 Hz oscillation was mostly rotation + vz). Posture gains and the
# (inert, wrist_orientation_task false) wrist-rot gains stay at tuned_v2's values.
CATCH_SPACE = (
    ("kp_x", 150.0, 1500.0, "log"),
    ("kd_x", 15.0, 84.0, "lin"),
    ("kp_y", 40.0, 2800.0, "log"),
    ("kd_y", 5.0, 120.0, "lin"),         # 40 (search1, pinned) -> 80 (search2, 76.9) -> 120 (search3)
    ("kp_z", 60.0, 2369.276, "log"),
    ("kd_z", 8.0, 30.608, "lin"),
    ("kp_rot", 0.0, 40.26, "lin"),
    ("kd_rot", 4.0, 26.319, "lin"),
    ("kd_joint", 1.5, 9.18, "lin"),
    ("diag", 0.0, 1.0, "bool"),          # lambda_diagonal_shaping
    ("K0", -80.0, 30.0, "lin"),          # LQR K = [x, v, phi, phidot] as Goal1Cascade takes it
    ("K1", -250.0, 0.0, "lin"),
    ("K2", 200.0, 1600.0, "lin"),
    ("K3", 0.0, 160.0, "lin"),
    ("lqr_a_max", 3.0, 10.0, "lin"),
    ("k_e", 60.0, 3000.0, "log"),        # search1 bound 900 pinned (896.9)
    ("su_a_max", 3.0, 14.0, "lin"),
    ("k_pos", 4.0, 80.0, "log"),         # search1 bound 40 pinned (38.4)
    ("k_vel", 2.0, 20.0, "log"),
    ("kick_amplitude_m", 0.05, 0.22, "lin"),  # search1 bound 0.18 pinned (0.179)
    ("kick_duration_s", 0.3, 0.9, "lin"),
)
INNER_GAIN_KEYS = ("kp_x", "kd_x", "kp_y", "kd_y", "kp_z", "kd_z", "kp_rot", "kd_rot", "kd_joint")
TUNED_V2_CAPS = {"kp_z": 2369.276, "kd_z": 30.608, "kp_rot": 40.26, "kd_rot": 26.319, "kd_joint": 9.18,
                 "kd_x": 84.0}

GEN3_K = [9.157, -134.145, 732.033, 69.691]       # WP6 DE gen3 on the friction_ff loop (delay robust)
GEN3_A_MAX = 9.68


def _bundle_swingup() -> dict:
    b = json.loads(BUNDLE.read_text())
    return {k: float(v) for k, v in b["swingup"].items() if isinstance(v, (int, float))}


def named_params(name: str) -> dict:
    """Reference parameter sets (decoded form) used as probes and as DE seeds."""
    v2 = yaml.safe_load(TUNED_V2.read_text())["controller"]
    g2 = v2["gains"]
    b = json.loads(BUNDLE.read_text())
    su = _bundle_swingup()
    ff_inner = {"kp_x": 400.0, "kd_x": 40.0, "kp_y": 80.0, "kd_y": 15.0, "kp_z": 120.0, "kd_z": 20.0,
                "kp_rot": 0.0, "kd_rot": 10.0, "kd_joint": 4.0, "diag": False}
    v2_inner = {k: float(g2[k]) for k in INNER_GAIN_KEYS}
    v2_inner["diag"] = bool(v2.get("lambda_diagonal_shaping", False))
    wp6_inner = dict(v2_inner, kp_x=400.0, kd_x=40.0, kp_y=80.0, kd_y=15.0, kp_z=120.0, kd_z=20.0, diag=False)
    old_lqr = {"K": [float(k) for k in b["lqr"]["K"]], "lqr_a_max": float(b["lqr"]["a_max"])}
    gen3 = {"K": list(GEN3_K), "lqr_a_max": GEN3_A_MAX}
    table = {
        "ffgains_gen3": {**ff_inner, **gen3},
        "ffgains_oldK": {**ff_inner, **old_lqr},
        "wp6cand_gen3": {**wp6_inner, **gen3},
        "tuned_v2_gen3": {**v2_inner, **gen3},
        "tuned_v2_oldK": {**v2_inner, **old_lqr},
        "tuned_v2_kdx40_gen3": {**dict(v2_inner, kd_x=40.0), **gen3},
    }
    p = dict(table[name])
    p["swingup"] = dict(su)
    return p


def decode(x) -> dict:
    """DE vector -> parameter dict {inner gains..., diag, K, lqr_a_max, swingup}."""
    vals = {}
    for (name, lo, hi, kind), xi in zip(CATCH_SPACE, x):
        if kind == "log":
            v = float(10.0 ** float(xi))
        elif kind == "bool":
            v = bool(float(xi) >= 0.5)
        else:
            v = float(xi)
        if kind != "bool":
            v = min(max(v, lo), hi)
        vals[name] = v
    p = {k: vals[k] for k in INNER_GAIN_KEYS}
    p["diag"] = vals["diag"]
    p["K"] = [vals["K0"], vals["K1"], vals["K2"], vals["K3"]]
    p["lqr_a_max"] = vals["lqr_a_max"]
    p["swingup"] = {"k_e": vals["k_e"], "a_max": vals["su_a_max"], "k_pos": vals["k_pos"],
                    "k_vel": vals["k_vel"], "kick_amplitude_m": vals["kick_amplitude_m"],
                    "kick_duration_s": vals["kick_duration_s"]}
    return p


def encode(p: dict):
    import numpy as np

    flat = {k: p[k] for k in INNER_GAIN_KEYS}
    flat["diag"] = 1.0 if p["diag"] else 0.0
    flat.update({f"K{i}": float(p["K"][i]) for i in range(4)})
    flat["lqr_a_max"] = p["lqr_a_max"]
    su = p["swingup"]
    flat.update({"k_e": su["k_e"], "su_a_max": su["a_max"], "k_pos": su["k_pos"], "k_vel": su["k_vel"],
                 "kick_amplitude_m": su["kick_amplitude_m"], "kick_duration_s": su["kick_duration_s"]})
    out = []
    for name, lo, hi, kind in CATCH_SPACE:
        v = min(max(float(flat[name]), lo), hi)
        out.append(math.log10(v) if kind == "log" else v)
    return np.asarray(out, dtype=float)


def de_bounds():
    return [((math.log10(lo), math.log10(hi)) if kind == "log" else (lo, hi)) for _, lo, hi, kind in CATCH_SPACE]


def params_key(p: dict) -> str:
    import hashlib

    blob = json.dumps(p, sort_keys=True, default=float, separators=(",", ":"))
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def write_catch_config(p: dict, ff: bool, path: Path, base: Path = TUNED_V2, header: str = "") -> Path:
    """tuned_v2 + the inner-loop gains of ``p`` + friction_feedforward ``ff``; ``hardware`` removed
    (SIM-ONLY scratch). Verified by re-parsing through ``from_controller_yaml_section``."""
    from controller_core.x_axis_cartesian_impedance import CartesianImpedanceConfig

    d = yaml.safe_load(Path(base).read_text())
    for k in INNER_GAIN_KEYS:
        d["controller"]["gains"][k] = float(p[k])
    d["controller"]["lambda_diagonal_shaping"] = bool(p["diag"])
    d["controller"]["friction_feedforward"] = bool(ff)
    d.pop("hardware", None)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(header + yaml.safe_dump(d, sort_keys=False), encoding="utf-8")
    c = CartesianImpedanceConfig.from_controller_yaml_section(yaml.safe_load(tmp.read_text())["controller"])
    for k in INNER_GAIN_KEYS:
        assert abs(float(getattr(c, k)) - float(p[k])) < 1e-9, (k, getattr(c, k), p[k])
    assert bool(c.lambda_diagonal_shaping) == bool(p["diag"])
    assert bool(c.friction_feedforward) == bool(ff)
    os.replace(tmp, path)
    return path


# ------------------------------- worlds ---------------------------------------------

def make_world(wid: str, seed: int, *, delay: int, latency_ms: float, fs: float, rod_scale: float, ff: bool) -> dict:
    return {"wid": wid, "seed": int(seed), "delay": int(delay), "latency_ms": float(latency_ms),
            "fs": float(fs), "rod_scale": float(rod_scale), "ff": bool(ff)}


def attach_noise(worlds: list[dict], spec: dict | None) -> list[dict]:
    """Opt-in real-arm noise (simulation/real_arm_noise.py) on every world. The noise episode then OWNS the
    actuation delay and the friction scale (world delay -> 0 so the drawn delay is used, world fs -> 1.0 so the
    friction scale is not drawn twice); the encoder latency / rod scale / ff of the world stay. The episode
    seed is the spec seed + the world seed (distinct per world, reproducible). ``None`` -> unchanged."""
    if spec is None:
        return worlds
    out = []
    for w in worlds:
        w = dict(w)
        w["noise"] = {**spec, "seed": int(spec.get("seed", 0)) + int(w["seed"])}
        w["delay"] = 0
        w["fs"] = 1.0
        out.append(w)
    return out


def random_worlds(n: int, base_seed: int, *, delay: int, latency_ms=None, fs=None, ff=None,
                  prefix: str = "v") -> list[dict]:
    """``n`` worlds with sim seeds base_seed..base_seed+n-1. Unfixed factors are drawn per world
    from rng(base_seed): latency U{2..8} ms (integers), frictionloss scale {0.3, 1.0}, rod scale
    U[0.95, 1.05], controller friction_feedforward {off, on}."""
    import numpy as np

    rng = np.random.default_rng(int(base_seed) + 7919)
    out = []
    for i in range(n):
        lat = float(rng.integers(2, 9)) if latency_ms is None else float(latency_ms)
        f = float(rng.choice([0.3, 1.0])) if fs is None else float(fs)
        r = float(rng.uniform(0.95, 1.05))
        e = bool(rng.integers(0, 2)) if ff is None else bool(ff)
        out.append(make_world(f"{prefix}{base_seed + i}", base_seed + i, delay=delay, latency_ms=lat, fs=f,
                              rod_scale=r, ff=e))
    return out


SEARCH_SEED_BASE = 1000      # search worlds use sim seeds 1000..1099
VALIDATION_SEED_BASE = 50000  # validation uses 50000+ (disjoint from every search seed)


def search_worlds() -> list[dict]:
    """Fixed, balanced search set (common random numbers for every candidate): 12 worlds at delay 3
    = {fs 1.0, 0.3} x {ff off, on} x 3 latencies (one per band 2-3 / 4-6 / 7-8 ms), plus 4 at
    delay 5 (fs x ff, latency U{2..8}). Rod scale U[0.95, 1.05]. The first 4 are the racing stage."""
    import numpy as np

    rng = np.random.default_rng(20261203)
    worlds = []
    s = SEARCH_SEED_BASE
    for fs in (1.0, 0.3):
        for ff in (False, True):
            for band in ((2, 3), (4, 6), (7, 8)):
                worlds.append(make_world(f"s{s}", s, delay=3, latency_ms=float(rng.integers(band[0], band[1] + 1)),
                                         fs=fs, rod_scale=float(rng.uniform(0.95, 1.05)), ff=ff))
                s += 1
    for fs in (1.0, 0.3):
        for ff in (False, True):
            worlds.append(make_world(f"s{s}", s, delay=5, latency_ms=float(rng.integers(2, 9)), fs=fs,
                                     rod_scale=float(rng.uniform(0.95, 1.05)), ff=ff))
            s += 1
    # racing stage first: one per (fs, ff) cell, mixed latency band and delay
    first = [worlds[2], worlds[3], worlds[7], worlds[15]]
    return first + [w for w in worlds if w not in first]


# ------------------------------- one rollout ----------------------------------------

def _encoder(latency_ms: float) -> dict:
    from tools.diagnostics import pendulum_goal1_cascade_sim as g1sim

    b = json.loads(BUNDLE.read_text())
    e = dict(g1sim.REALISTIC_ENCODER)
    e.update({"latency_ms": float(latency_ms), "ls_n": int(b["estimator"]["n"]),
              "ls_order": int(b["estimator"]["order"])})
    return e


def stage_move_limits(config: Path = MODELRATE, stage: str = RATE_STAGE):
    """``CartesianMoveLimits`` of the real loop's stage envelope (same builder the real loop uses;
    a pure function -- nothing here opens a connection)."""
    from hardware.pendulum_osc_transport import build_stage_envelope

    cfg = yaml.safe_load(Path(config).read_text())
    env = build_stage_envelope(dict(cfg["controller"].get("safety") or {}), dict(cfg["envelopes"][stage] or {}))
    return env.move_limits, env


def _rotvec_from_mat(m):
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(m).as_rotvec()


def replay_rate_guards(rec: dict, limits) -> dict:
    """Replay ``CartesianMoveMonitor`` (model TCP rate source) on recorded per-tick states.

    Returns the first HARD trip (time, reason) or None, and the peak values of the monitor's own
    estimates (model TCP speed, gap-N accel, hf qd RMS) over the whole rollout."""
    import types

    import numpy as np
    import hardware.safety as hws
    from hardware.safety import CartesianMoveMonitor

    # The monitor takes dt = max(nominal, measured WALL time since the last check). Replayed
    # offline, wall time is meaningless (a descheduled replay on a loaded host read as a 100 ms
    # cycle and invented a 74 mm model/measured mismatch), so the module's clock is replaced by
    # the SIM clock for the replay (restored in finally): measured dt == 2 ms, as on a loop that
    # keeps its deadline.
    clock = {"ns": 0}
    real_time = hws.time
    hws.time = types.SimpleNamespace(monotonic_ns=lambda: clock["ns"])
    try:
        q, qd, pos, rv, jac = rec["q"], rec["qd"], rec["pos"], rec["rotvec"], rec["jac"]
        # A start-anchored workspace volume (x_line_cylinder) is anchored at this record's start
        # tool point, on a private copy so records never share an anchor.
        if getattr(limits, "workspace_volume", None) is not None:
            import copy

            from controller_core.workspace_volume import anchor_volume_from_points
            limits = copy.deepcopy(limits)
            anchor_volume_from_points(limits.workspace_volume, {"tcp": np.asarray(pos[0], float)}, force=True)
        mon = CartesianMoveMonitor(limits, jacobian_available=True)
        pose0 = np.concatenate([pos[0], rv[0]])
        mon.set_start(pose0, 0, model_reference_position=pos[0], start_qd=qd[0], start_jacobian=jac[0],
                      nominal_dt_s=CONTROL_DT_S)
        trip = None
        pk = {"tcp_speed_mps": 0.0, "tcp_accel_mps2": 0.0, "qd_hf_rms_radps": 0.0}
        for i in range(len(q)):
            clock["ns"] = int(round((i + 1) * CONTROL_DT_S * 1e9))
            pose = np.concatenate([pos[i], rv[i]])
            d = mon.check(q=q[i], qd=qd[i], tcp_pose=pose, target_tcp_pose=pose, orientation_error_rad=0.0,
                          axis_target_moving=True, dt_s=CONTROL_DT_S, jacobian=jac[i])
            for k in pk:
                v = d.details.get(k)
                if v is not None:
                    pk[k] = max(pk[k], float(v))
            if trip is None and not d.ok:
                trip = {"t_s": i * CONTROL_DT_S, "reason": d.reason}
    finally:
        hws.time = real_time
    return {"trip": trip, "peaks": pk}


def floor_clearance(rec: dict, pendulum_section: dict | None, every: int = 5) -> dict:
    """Min over ticks of (z - radius) of every FK body/tool point (controller_core.workspace_points,
    the real loop's point set) with the TRUE hinge angle; plus the FK tip-centre z (tip_floor)."""
    import numpy as np
    from controller_core.workspace_points import PendulumGeometry, WorkspacePointModel

    wm = WorkspacePointModel(pendulum=PendulumGeometry.from_section(pendulum_section or {}))
    best = float("inf"); worst = None; tip = float("inf")
    for i in range(0, len(rec["q"]), every):
        ps = wm.point_set(rec["q"][i], float(rec["theta"][i]))
        c = np.asarray(ps.positions)[:, 2] - np.asarray(ps.radii)
        j = int(np.argmin(c))
        if c[j] < best:
            best, worst = float(c[j]), ps.names[j]
        if "pendulum_tip" in ps.names:
            tip = min(tip, float(np.asarray(ps.positions)[ps.names.index("pendulum_tip"), 2]))
    return {"min_body_floor_clearance_m": best, "worst_point": worst,
            "min_fk_tip_z_m": None if tip == float("inf") else tip}


_CATCH_RIG = None


def _catch_rig():
    global _CATCH_RIG
    if _CATCH_RIG is None:
        from tools.diagnostics import pendulum_goal1_cascade_sim as g1sim

        _CATCH_RIG = g1sim.make_rig()
    return _CATCH_RIG


def run_world(p: dict, world: dict, *, cfg_dir: Path, hold_s: float = HOLD_S, duration_s: float | None = None,
              K_override=None, keep_series: bool = False) -> dict:
    """One end-to-end flip_hold rollout of parameter set ``p`` in ``world``; returns a compact record
    (JSON-able) with success, switch state, settle, rate/vibration replay and spatial metrics."""
    import contextlib

    import mujoco
    import numpy as np

    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from tools.diagnostics import pendulum_goal1_cascade_sim as g1sim

    t0 = time.time()
    rig = _catch_rig()
    model = rig["model"]
    cfg_path = Path(cfg_dir) / f"{params_key({k: p[k] for k in (*INNER_GAIN_KEYS, 'diag')})}_ff{int(world['ff'])}.yaml"
    if not cfg_path.exists():
        write_catch_config(p, world["ff"], cfg_path)
    b = json.loads(BUNDLE.read_text())
    cc = {k: float(b["constants"][k]) for k in ("omega", "i_pivot", "mgr", "e_top")}
    if duration_s is None:
        duration_s = 20.0 + hold_s
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "/pendulum_hinge")
    padr = int(model.jnt_qposadr[jid])
    buf = {"q": [], "qd": [], "pos": [], "rotvec": [], "jac": [], "theta": []}
    noisy = bool(world.get("noise"))
    # With noise on, the production-monitor replay below must read what the real guards read: the OBSERVED
    # (noisy / deadbanded / stale, TCP = FK of noisy q) state, one sample per executed control tick. The truth
    # buffer above is kept for the physical floor-clearance check.
    obs_buf = {"q": [], "qd": [], "pos": [], "rotvec": [], "jac": []}

    def obs_hook(st):
        obs_buf["q"].append(np.array(st.q, dtype=float)); obs_buf["qd"].append(np.array(st.qd, dtype=float))
        obs_buf["pos"].append(np.array(st.ee_pos, dtype=float))
        obs_buf["rotvec"].append(g1sim._rotvec_from_quat_wxyz(st.ee_quat))
        obs_buf["jac"].append(np.array(st.jacobian, dtype=float))

    orig = g1sim.build_mujoco_state

    def recording_build_state(model_, data_, *a, **kw):
        st = orig(model_, data_, *a, **kw)
        buf["q"].append(np.array(st.q, dtype=float)); buf["qd"].append(np.array(st.qd, dtype=float))
        buf["pos"].append(np.array(st.ee_pos, dtype=float))
        buf["rotvec"].append(_rotvec_from_mat(np.array(data_.site_xmat[kw["site_id"]]).reshape(3, 3)))
        buf["jac"].append(np.array(st.jacobian, dtype=float)); buf["theta"].append(float(data_.qpos[padr]))
        return st

    K = list(p["K"]) if K_override is None else list(K_override)
    g1sim.build_mujoco_state = recording_build_state
    try:
        r = g1sim.run_goal1_cascade_sim(
            model, frictionloss_scale=world["fs"], rod_scale=world["rod_scale"], mode="flip_hold",
            swingup=dict(p["swingup"]), K=K, lqr_a_max=float(p["lqr_a_max"]),
            hanging_angle=rig["hanging_angle"], inverted_angle=rig["inverted_angle"],
            constants=rig["constants"], config_path=cfg_path, arm_q=rig["arm_q"],
            duration_s=float(duration_s), hold_s=float(hold_s), s_switch=float(b["switch"]["s_switch"]),
            phi_switch_max_rad=float(b["switch"]["phi_switch_max_rad"]), v_max=float(b["lqr"]["v_max"]),
            encoder=_encoder(world["latency_ms"]), seed=int(world["seed"]),
            actuation_delay_steps=int(world["delay"]), guard_profile="workspace", cascade_constants=cc,
            **({"noise": world["noise"], "observed_state_hook": obs_hook} if noisy else {}))
    finally:
        g1sim.build_mujoco_state = orig
    with contextlib.suppress(Exception):
        r.pop("history", None)
    series = {k: np.asarray(v) for k, v in buf.items()}
    limits, env = stage_move_limits()
    rep = replay_rate_guards({k: np.asarray(v) for k, v in obs_buf.items()} if noisy else series, limits)
    pend_sec = yaml.safe_load(MODELRATE.read_text()).get("pendulum")
    fc = floor_clearance(series, pend_sec)
    inv = float(rig["inverted_angle"])
    phi = np.array([math.atan2(math.sin(th - inv), math.cos(th - inv)) for th in series["theta"]])
    sw = r["switch"]
    n = len(phi)
    t_end = n * CONTROL_DT_S
    upright_s = settle_s = None
    if sw is not None:
        i0 = int(round(sw["t_s"] / CONTROL_DT_S))
        post = np.abs(phi[i0:])
        fell = np.nonzero(post > FALL_PHI_RAD)[0]
        upright_s = (fell[0] if len(fell) else len(post)) * CONTROL_DT_S
        out_band = np.nonzero(post > SETTLE_PHI_RAD)[0]
        settle_s = 0.0 if not len(out_band) else (out_band[-1] + 1) * CONTROL_DT_S
        if out_band.size and out_band[-1] + 1 >= len(post):
            settle_s = None  # never settled inside the band
    tip_trip = None
    if fc["min_fk_tip_z_m"] is not None and env.min_tip_z_m is not None and fc["min_fk_tip_z_m"] < env.min_tip_z_m:
        tip_trip = f"tip_floor: {fc['min_fk_tip_z_m']:.4f} < {env.min_tip_z_m}"
    rate_trip = rep["trip"]
    success = bool(r["flip_and_hold"] and rate_trip is None and tip_trip is None)
    e = r["envelope"]
    out = {
        "world": world, "K": K, "success": success, "switched": bool(r["switched"]),
        "flip_and_hold": bool(r["flip_and_hold"]), "held": bool(r["held"]),
        "harness_guard": r["guard_reason"], "harness_guard_t_s": r["guard_t_s"],
        "rate_trip": rate_trip, "tip_trip": tip_trip,
        "switch": None if sw is None else {
            "t_s": sw["t_s"], "phi_rad": sw["phi_from_inverted_rad"], "thetadot": sw["thetadot_radps"],
            "s_true": sw["unstable_mode_s"], "s_seen": sw["seen_unstable_mode_s"], "cart_v": sw["target_x_vel_mps"]},
        "min_abs_s_swingup": r["min_abs_unstable_mode_during_swingup"],
        "hold_s_target": float(hold_s), "hold_duration_s": r["hold_duration_s"], "upright_s": upright_s,
        "settle_s": settle_s, "final_abs_phi_rad": r["final_abs_phi_rad"],
        "max_abs_phi_after_switch_rad": r["max_abs_phi_after_switch_rad"],
        "peaks": {**rep["peaks"], "qd_radps": float(max(e["max_abs_qd_radps"])),
                  "tcp_speed_harness_mps": e["max_tcp_speed_mps"], "orientation_rad": e["max_orientation_error_rad"],
                  "cart_accel_cmd_mps2": r["max_abs_cart_accel_cmd_mps2"]},
        "max_abs_x_dev_m": e["max_abs_x_dev_m"], "max_abs_y_dev_m": e["max_abs_y_dev_m"],
        "max_abs_z_dev_m": e["max_abs_z_dev_m"], "min_tip_z_m": r["min_tip_z_m"], **fc,
        "tube_advisory_steps": r["conditions"]["tube_advisory_steps"], "t_end_s": t_end,
        # what the rollout ACTUALLY ran with (read back from the harness, not from the request)
        "applied": {"delay": r["conditions"]["actuation_delay_steps"],
                    "latency_ms": None if r["encoder"] is None else r["encoder"]["config"]["latency_ms"],
                    "ls_n": None if r["encoder"] is None else r["encoder"]["config"]["ls_n"],
                    "ls_order": None if r["encoder"] is None else r["encoder"]["config"]["ls_order"],
                    "fs": r["conditions"]["frictionloss_scale"], "rod_scale": r["conditions"]["rod_scale"],
                    "guard_profile": r["conditions"]["guard_profile"], "config": str(cfg_path),
                    "lqr_K": r["conditions"]["lqr_K"], "swingup": r["conditions"]["swingup"]},
        "wall_s": time.time() - t0,
    }
    out["cost"] = world_cost(out)
    if keep_series:
        out["_series"] = series
    return out


def world_cost(r: dict) -> float:
    """Lower is better. Failure dominates (>= 5); then how far it got; then catch quality (|s| at
    switch, settle, final |phi|); plus soft margins to the r3_flip_hold rate/vibration limits
    (penalised above 60-80% of the limit) and to the 3 cm y/z tube (advisory on the arm)."""
    hold = float(r["hold_s_target"])
    c = 0.0 if r["success"] else 5.0
    if not r["switched"]:
        s_min = r.get("min_abs_s_swingup")
        c += 4.0 + min(5.0 if s_min is None else float(s_min), 5.0) / 5.0
    else:
        up = min(float(r["upright_s"] or 0.0), hold)
        if r["rate_trip"] is not None and r["switch"] is not None:
            up = min(up, max(0.0, r["rate_trip"]["t_s"] - r["switch"]["t_s"]))
        c += 3.0 * (1.0 - up / hold)
        c += 0.5 * min(abs(float(r["switch"]["s_true"])) / 1.2, 2.0)
        c += 1.0 * min(float(r["final_abs_phi_rad"]), 0.35) / 0.35
        c += 0.5 * (1.0 if r["settle_s"] is None else min(float(r["settle_s"]), hold) / hold)
    pk = r["peaks"]
    c += 2.0 * max(0.0, pk["qd_hf_rms_radps"] / 0.03 - 0.6)
    c += 1.0 * max(0.0, pk["tcp_accel_mps2"] / 17.1 - 0.8)
    c += 1.0 * max(0.0, pk["tcp_speed_mps"] / 1.5 - 0.8)
    c += 1.0 * max(0.0, pk["qd_radps"] / 3.0 - 0.8)
    c += 0.5 * max(0.0, (float(r["max_abs_y_dev_m"]) - 0.03) / 0.03)
    c += 0.5 * max(0.0, (float(r["max_abs_z_dev_m"]) - 0.03) / 0.03)
    # drive travel beyond the r3_flip_hold max_drive_travel_m (0.25 m; advisory under the
    # workspace profile, but it is real floor space): 1.0 per 0.1 m over
    c += 10.0 * max(0.0, float(r.get("max_abs_x_dev_m") or 0.0) - 0.25)
    return float(c)


# ------------------------------- task execution -------------------------------------

def _task_id(p: dict, world: dict, tag: str = "") -> str:
    return f"{params_key(p)}_{world['wid']}{tag}"


TRANSPORT_TERM_CELLS = ((0.05, 3.0), (-0.05, 3.0))   # real gate: +-5 cm / 3 s
TRANSPORT_TERM_HOLD_S = 2.0
TRANSPORT_TERM_DELAY = 3


def transport_cell_cost(r: dict) -> float:
    """+-5 cm sim transport (no pendulum; ff off as the real config; delay 3; sim TCP-accel guard
    ON): the real gate wants Y/Z <= 5 mm and no fast oscillation. 2 per 5 mm of max(|Y|,|Z|) drift
    above 1 mm (capped), +1 if a guard ended the cell (tuned_v2 itself trips the sim 0.5 m/s^2
    accel guard on the 3 s move, so this stays mild), hf penalty as in ``cell_cost``."""
    if r.get("max_abs_y_drift_m") is None:
        return 12.0
    yz = max(abs(float(r["max_abs_y_drift_m"])), abs(float(r["max_abs_z_drift_m"] or 0.0)))
    hf = float(r.get("hf_qd_rms") or 0.0)
    return (min(2.0 * max(0.0, yz - 0.001) / 0.005, 10.0) + (0.0 if r.get("ok") else 1.0)
            + hf / 0.005 + 50.0 * max(0.0, hf - 0.01) / 0.01)


def _run_transport_task(task: dict) -> dict:
    p = task["params"]
    out = Path(task["cfg_dir"]).parent / "transport_cells" / task["task_id"]
    cfg = write_catch_config(p, False, Path(task["cfg_dir"]) / f"{params_key({k: p[k] for k in (*INNER_GAIN_KEYS, 'diag')})}_ff0.yaml")
    nz = task.get("noise")
    r = run_cell(cfg, task["dx"], task["move_s"], TRANSPORT_TERM_HOLD_S, out, 0, keep_traces=False,
                 delay=(0 if nz else TRANSPORT_TERM_DELAY), noise_spec=nz)
    r.update(dx=task["dx"], move_s=task["move_s"], kind="transport")
    r["tcost"] = transport_cell_cost(r)
    return r


def _run_task(task: dict) -> dict:
    os.environ.setdefault("MUJOCO_GL", "egl")
    if task.get("kind") == "transport":
        try:
            rec = _run_transport_task(task)
        except Exception as exc:  # noqa: BLE001
            rec = {"error": repr(exc), "kind": "transport", "tcost": 12.0}
        rec["task_id"] = task["task_id"]
        return rec
    try:
        rec = run_world(task["params"], task["world"], cfg_dir=Path(task["cfg_dir"]), hold_s=task["hold_s"],
                        duration_s=task.get("duration_s"), K_override=task.get("K_override"))
    except Exception as exc:  # noqa: BLE001 - one bad rollout must not end a search; scored as failure
        import traceback

        rec = {"world": task["world"], "error": repr(exc), "traceback": traceback.format_exc()[-2000:],
               "success": False, "cost": 20.0}
    rec["task_id"] = task["task_id"]
    return rec


class LocalBackend:
    def __init__(self, workers: int):
        self.workers = int(workers)

    def run(self, tasks: list[dict]) -> dict:
        if self.workers <= 1:
            return {t["task_id"]: _run_task(t) for t in tasks}
        import multiprocessing as mp

        with mp.get_context("spawn").Pool(self.workers) as pool:
            res = pool.map(_run_task, tasks, chunksize=1)
        return {r["task_id"]: r for r in res}


class QueueBackend:
    """File queue on shared storage: ``todo/`` -> (rename) ``claimed/`` -> ``done/``. Any number of
    ``catch-worker`` processes on any hosts drain it. Results in ``done/`` double as the
    evaluation cache, so a restarted search replays finished rollouts instantly (resume)."""

    def __init__(self, qdir: Path, stale_s: float = 1200.0, poll_s: float = 3.0):
        self.q = Path(qdir)
        for d in ("todo", "claimed", "done"):
            (self.q / d).mkdir(parents=True, exist_ok=True)
        self.stale_s = stale_s
        self.poll_s = poll_s

    def cached(self, tid: str):
        f = self.q / "done" / f"{tid}.json"
        if f.exists():
            try:
                return json.loads(f.read_text())
            except Exception:  # noqa: BLE001 - partially visible on NFS; treat as missing
                return None
        return None

    def run(self, tasks: list[dict]) -> dict:
        out, want = {}, {}
        for t in tasks:
            r = self.cached(t["task_id"])
            if r is not None:
                out[t["task_id"]] = r
                continue
            want[t["task_id"]] = t
            f = self.q / "todo" / f"{t['task_id']}.json"
            if not f.exists() and not any((self.q / "claimed").glob(f"{t['task_id']}.json__*")):
                tmp = self.q / "todo" / f".{t['task_id']}.tmp"
                tmp.write_text(json.dumps(t))
                os.replace(tmp, f)
        last_requeue = time.time()
        while want:
            time.sleep(self.poll_s)
            for tid in list(want):
                r = self.cached(tid)
                if r is not None:
                    out[tid] = r
                    want.pop(tid)
            if time.time() - last_requeue > 60.0:
                last_requeue = time.time()
                now = time.time()
                for c in (self.q / "claimed").glob("*.json__*"):
                    tid = c.name.split(".json__")[0]
                    if tid in want:
                        try:
                            if now - c.stat().st_mtime > self.stale_s:
                                os.replace(c, self.q / "todo" / f"{tid}.json")
                                print(f"requeued stale {tid}", flush=True)
                        except FileNotFoundError:
                            pass
        return out


def _worker_loop(qdir: str, idx: int) -> None:
    import socket

    q = Path(qdir)
    tag = f"{socket.gethostname()}_{os.getpid()}"
    idle = 0
    while not (q / "STOP").exists():
        todo = sorted((q / "todo").glob("*.json"))
        claimed = None
        for f in todo[idx % 7::1] + todo[: idx % 7]:
            dst = q / "claimed" / f"{f.name}__{tag}"
            try:
                os.rename(f, dst)
                claimed = dst
                break
            except (FileNotFoundError, OSError):
                continue
        if claimed is None:
            idle += 1
            time.sleep(min(2.0 + 0.1 * idle, 10.0))
            continue
        idle = 0
        try:
            task = json.loads(claimed.read_text())
        except Exception:  # noqa: BLE001
            continue
        rec = _run_task(task)
        tmp = q / "done" / f".{task['task_id']}.{tag}.tmp"
        tmp.write_text(json.dumps(rec, default=float))
        os.replace(tmp, q / "done" / f"{task['task_id']}.json")
        try:
            claimed.unlink()
        except FileNotFoundError:
            pass


def make_backend(spec: str):
    kind, _, arg = spec.partition(":")
    if kind == "local":
        return LocalBackend(int(arg or 1))
    if kind == "queue":
        return QueueBackend(Path(arg))
    raise ValueError(f"backend must be local:N or queue:DIR, got {spec!r}")


def make_tasks(p: dict, worlds: list[dict], *, cfg_dir: Path, hold_s: float, duration_s=None,
               K_override=None, tag: str = "") -> list[dict]:
    return [{"task_id": _task_id(p, w, tag), "params": p, "world": w, "cfg_dir": str(cfg_dir), "hold_s": hold_s,
             "duration_s": duration_s, "K_override": K_override} for w in worlds]


# ------------------------------- search ---------------------------------------------

ACTIVE_NOISE_SPEC: dict | None = None   # set by catch_main from --noise-*; None = off (bit-identical)


def transport_tasks(p: dict, cfg_dir: Path) -> list[dict]:
    return [{"kind": "transport", "task_id": f"{params_key(p)}_xport{dx:+.3f}_T{m:g}", "params": p,
             "cfg_dir": str(cfg_dir), "dx": dx, "move_s": m,
             **({"noise": ACTIVE_NOISE_SPEC} if ACTIVE_NOISE_SPEC else {})} for dx, m in TRANSPORT_TERM_CELLS]


def evaluate_population(pop, *, backend, worlds, cfg_dir: Path, hold_s: float, race_n: int = 4,
                        log_path: Path | None = None, gen: int = 0, duration_s: float | None = None,
                        transport_weight: float = 0.0) -> list[float]:
    """Mean world cost per candidate. Racing: every candidate runs the first ``race_n`` worlds;
    only candidates with at least one success there run the rest (the others are all-fail and keep
    the stage-A mean, which is >= 5 by construction of ``world_cost``)."""
    ps = [decode(x) for x in pop]
    stage_a = [t for p in ps for t in make_tasks(p, worlds[:race_n], cfg_dir=cfg_dir, hold_s=hold_s,
                                                 duration_s=duration_s)]
    res = backend.run(stage_a)
    go = [p for p in ps if any(res[_task_id(p, w)]["success"] for w in worlds[:race_n])]
    stage_b = [t for p in go for t in make_tasks(p, worlds[race_n:], cfg_dir=cfg_dir, hold_s=hold_s,
                                                 duration_s=duration_s)]
    if transport_weight > 0.0:  # +-5 cm transport quality, only for candidates that survive racing
        stage_b += [t for p in go for t in transport_tasks(p, cfg_dir)]
    if stage_b:
        res.update(backend.run(stage_b))
    costs = []
    for p in ps:
        recs = [res[_task_id(p, w)] for w in worlds if _task_id(p, w) in res]
        # RE-SCORED with the current world_cost (cached results may carry an older formula)
        c = sum((r["cost"] if "error" in r else world_cost(r)) for r in recs) / len(recs)
        tc = None
        if transport_weight > 0.0:
            tr = [res[t["task_id"]] for t in transport_tasks(p, cfg_dir) if t["task_id"] in res]
            if tr:  # raced-out candidates carry no transport term (their catch cost is already >= 5)
                tc = sum((12.0 if "error" in r else transport_cell_cost(r)) for r in tr) / len(tr)
                c += transport_weight * tc
        costs.append(float(c))
        if log_path is not None:
            with Path(log_path).open("a") as fh:
                fh.write(json.dumps({"gen": gen, "key": params_key(p), "cost": c, "n_worlds": len(recs),
                                     "n_success": sum(bool(r["success"]) for r in recs), "transport_cost": tc,
                                     "params": p}) + "\n")
    return costs


def cmd_catch_search(a) -> int:
    import numpy as np
    from scipy.optimize import differential_evolution
    from scipy.stats import qmc

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    backend = make_backend(a.backend)
    worlds = attach_noise(search_worlds(), ACTIVE_NOISE_SPEC)
    bounds = de_bounds()
    ndim = len(bounds)
    npop = a.popsize * ndim
    lo = np.array([b[0] for b in bounds]); hi = np.array([b[1] for b in bounds])
    init = qmc.scale(qmc.LatinHypercube(d=ndim, seed=a.seed).random(npop), lo, hi)
    seeds = [encode(named_params(n)) for n in a.seed_params]
    for f in a.init_from:  # top distinct candidates of earlier searches (re-encoded, clipped to this box)
        prev = sorted((json.loads(line) for line in Path(f).read_text().splitlines()), key=lambda r: r["cost"])
        seen = set()
        for r in prev:
            if r["key"] in seen or r.get("n_worlds", 0) < len(worlds):
                continue
            seen.add(r["key"])
            seeds.append(encode(r["params"]))
            if len(seen) >= a.init_top:
                break
    seeds = seeds[:npop]
    for i, s in enumerate(seeds):
        init[i] = s
    integrality = np.array([kind == "bool" for *_, kind in CATCH_SPACE])
    init[:, integrality] = np.round(init[:, integrality])
    (out / "search_args.json").write_text(json.dumps({
        "argv": sys.argv, "space": CATCH_SPACE, "worlds": worlds, "popsize": a.popsize, "npop": npop,
        "maxiter": a.maxiter, "seed": a.seed, "seed_params": a.seed_params, "hold_s": a.hold_s,
        "transport_weight": a.transport_weight, "transport_cells": TRANSPORT_TERM_CELLS, "init_from": a.init_from, "init_top": a.init_top, "race_n": a.race_n, "duration_s": a.duration_s, "tuned_v2_caps": TUNED_V2_CAPS, "rate_stage": RATE_STAGE,
        "rate_config": str(MODELRATE)}, indent=2, default=float))
    state = {"gen": 0}
    log_path = out / "evals.jsonl"

    def mapper(func, iterable):
        pop = [np.asarray(x, dtype=float) for x in iterable]
        t0 = time.time()
        c = evaluate_population(pop, backend=backend, worlds=worlds, cfg_dir=out / "configs", hold_s=a.hold_s,
                                race_n=a.race_n, log_path=log_path, gen=state["gen"], duration_s=a.duration_s,
                                transport_weight=a.transport_weight)
        print(f"[{time.strftime('%H:%M:%S')}] gen {state['gen']} evaluated {len(pop)} in {time.time() - t0:.0f}s "
              f"min {min(c):.3f} median {sorted(c)[len(c) // 2]:.3f}", flush=True)
        state["gen"] += 1
        return c

    def cb(intermediate_result):
        x = intermediate_result.x
        rec = {"gen": state["gen"], "best_f": float(intermediate_result.fun), "best_x": [float(v) for v in x],
               "best_params": decode(x), "t": time.time()}
        with (out / "gens.jsonl").open("a") as fh:
            fh.write(json.dumps(rec, default=float) + "\n")
        (out / "best.json").write_text(json.dumps(rec, indent=2, default=float))

    res = differential_evolution(lambda x: 0.0, bounds, maxiter=a.maxiter, popsize=a.popsize, seed=a.seed,
                                 init=init, integrality=integrality, workers=mapper, updating="deferred",
                                 polish=False, tol=0.0, atol=0.0, mutation=(0.5, 1.0), recombination=0.7,
                                 callback=cb)
    final = {"x": [float(v) for v in res.x], "f": float(res.fun), "params": decode(res.x), "nfev": int(res.nfev),
             "nit": int(res.nit), "message": str(res.message)}
    (out / "final.json").write_text(json.dumps(final, indent=2, default=float))
    print("final", json.dumps(final, default=float))
    return 0


# ------------------------------- probe / validate -----------------------------------

def _load_params(spec: str) -> dict:
    if Path(spec).exists():
        d = json.loads(Path(spec).read_text())
        for k in ("best_params", "params"):
            if k in d:
                return d[k]
        return d
    return named_params(spec)


def _summ(recs: list[dict]) -> dict:
    import numpy as np

    k = sum(bool(r["success"]) for r in recs)
    n = len(recs)
    lo, hi = clopper_pearson(k, n)
    ok = [r for r in recs if "error" not in r]

    def pk(key, sub=None):
        vals = [float((r[sub] if sub else r)[key]) for r in ok if ((r[sub] if sub else r).get(key) is not None)]
        return None if not vals else {"max": max(vals), "p50": float(np.median(vals)),
                                      "p95": float(np.percentile(vals, 95))}

    s_abs = [abs(r["switch"]["s_true"]) for r in ok if r.get("switch")]
    return {
        "n": n, "k_success": k, "ci95": [lo, hi],
        "n_switched": sum(bool(r.get("switched")) for r in ok),
        "n_harness_flip_and_hold": sum(bool(r.get("flip_and_hold")) for r in ok),
        "n_rate_trip": sum(r.get("rate_trip") is not None for r in ok),
        "rate_trip_reasons": sorted({r["rate_trip"]["reason"][:80] for r in ok if r.get("rate_trip")}),
        "n_harness_guard": sum(r.get("harness_guard") is not None for r in ok),
        "harness_guards": sorted({str(r["harness_guard"])[:80] for r in ok if r.get("harness_guard")}),
        "n_tip_trip": sum(r.get("tip_trip") is not None for r in ok), "n_error": n - len(ok),
        "abs_s_switch": None if not s_abs else {"p50": float(np.median(s_abs)), "max": max(s_abs)},
        "settle_s": pk("settle_s"), "final_abs_phi_rad": pk("final_abs_phi_rad"),
        "tcp_speed_mps": pk("tcp_speed_mps", "peaks"), "tcp_accel_mps2": pk("tcp_accel_mps2", "peaks"),
        "qd_hf_rms_radps": pk("qd_hf_rms_radps", "peaks"), "qd_radps": pk("qd_radps", "peaks"),
        "orientation_rad": pk("orientation_rad", "peaks"),
        "max_abs_x_dev_m": pk("max_abs_x_dev_m"), "max_abs_y_dev_m": pk("max_abs_y_dev_m"),
        "max_abs_z_dev_m": pk("max_abs_z_dev_m"),
        "min_tip_z_m": min([float(r["min_tip_z_m"]) for r in ok if r.get("min_tip_z_m") is not None], default=None),
        "min_body_floor_clearance_m": min([float(r["min_body_floor_clearance_m"]) for r in ok], default=None),
        "mean_cost": float(np.mean([r["cost"] for r in recs])),
    }


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    from scipy.stats import beta

    if n == 0:
        return 0.0, 1.0
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def cmd_catch_probe(a) -> int:
    backend = make_backend(a.backend)
    worlds = attach_noise(search_worlds()[: a.n_worlds], ACTIVE_NOISE_SPEC)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = {}
    plist = {name: _load_params(name) for name in a.params}
    res = backend.run([t for p in plist.values() for t in make_tasks(p, worlds, cfg_dir=out / "configs",
                                                                       hold_s=a.hold_s, duration_s=a.duration_s)])
    for name, p in plist.items():
        recs = [res[_task_id(p, w)] for w in worlds]
        rows[name] = {"params": p, "summary": _summ(recs), "records": recs}
        s = rows[name]["summary"]
        print(f"{name}: success {s['k_success']}/{s['n']} switched {s['n_switched']} rate_trips {s['n_rate_trip']} "
              f"{s['rate_trip_reasons']} guards {s['harness_guards']} cost {s['mean_cost']:.2f}", flush=True)
        for r in recs:
            if "error" in r:
                print("   ERROR", r["world"]["wid"], r["error"])
                continue
            sw = r["switch"]
            print(f"   {r['world']['wid']} d{r['world']['delay']} lat{r['world']['latency_ms']:.0f} "
                  f"fs{r['world']['fs']} ff{int(r['world']['ff'])}: ok={r['success']} sw="
                  f"{None if sw is None else round(sw['t_s'], 2)} |s|={None if sw is None else round(abs(sw['s_true']), 2)}"
                  f" up={r['upright_s']} fin={r['final_abs_phi_rad']:.3f} guard={r['harness_guard']} "
                  f"rate={None if r['rate_trip'] is None else r['rate_trip']['reason'][:60]} "
                  f"y={r['max_abs_y_dev_m']:.3f} z={r['max_abs_z_dev_m']:.3f} hf={r['peaks']['qd_hf_rms_radps']:.4f}"
                  f" acc={r['peaks']['tcp_accel_mps2']:.1f} cost={r['cost']:.2f}", flush=True)
    (out / "probe.json").write_text(json.dumps(rows, indent=1, default=float))
    return 0


def validation_suites(n: int = 50) -> dict:
    """Pre-registered validation suites (fixed 2026-12-03 before any validation run). Seeds are
    disjoint from the search worlds (SEARCH_SEED_BASE 1000..1099 vs >= 50000)."""
    b = VALIDATION_SEED_BASE
    return {
        "V1_delay3_latU2_8": random_worlds(n, b, delay=3, prefix="a"),
        "V2_delay5_latU2_8": random_worlds(n, b, delay=5, prefix="b"),
        "V3_K0_delay3_hold4": random_worlds(n, b, delay=3, prefix="c"),
        "L2_delay3": random_worlds(n, b + 1000, delay=3, latency_ms=2.0, prefix="l2_"),
        "L4_delay3": random_worlds(n, b + 2000, delay=3, latency_ms=4.0, prefix="l4_"),
        "L6_delay3": random_worlds(n, b + 3000, delay=3, latency_ms=6.0, prefix="l6_"),
        "L8_delay3": random_worlds(n, b + 4000, delay=3, latency_ms=8.0, prefix="l8_"),
        "F0.3_delay3": random_worlds(n, b + 5000, delay=3, fs=0.3, prefix="f03_"),
        "F1.0_delay3": random_worlds(n, b + 6000, delay=3, fs=1.0, prefix="f10_"),
    }


PASS_RULES = {"V1_delay3_latU2_8": (">=", 45), "V2_delay5_latU2_8": (">=", 40), "V3_K0_delay3_hold4": ("<=", 5)}


def cmd_catch_validate(a) -> int:
    p = _load_params(a.params)
    backend = make_backend(a.backend)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    suites = {k: attach_noise(v, ACTIVE_NOISE_SPEC) for k, v in validation_suites(a.n).items()}
    names = a.suites or list(suites)
    tasks, index = [], {}
    for name in names:
        ws = suites[name]
        k0 = name.startswith("V3")
        ts = make_tasks(p, ws, cfg_dir=out / "configs", hold_s=4.0 if k0 else HOLD_S, duration_s=30.0 if k0 else
                        20.0 + HOLD_S, K_override=[0.0, 0.0, 0.0, 0.0] if k0 else None, tag="_K0" if k0 else "")
        index[name] = [t["task_id"] for t in ts]
        tasks += ts
    res = backend.run(tasks)
    report = {"params": p, "params_key": params_key(p), "pass_rules": PASS_RULES, "suites": {}}
    for name in names:
        recs = [res[t] for t in index[name]]
        if name.startswith("V3"):  # counterfactual counts the HARNESS hold (more permissive = conservative)
            for r in recs:
                r["success"] = bool(r.get("flip_and_hold"))
        s = _summ(recs)
        rule = PASS_RULES.get(name)
        if rule is not None:
            s["rule"] = f"{rule[0]} {rule[1]}/{a.n}"
            s["pass"] = bool(s["k_success"] >= rule[1]) if rule[0] == ">=" else bool(s["k_success"] <= rule[1])
        if name.startswith("V1") or name.startswith("V2"):
            for key, sel in (("by_fs", lambda r: r["world"]["fs"]), ("by_ff", lambda r: r["world"]["ff"]),
                             ("by_latency", lambda r: r["world"]["latency_ms"])):
                groups = {}
                for r in recs:
                    groups.setdefault(str(sel(r)), []).append(r)
                s[key] = {g: {"k": sum(bool(r["success"]) for r in v), "n": len(v),
                              "ci95": clopper_pearson(sum(bool(r["success"]) for r in v), len(v))}
                          for g, v in sorted(groups.items())}
        report["suites"][name] = s
        print(f"{name}: {s['k_success']}/{s['n']} CI95 [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}]"
              f"{'' if rule is None else '  rule ' + s['rule'] + ' -> ' + ('PASS' if s['pass'] else 'FAIL')}"
              f"  rate_trips {s['n_rate_trip']} guards {s['n_harness_guard']}", flush=True)
        (out / f"{name}.jsonl").write_text("\n".join(json.dumps(r, default=float) for r in recs) + "\n")
    report["all_pass"] = all(report["suites"][k].get("pass", True) for k in PASS_RULES if k in report["suites"])
    (out / "validation.json").write_text(json.dumps(report, indent=2, default=float))
    print("ALL PASS" if report["all_pass"] else "NOT ALL PASS", flush=True)
    return 0


# ------------------------------- +-5 cm sim transport --------------------------------

def transport_settle_s(trace: Path, move_s: float, dx: float, tol_m: float = 0.002) -> float | None:
    """Seconds after the move ends until |x - (x0 + dx)| stays within ``tol_m`` (None = never)."""
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    if not rows:
        return None
    key = next((k for k in ("ee_pos", "x") if k in rows[0]), None)
    if key is None:
        return None
    xs = [(r["ee_pos"][0] if key == "ee_pos" else r["x"]) for r in rows]
    ts = [float(r.get("time_s", i * CONTROL_DT_S)) for i, r in enumerate(rows)]
    goal = xs[0] + dx
    last_out = None
    for t, x in zip(ts, xs):
        if abs(x - goal) > tol_m:
            last_out = t
    if last_out is None:
        return 0.0
    if last_out >= ts[-1] - 1e-9:
        return None
    return max(0.0, last_out - move_s)


def cmd_catch_transport(a) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for spec in a.params:
        if spec == "tuned_v2":
            variants = [("tuned_v2", TUNED_V2)]
        else:
            p = _load_params(spec)
            variants = [(f"{Path(spec).stem}_ff{int(ff)}", write_catch_config(p, ff, out / f"{Path(spec).stem}_ff{int(ff)}.yaml"))
                        for ff in (False, True)]
        for name, cfg in variants:
            cells = []
            for delay in a.delays:
                for move_s in a.move_durations:
                    for dx in (0.05, -0.05):
                        cdir = out / name / f"d{delay}_dx{dx:+.3f}_T{move_s:g}"
                        r = run_cell(cfg, dx, move_s, a.hold_s, cdir, 0, keep_traces=True,
                                     delay=(0 if ACTIVE_NOISE_SPEC else delay),
                                     noise_spec=ACTIVE_NOISE_SPEC)
                        tr = sorted(cdir.glob("**/trace.jsonl"))
                        r["settle_s"] = transport_settle_s(tr[-1], move_s, r.get("achieved_x_delta_m") or dx) if tr else None
                        r["settle_to_target_s"] = transport_settle_s(tr[-1], move_s, dx) if tr else None
                        for f in tr:
                            f.unlink()
                        r.update(dx=dx, move_s=move_s)
                        cells.append(r)
                        print(f"{name} d{delay} dx{dx:+.2f} T{move_s:g}: ok={r['ok']} {r['termination_reason']} "
                              f"x_ach={r.get('achieved_x_delta_m')} y={r.get('max_abs_y_drift_m')} "
                              f"z={r.get('max_abs_z_drift_m')} or={r.get('max_abs_orientation_error_rad')} "
                              f"hf={r.get('hf_qd_rms')} settle={r['settle_s']}", flush=True)
            report[name] = cells
    (out / "transport.json").write_text(json.dumps(report, indent=1, default=float))
    return 0


# ------------------------------- write outputs --------------------------------------

V3_CONFIG = REPO / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v3_catch.yaml"
V3_BUNDLE = REPO / "config" / "real_pendulum_goal1_params_tuned_v3.json"


def _rel(path: Path) -> str:
    path = Path(path)
    return str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path)


def cmd_catch_write(a) -> int:
    """Write the v3 config + bundle from a VALIDATED winner (refuses unless the validation report
    says all pre-registered rules pass, and never overwrites an existing file)."""
    from controller_core.x_axis_cartesian_impedance import CartesianImpedanceConfig

    rep = json.loads(Path(a.validation).read_text())
    if not rep.get("all_pass"):
        raise SystemExit("validation did not pass every pre-registered rule; refusing to write v3 files")
    p = rep["params"]
    for path in (V3_CONFIG, V3_BUNDLE):
        if path.exists():
            raise SystemExit(f"{path} exists; refusing to overwrite")
    src = MODELRATE if a.base == "modelrate" else TUNED_V2
    v2 = yaml.safe_load(src.read_text())
    g2 = v2["controller"]["gains"]
    lines = [f"# Goal 1 real cart-pole OSC, tuned v3 CATCH, {time.strftime('%Y-%m-%d')}: derived from {src.name}.",
             "# ONE inner-loop gain set searched JOINTLY with the LQR K/a_max and swing-up gains, scored END TO END",
             "# (swing-up -> switch |s|<=1.2 -> 10 s hold) by tools/diagnostics/goal1_osc_gain_search.py catch-search",
             f"# (search: {a.search_dir}); validated by catch-validate ({Path(a.validation).parent}).",
             f"# Source gains are tuned_v2's ({TUNED_V2.name}; {MODELRATE.name} has identical gains plus the",
             "# model-based rate guards whose r3_flip_hold limits -- qd 3.0 rad/s, TCP 1.5 m/s, accel 17.1 m/s^2",
             "# gap 2, max_qd_hf_rms_radps 0.03 -- were REPLAYED on every validation rollout).",
             "# Changed vs the source (every other field is copied unchanged, hardware section included):"]
    for k in INNER_GAIN_KEYS:
        if abs(float(g2[k]) - float(p[k])) > 1e-12:
            lines.append(f"#   gains.{k}: {g2[k]} -> {p[k]:.6g}  (catch-search winner {rep['params_key']})")
    if bool(v2["controller"].get("lambda_diagonal_shaping")) != bool(p["diag"]):
        lines.append(f"#   lambda_diagonal_shaping: {v2['controller'].get('lambda_diagonal_shaping')} -> {bool(p['diag'])}"
                     " (catch-search winner)")
    lines.append("# friction_feedforward stays false (the real arm uses UR friction_comp); the search scored both.")
    lines.append("# SIM-validated only; the +-5 cm real transport gate (no 30-50 Hz peak, Y/Z <= 5 mm) still applies.")
    lines += [f"# {n}" for n in a.note]
    for k in INNER_GAIN_KEYS:
        v2["controller"]["gains"][k] = float(p[k])
    v2["controller"]["lambda_diagonal_shaping"] = bool(p["diag"])
    v2["controller"]["friction_feedforward"] = False
    if "pendulum" in v2 and isinstance(v2["pendulum"], dict):
        v2["pendulum"]["params_json"] = _rel(V3_BUNDLE)
    V3_CONFIG.write_text("\n".join(lines) + "\n" + yaml.safe_dump(v2, sort_keys=False), encoding="utf-8")
    c = CartesianImpedanceConfig.from_controller_yaml_section(yaml.safe_load(V3_CONFIG.read_text())["controller"])
    for k in INNER_GAIN_KEYS:
        assert abs(float(getattr(c, k)) - float(p[k])) < 1e-9, k
    assert bool(c.lambda_diagonal_shaping) == bool(p["diag"]) and c.friction_feedforward is False
    b = json.loads(BUNDLE.read_text())
    b["swingup"] = {**{k: float(v) for k, v in p["swingup"].items()},
                    "provenance": f"catch-search winner {rep['params_key']} ({a.search_dir})"}
    b["lqr"] = {"K": [float(k) for k in p["K"]], "a_max": float(p["lqr_a_max"]), "v_max": float(b["lqr"]["v_max"]),
                "provenance": f"catch-search winner {rep['params_key']} ({a.search_dir})"}
    b["config"] = f"{_rel(V3_CONFIG)} (controller_kind impedance)"
    b["source"] = (f"{b.get('source', '')} | swingup/lqr re-solved JOINTLY with the inner loop by "
                   f"tools/diagnostics/goal1_osc_gain_search.py catch-search ({time.strftime('%Y-%m-%d')}); "
                   f"everything else copied unchanged from {BUNDLE.name}")
    b["validation_tuned_v3"] = {k: {kk: v.get(kk) for kk in ("n", "k_success", "ci95", "rule", "pass")}
                                for k, v in rep["suites"].items()}
    b.pop("sim_envelope", None)
    V3_BUNDLE.write_text(json.dumps(b, indent=2) + "\n", encoding="utf-8")
    chk = json.loads(V3_BUNDLE.read_text())
    assert chk["lqr"]["K"] == [float(k) for k in p["K"]] and abs(chk["lqr"]["a_max"] - p["lqr_a_max"]) < 1e-12
    print("wrote", V3_CONFIG, V3_BUNDLE)
    return 0


def cmd_catch_worker(a) -> int:
    import multiprocessing as mp

    procs = [mp.get_context("spawn").Process(target=_worker_loop, args=(str(a.queue), i)) for i in range(a.procs)]
    for pr in procs:
        pr.start()
    for pr in procs:
        pr.join()
    return 0


def catch_main(argv) -> int:
    ap = argparse.ArgumentParser(prog="goal1_osc_gain_search.py catch-*")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("catch-search")
    s.add_argument("--out", required=True)
    s.add_argument("--backend", default="local:4", help="local:N or queue:DIR")
    s.add_argument("--popsize", type=int, default=4)
    s.add_argument("--maxiter", type=int, default=40)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--hold-s", type=float, default=HOLD_S)
    s.add_argument("--race-n", type=int, default=4)
    s.add_argument("--init-from", nargs="*", default=[], help="evals.jsonl of earlier searches to seed init")
    s.add_argument("--init-top", type=int, default=20)
    s.add_argument("--transport-weight", type=float, default=0.0,
                   help="add w * mean +-5 cm/3 s sim transport cost (Y/Z drift, hf) for racing survivors")
    s.add_argument("--duration-s", type=float, default=18.0,
                   help="rollout cap: swing-up must switch by duration - hold (validation uses 30 s)")
    s.add_argument("--seed-params", nargs="*", default=["ffgains_gen3", "ffgains_oldK", "wp6cand_gen3",
                                                       "tuned_v2_gen3", "tuned_v2_kdx40_gen3"])
    pr = sub.add_parser("catch-probe")
    pr.add_argument("--out", required=True)
    pr.add_argument("--backend", default="local:4")
    pr.add_argument("--params", nargs="+", required=True, help="named set or JSON file")
    pr.add_argument("--n-worlds", type=int, default=16)
    pr.add_argument("--hold-s", type=float, default=HOLD_S)
    pr.add_argument("--duration-s", type=float, default=18.0)
    w = sub.add_parser("catch-worker")
    w.add_argument("--queue", required=True)
    w.add_argument("--procs", type=int, default=4)
    v = sub.add_parser("catch-validate")
    v.add_argument("--out", required=True)
    v.add_argument("--backend", default="local:4")
    v.add_argument("--params", required=True)
    v.add_argument("--n", type=int, default=50)
    v.add_argument("--suites", nargs="*", default=None)
    t = sub.add_parser("catch-transport")
    t.add_argument("--out", required=True)
    t.add_argument("--params", nargs="+", required=True, help="'tuned_v2' and/or JSON params files")
    t.add_argument("--delays", type=int, nargs="+", default=[3])
    t.add_argument("--move-durations", type=float, nargs="+", default=[1.0, 3.0])
    t.add_argument("--hold-s", type=float, default=3.0)
    wr = sub.add_parser("catch-write")
    wr.add_argument("--validation", required=True)
    wr.add_argument("--search-dir", required=True)
    wr.add_argument("--base", choices=["tuned_v2", "modelrate"], default="tuned_v2")
    wr.add_argument("--note", action="append", default=[], help="extra header comment line (repeatable)")
    from simulation.real_arm_noise import add_noise_arguments
    for sp in (s, pr, v, t):
        add_noise_arguments(sp)
    a = ap.parse_args(argv)
    global ACTIVE_NOISE_SPEC
    ACTIVE_NOISE_SPEC = noise_spec_from_args(a, default_seed=0) if hasattr(a, "noise_level") else None
    return {"catch-search": cmd_catch_search, "catch-probe": cmd_catch_probe, "catch-worker": cmd_catch_worker,
            "catch-validate": cmd_catch_validate, "catch-transport": cmd_catch_transport,
            "catch-write": cmd_catch_write}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
