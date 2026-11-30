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
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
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
             keep_traces: bool = False, delay: int = 0) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", MUJOCO_GL="egl")
    cmd = [PY, str(REPO / "tools" / "ur5e_mujoco_torque_experiments.py"), "--mode", "x-transport-minjerk",
           "--config", str(cfg_path), "--start-q-rad", *[str(v) for v in GOAL1_Q],
           "--target-x-delta", str(dx), "--move-duration", str(move_s),
           "--duration", str(move_s + hold_s), "--seed", str(seed), "--no-plot", "--output-dir", str(out)]
    if delay:
        cmd += ["--actuation-delay-steps", str(delay), "--enable-tcp-accel-guard", "--tcp-accel-guard-noise-robust"]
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
                                 args_d["seed"], args_d["keep_traces"], delay)
                    r.update(dx=dx, move_s=move_s)
                    cells.append(r)
                    costs.append(cell_cost(dx, r))
    return {"trial": trial_id, "gains": gains, "score": sum(costs) / len(costs),
            "n_fail": sum(1 for c in cells if not c.get("ok")), "cells": cells, "wall_s": time.time() - t0}


def main(argv=None) -> int:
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
              "keep_traces": args.keep_traces, "delays": args.delays}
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


if __name__ == "__main__":
    raise SystemExit(main())
