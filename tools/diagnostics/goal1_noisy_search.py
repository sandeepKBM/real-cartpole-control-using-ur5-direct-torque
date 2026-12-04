#!/usr/bin/env python3
"""Goal 1 joint search (OSC inner loop + LQR K/a_max + energy-law swing-up) under the MEASURED real-arm noise,
behind a HARD transport gate. SIM ONLY -- never connects to hardware.

Why (user, 2026-12-04): gains found in the noise-free sim were taken to the real arm, which is neither ideal nor
noise-free. This re-runs arm B's 21-dim end-to-end search (tools/diagnostics/goal1_osc_gain_search.py catch-*) with
(a) a per-world mix of real-arm noise conditions, (b) a hard +-5 cm transport gate evaluated FIRST (a candidate that
fails it gets a constant large cost before any pendulum rollout), (c) a pre-registered, one-look validation.

The gate is calibrated against the two real-arm facts before anything is searched: tuned_v1 shook on the real arm
(must FAIL the gate) and the base gains of outputs/real_pendulum/xport_tq_p05 were clean (must PASS).

Pre-registration: outputs/goal1_noisy_search_2026-12-04/prereg.md (written BEFORE the search is launched).

Sub-commands: gate-calib, search, worker, validate, write.  Everything that is pure (gate verdict, qd-trace analysis,
world builders) is unit-tested in tests/mujoco/test_goal1_noisy_search.py.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from simulation.real_arm_noise import noise_spec_to_cli  # noqa: E402
from tools.diagnostics import goal1_osc_gain_search as gos  # noqa: E402

REAL_REPO = Path(os.environ.get("REAL_CARTPOLE_ROOT", "/common/users/ss5772/real_Cartpole"))
PY = sys.executable
ENGINE = REPO / "tools" / "ur5e_mujoco_torque_experiments.py"
MODELRATE = gos.MODELRATE
CTRL_DT = 0.002

# ----------------------------------------------------------------------------------------------
# Noise conditions / worlds
# ----------------------------------------------------------------------------------------------

WRIST_FRICTION_OFF = (1.0, 1.0, 1.0, 0.0, 0.0, 0.0)   # per-joint multipliers on the sim frictionloss


def noise_spec(level: str, seed: int, **overrides) -> dict:
    ov = {k: (list(v) if isinstance(v, tuple) else v) for k, v in overrides.items()}
    return {"model": None, "level": level, "seed": int(seed), "overrides": ov}


# world kinds: (noise level, overrides)
WORLD_KINDS = {
    "real": ("realistic", {}),
    "worst": ("worst", {}),
    "worst_wf0": ("worst", {"friction_scale_joints": WRIST_FRICTION_OFF}),
    "worst_d5": ("worst", {"delay_steps": 5}),
}

SEARCH_SEED_BASE = 2000          # search worlds 2000..2015 (arm B used 1000..1099 and 50000..56049)
VALIDATION_BASES = {"V1": 70000, "V2": 71000, "V3": 72000, "V4": 73000}   # 50 seeds each, disjoint
SEARCH_COMPOSITION = (("real", 8), ("worst", 4), ("worst_wf0", 2), ("worst_d5", 2))


def make_noisy_world(wid: str, seed: int, kind: str, latency_ms: float, rod_scale: float) -> dict:
    """One world. The noise episode (seed == world seed) OWNS delay / wrist gain / friction scale; friction
    feedforward is OFF (the real config keeps UR friction_comp, catch-write forces ff False)."""
    level, ov = WORLD_KINDS[kind]
    w = gos.make_world(wid, seed, delay=0, latency_ms=latency_ms, fs=1.0, rod_scale=rod_scale, ff=False)
    w["kind"] = kind
    w["noise"] = noise_spec(level, seed, **ov)
    return w


def noisy_worlds(n: int, base_seed: int, kind: str, prefix: str) -> list[dict]:
    """``n`` worlds of one kind with seeds base_seed..base_seed+n-1; latency U{2..8} ms, rod scale U[0.95, 1.05]."""
    import numpy as np

    rng = np.random.default_rng(int(base_seed) + 7919)
    return [make_noisy_world(f"{prefix}{base_seed + i}", base_seed + i, kind, float(rng.integers(2, 9)),
                             float(rng.uniform(0.95, 1.05))) for i in range(n)]


def search_worlds() -> list[dict]:
    """16 fixed worlds (common random numbers for every candidate): 8 realistic, 4 worst, 2 worst + wrist
    friction 0, 2 worst + delay 5. The first 4 are the racing stage: 2 realistic, 1 worst, 1 worst+delay5."""
    import numpy as np

    rng = np.random.default_rng(20261204)
    out, s = [], SEARCH_SEED_BASE
    by_kind: dict[str, list[dict]] = {k: [] for k, _ in SEARCH_COMPOSITION}
    for kind, n in SEARCH_COMPOSITION:
        for _ in range(n):
            by_kind[kind].append(make_noisy_world(f"n{s}", s, kind, float(rng.integers(2, 9)),
                                                  float(rng.uniform(0.95, 1.05))))
            s += 1
    first = [by_kind["real"][0], by_kind["real"][1], by_kind["worst"][0], by_kind["worst_d5"][0]]
    return first + [w for ws in by_kind.values() for w in ws if w not in first]


def validation_suites(n: int = 50) -> dict:
    return {
        "V1": noisy_worlds(n, VALIDATION_BASES["V1"], "real", "v1_"),      # realistic, delay 3, latency U{2..8}
        "V2": noisy_worlds(n, VALIDATION_BASES["V2"], "worst_d5", "v2_"),  # worst, delay 5
        "V3": noisy_worlds(n, VALIDATION_BASES["V3"], "real", "v3_"),      # K=0 counterfactual, realistic
        "V4": noisy_worlds(n, VALIDATION_BASES["V4"], "worst_wf0", "v4_"),  # worst, wrist friction 0 (report only)
    }


PASS_RULES = {"V1": (">=", 45), "V2": (">=", 40), "V3": ("<=", 5)}

# ----------------------------------------------------------------------------------------------
# Transport gate
# ----------------------------------------------------------------------------------------------

GATE_DX = (0.05, -0.05)
GATE_MOVE_S = (1.0, 3.0)
GATE_HOLD_S = 3.0
GATE_Y_Z_MAX_M = 0.005          # prereg: |Y|, |Z| <= 5 mm over the run
GATE_HF_MAX_RADPS = 0.01        # prereg ASSUMED: 1 s-windowed qd HF RMS (25 ms mean-removed) <= the r1/r2 limit 0.01
GATE_BAND_HZ = (20.0, 50.0)
GATE_GROWTH_RATIO = 2.0         # prereg ASSUMED: last-second band RMS >= 2x first-second band RMS ...
GATE_GROWTH_FLOOR_RADPS = 0.003  # ... and above this floor
GATE_FAIL_COST = 30.0           # constant cost of a candidate that fails the gate (no pendulum rollout is run)
GATE_SEED_BASE = 900000

# the three gate conditions; order = early-exit order (the margin condition (iii) is the strictest first)
GATE_CONDITIONS = {
    "iii_off_d5_g1_wf0": noise_spec("realistic", GATE_SEED_BASE + 3, disable=("q", "qd", "stale", "late"),
                                    delay_steps=5, wrist_gain=1.0, friction_scale=1.0,
                                    friction_scale_joints=WRIST_FRICTION_OFF),
    "ii_worst_wf0_d4": noise_spec("worst", GATE_SEED_BASE + 2, friction_scale_joints=WRIST_FRICTION_OFF,
                                  delay_steps=4),
    "i_realistic": noise_spec("realistic", GATE_SEED_BASE + 1),
}


def qd_band_analysis(qd, dt: float = CTRL_DT, band=GATE_BAND_HZ, win_s: float = 1.0) -> dict:
    """Band-pass (``band`` Hz) every joint's qd; return the per-window (non-overlapping ``win_s``) max-over-joints
    RMS series, its first/last value, the growth ratio and the peak. Pure numpy/scipy -- unit tested."""
    import numpy as np
    from scipy import signal

    qd = np.asarray(qd, dtype=float)
    if qd.ndim == 1:
        qd = qd[:, None]
    n = len(qd)
    w = max(int(round(win_s / dt)), 1)
    if n < 2 * w:
        return {"n_windows": 0, "first_rms": 0.0, "last_rms": 0.0, "growth_ratio": 0.0, "peak_rms": 0.0, "series": []}
    sos = signal.butter(4, band, btype="band", fs=1.0 / dt, output="sos")
    y = signal.sosfilt(sos, qd - qd[:5].mean(axis=0), axis=0)
    nwin = n // w
    series = [float(np.sqrt(np.mean(y[i * w:(i + 1) * w] ** 2, axis=0)).max()) for i in range(nwin)]
    # window 0 contains the move onset transient of the band-pass; the growth baseline is the first window
    # that is fully inside the run and the comparison is against the LAST window
    first, last = series[0], series[-1]
    return {"n_windows": nwin, "first_rms": first, "last_rms": last,
            "growth_ratio": float(last / max(first, 1e-12)), "peak_rms": float(max(series)), "series": series}


def gate_cell_verdict(cell: dict) -> list[str]:
    """Reasons a transport cell fails the gate ([] = pass). ``cell`` keys: ok (termination duration_complete),
    termination_reason, rate_guard_trip, max_abs_y_drift_m, max_abs_z_drift_m, hf_qd_rms, band (qd_band_analysis).
    The 0.5 m/s^2 sim TCP-accel guard is NOT a gate (prereg: ASSUMED reporting-only; it trips even tuned_v2 at T=3 s)."""
    why = []
    if cell.get("error"):
        return [f"error:{cell['error'][:60]}"]
    if cell.get("rate_guard_trip"):
        why.append("rate_guard:" + str(cell["rate_guard_trip"].get("reason", cell["rate_guard_trip"]))[:70])
    elif not cell.get("ok"):
        why.append(f"guard:{str(cell.get('termination_reason'))[:70]}")
    y, z = cell.get("max_abs_y_drift_m"), cell.get("max_abs_z_drift_m")
    if y is None or z is None:
        why.append("no_drift_metrics")
    else:
        if abs(float(y)) > GATE_Y_Z_MAX_M:
            why.append(f"Y {abs(float(y)) * 1e3:.1f}mm>{GATE_Y_Z_MAX_M * 1e3:.0f}mm")
        if abs(float(z)) > GATE_Y_Z_MAX_M:
            why.append(f"Z {abs(float(z)) * 1e3:.1f}mm>{GATE_Y_Z_MAX_M * 1e3:.0f}mm")
    hf = cell.get("hf_qd_rms")
    if hf is not None and float(hf) > GATE_HF_MAX_RADPS:
        why.append(f"hf {float(hf):.4f}>{GATE_HF_MAX_RADPS}")
    b = cell.get("band") or {}
    if b.get("n_windows", 0) and b["growth_ratio"] >= GATE_GROWTH_RATIO and b["last_rms"] >= GATE_GROWTH_FLOOR_RADPS:
        why.append(f"growing_{int(GATE_BAND_HZ[0])}-{int(GATE_BAND_HZ[1])}Hz x{b['growth_ratio']:.1f}")
    return why


def run_gate_cell(cfg_path: Path, dx: float, move_s: float, cond_name: str, out: Path, *,
                  accel_guard: bool = False) -> dict:
    """One +-5 cm min-jerk transport rollout in gate condition ``cond_name`` through the normal engine, with the
    production rate guard of the r3_flip_hold stage live in-loop (observed state). ``accel_guard`` additionally
    turns on the 0.5 m/s^2 sim TCP-accel guard (reporting only; never part of the verdict)."""
    spec = GATE_CONDITIONS[cond_name]
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", MUJOCO_GL="egl")
    cmd = [PY, str(ENGINE), "--mode", "x-transport-minjerk", "--config", str(cfg_path), "--start-q-rad",
           *[str(v) for v in gos.GOAL1_Q], "--target-x-delta", str(dx), "--move-duration", str(move_s),
           "--duration", str(move_s + GATE_HOLD_S), "--seed", "0", "--no-plot", "--output-dir", str(out),
           "--rate-guard-config", str(MODELRATE), "--rate-guard-stage", "r3_flip_hold"]
    if accel_guard:
        cmd += ["--enable-tcp-accel-guard", "--tcp-accel-guard-noise-robust"]
    cmd += noise_spec_to_cli(spec)
    p = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=1800)
    summaries = sorted(out.glob("**/summary.json"))
    if not summaries:
        return {"cond": cond_name, "dx": dx, "move_s": move_s, "error": f"rollout_error rc={p.returncode} {p.stderr[-200:]}"}
    s = json.loads(summaries[-1].read_text())
    cell = {"cond": cond_name, "dx": dx, "move_s": move_s, "termination_reason": s.get("termination_reason"),
            "ok": s.get("termination_reason") == "duration_complete",
            "rate_guard_trip": (s.get("rate_guard") or {}).get("first_trip"),
            "max_abs_y_drift_m": s.get("max_abs_y_drift_m"), "max_abs_z_drift_m": s.get("max_abs_z_drift_m"),
            "max_abs_orientation_error_rad": s.get("max_abs_orientation_error_rad"),
            "achieved_x_delta_m": s.get("achieved_x_delta_m"), "max_abs_qd_radps": s.get("max_abs_qd_radps"),
            "noise_episode": s.get("noise_episode") or s.get("real_arm_noise")}
    traces = sorted(out.glob("**/trace.jsonl"))
    if traces:
        import numpy as np

        qd = np.array([json.loads(line)["qd"] for line in traces[-1].read_text().splitlines()])
        cell["hf_qd_rms"] = gos.hf_osc_rms(traces[-1])
        cell["band"] = {k: v for k, v in qd_band_analysis(qd).items() if k != "series"}
        cell["t_end_s"] = len(qd) * CTRL_DT
        for t in traces:
            t.unlink()
    cell["accel_guard_only_reported"] = bool(accel_guard)
    cell["fail"] = gate_cell_verdict(cell)
    cell["pass"] = not cell["fail"]
    return cell


def gate_order() -> list[tuple[str, float, float]]:
    return [(c, dx, m) for c in GATE_CONDITIONS for m in GATE_MOVE_S for dx in GATE_DX]


def run_gate(cfg_path: Path, work: Path, *, full: bool = False, report_accel: bool = False) -> dict:
    """The 12-cell gate (3 conditions x +-X x T in {1, 3} s). Early exit at the first failing cell unless ``full``."""
    cells = []
    for cond, dx, m in gate_order():
        c = run_gate_cell(cfg_path, dx, m, cond, Path(work) / f"{cond}_dx{dx:+.3f}_T{m:g}")
        cells.append(c)
        if not c["pass"] and not full:
            break
    if report_accel:  # reporting only: does the 0.5 m/s^2 sim accel guard end the cell?
        for c in cells:
            if c.get("error"):
                continue
            r = run_gate_cell(cfg_path, c["dx"], c["move_s"], c["cond"],
                              Path(work) / f"{c['cond']}_dx{c['dx']:+.3f}_T{c['move_s']:g}_accel",
                              accel_guard=True)
            c["accel_guard_0p5_ended_cell"] = (not r.get("error")) and "tcp_accel" in str(r.get("termination_reason"))
            c["accel_guard_termination"] = r.get("termination_reason")
    first_fail = next(((c["cond"], c["dx"], c["move_s"], c["fail"]) for c in cells if not c["pass"]), None)
    return {"pass": first_fail is None and len(cells) == len(gate_order()), "first_fail": first_fail,
            "n_cells_run": len(cells), "cells": cells}


# ----------------------------------------------------------------------------------------------
# Tasks (gate + pendulum worlds) through arm B's file queue
# ----------------------------------------------------------------------------------------------

def gate_task_id(p: dict, tag: str = "") -> str:
    return f"{gos.params_key(p)}_gate{tag}"


def gate_task(p: dict, cfg_dir: Path, *, full: bool = False) -> dict:
    return {"kind": "gate", "task_id": gate_task_id(p, "full" if full else ""), "params": p,
            "cfg_dir": str(cfg_dir), "full": bool(full)}


def _run_gate_task(task: dict) -> dict:
    p = task["params"]
    cfg_dir = Path(task["cfg_dir"])
    cfg = gos.write_catch_config(p, False, cfg_dir / f"{gos.params_key({k: p[k] for k in (*gos.INNER_GAIN_KEYS, 'diag')})}_ff0.yaml")
    t0 = time.time()
    r = run_gate(cfg, cfg_dir.parent / "gate_cells" / task["task_id"], full=task.get("full", False))
    r["wall_s"] = time.time() - t0
    return r


def _run_task(task: dict) -> dict:
    if task.get("kind") == "gate":
        try:
            rec = _run_gate_task(task)
        except Exception as exc:  # noqa: BLE001 - one bad candidate must not end a search; it fails the gate
            rec = {"pass": False, "first_fail": ["error", repr(exc)], "error": repr(exc), "cells": []}
        rec["task_id"] = task["task_id"]
        return rec
    return _ORIG_RUN_TASK(task)


_ORIG_RUN_TASK = gos._run_task
_DRAIN = {"flag": False}


def _worker_loop(qdir: str, idx: int) -> None:
    """Queue worker (arm B's loop + gate tasks + graceful SIGTERM drain: finish the current task, then exit)."""
    import socket

    gos._run_task = _run_task          # the QueueBackend task runner of this process
    signal.signal(signal.SIGTERM, lambda *_: _DRAIN.update(flag=True))
    q = Path(qdir)
    tag = f"{socket.gethostname()}_{os.getpid()}"
    idle = 0
    while not (q / "STOP").exists() and not _DRAIN["flag"]:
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
            for _ in range(int(min(2.0 + 0.1 * idle, 10.0) * 5)):
                if _DRAIN["flag"]:
                    return
                time.sleep(0.2)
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
        gos._run_task = _run_task
        n = int(arg or 1)
        if n <= 1:
            return gos.LocalBackend(1)
        return _LocalPool(n)
    if kind == "queue":
        return gos.QueueBackend(Path(arg), stale_s=900.0)
    raise ValueError(spec)


class _LocalPool:
    def __init__(self, n):
        self.n = n

    def run(self, tasks):
        import multiprocessing as mp

        with mp.get_context("spawn").Pool(self.n) as pool:
            res = pool.map(_run_task, tasks, chunksize=1)
        return {r["task_id"]: r for r in res}


# ----------------------------------------------------------------------------------------------
# Search
# ----------------------------------------------------------------------------------------------

def evaluate_population_gated(pop, *, backend, worlds, cfg_dir: Path, hold_s: float, race_n: int = 4,
                              log_path: Path | None = None, gen: int = 0, duration_s: float | None = None) -> list[float]:
    """Gate first (cheap, early-exit); only gate passers run the pendulum worlds (racing, then the rest).
    A gate failure costs the constant GATE_FAIL_COST."""
    ps = [gos.decode(x) for x in pop]
    uniq = {gos.params_key(p): p for p in ps}
    gres = backend.run([gate_task(p, cfg_dir) for p in uniq.values()])
    passes = {k: bool(gres[gate_task_id(p)]["pass"]) for k, p in uniq.items()}
    go = [p for p in uniq.values() if passes[gos.params_key(p)]]
    res = {}
    if go:
        res = backend.run([t for p in go for t in gos.make_tasks(p, worlds[:race_n], cfg_dir=cfg_dir, hold_s=hold_s,
                                                                  duration_s=duration_s)])
        go2 = [p for p in go if any(res[gos._task_id(p, w)]["success"] for w in worlds[:race_n])]
        stage_b = [t for p in go2 for t in gos.make_tasks(p, worlds[race_n:], cfg_dir=cfg_dir, hold_s=hold_s,
                                                          duration_s=duration_s)]
        if stage_b:
            res.update(backend.run(stage_b))
    costs = []
    for p in ps:
        k = gos.params_key(p)
        if not passes[k]:
            c, recs = GATE_FAIL_COST, []
        else:
            recs = [res[gos._task_id(p, w)] for w in worlds if gos._task_id(p, w) in res]
            c = sum((r["cost"] if "error" in r else gos.world_cost(r)) for r in recs) / len(recs)
        costs.append(float(c))
        if log_path is not None:
            ff = gres[gate_task_id(p)].get("first_fail")
            with Path(log_path).open("a") as fh:
                fh.write(json.dumps({"gen": gen, "key": k, "cost": c, "gate_pass": passes[k], "gate_first_fail": ff,
                                     "n_worlds": len(recs), "n_success": sum(bool(r["success"]) for r in recs),
                                     "params": p}, default=float) + "\n")
    return costs


def load_seed(spec: str) -> dict:
    """A named reference set (goal1_osc_gain_search.named_params) or a JSON file with 'params'."""
    f = Path(spec)
    if f.exists():
        d = json.loads(f.read_text())
        return d.get("best_params") or d.get("params") or d
    return gos.named_params(spec)


def cmd_search(a) -> int:
    import numpy as np
    from scipy.optimize import differential_evolution
    from scipy.stats import qmc

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    backend = make_backend(a.backend)
    worlds = search_worlds()
    bounds = gos.de_bounds()
    ndim = len(bounds)
    npop = a.popsize * ndim
    lo = np.array([b[0] for b in bounds]); hi = np.array([b[1] for b in bounds])
    init = qmc.scale(qmc.LatinHypercube(d=ndim, seed=a.seed).random(npop), lo, hi)
    seeds = [gos.encode(load_seed(s)) for s in a.seed_params]
    seeds = seeds[:npop]
    for i, s in enumerate(seeds):
        init[i] = s
    integrality = np.array([kind == "bool" for *_, kind in gos.CATCH_SPACE])
    init[:, integrality] = np.round(init[:, integrality])
    (out / "search_args.json").write_text(json.dumps({
        "argv": sys.argv, "space": gos.CATCH_SPACE, "worlds": worlds, "popsize": a.popsize, "npop": npop,
        "maxiter": a.maxiter, "seed": a.seed, "seed_params": a.seed_params, "hold_s": a.hold_s,
        "race_n": a.race_n, "duration_s": a.duration_s, "gate_conditions": GATE_CONDITIONS,
        "gate_fail_cost": GATE_FAIL_COST, "rate_config": str(MODELRATE)}, indent=2, default=float))
    state = {"gen": 0}
    log_path = out / "evals.jsonl"

    def mapper(func, iterable):
        pop = [np.asarray(x, dtype=float) for x in iterable]
        t0 = time.time()
        c = evaluate_population_gated(pop, backend=backend, worlds=worlds, cfg_dir=out / "configs", hold_s=a.hold_s,
                                      race_n=a.race_n, log_path=log_path, gen=state["gen"], duration_s=a.duration_s)
        npass = sum(1 for v in c if v < GATE_FAIL_COST)
        print(f"[{time.strftime('%H:%M:%S')}] gen {state['gen']} evaluated {len(pop)} in {time.time() - t0:.0f}s "
              f"gate_pass {npass} min {min(c):.3f} median {sorted(c)[len(c) // 2]:.3f}", flush=True)
        state["gen"] += 1
        return c

    def cb(intermediate_result):
        x = intermediate_result.x
        rec = {"gen": state["gen"], "best_f": float(intermediate_result.fun), "best_x": [float(v) for v in x],
               "best_params": gos.decode(x), "t": time.time()}
        with (out / "gens.jsonl").open("a") as fh:
            fh.write(json.dumps(rec, default=float) + "\n")
        (out / "best.json").write_text(json.dumps(rec, indent=2, default=float))

    res = differential_evolution(lambda x: 0.0, bounds, maxiter=a.maxiter, popsize=a.popsize, seed=a.seed, init=init,
                                 integrality=integrality, workers=mapper, updating="deferred", polish=False,
                                 tol=0.0, atol=0.0, mutation=(0.5, 1.0), recombination=0.7, callback=cb)
    final = {"x": [float(v) for v in res.x], "f": float(res.fun), "params": gos.decode(res.x), "nfev": int(res.nfev),
             "nit": int(res.nit), "message": str(res.message)}
    (out / "final.json").write_text(json.dumps(final, indent=2, default=float))
    print("final", json.dumps(final, default=float))
    return 0


# ----------------------------------------------------------------------------------------------
# Gate calibration
# ----------------------------------------------------------------------------------------------

CALIB_CONFIGS = {
    "tuned_v1": REPO / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v1.yaml",     # must FAIL (shook on the real arm)
    "base_xport_tq_p05": REPO / "config" / "ur5e_real_pendulum_goal1_osc.yaml",     # must PASS (clean on the real arm)
    "tuned_v2": gos.TUNED_V2,                                                         # reported
}
CALIB_EXPECT = {"tuned_v1": False, "base_xport_tq_p05": True}


def _calib_job(job: dict) -> dict:
    return run_gate_cell(Path(job["cfg"]), job["dx"], job["move_s"], job["cond"], Path(job["out"]),
                         accel_guard=job["accel"]) | {"config": job["name"], "accel_run": job["accel"]}


def cmd_gate_calib(a) -> int:
    import concurrent.futures as cf

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = a.configs or list(CALIB_CONFIGS)
    cfgs = {n: (CALIB_CONFIGS[n] if n in CALIB_CONFIGS else Path(n)) for n in names}
    jobs = [{"cfg": str(cfgs[n]), "name": n, "dx": dx, "move_s": m, "cond": c, "accel": acc,
             "out": str(out / n / f"{c}_dx{dx:+.3f}_T{m:g}{'_accel' if acc else ''}")}
            for n in names for (c, dx, m) in gate_order() for acc in (False, True)]
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex:
        results = list(ex.map(_calib_job, jobs))
    report = {}
    for n in names:
        gate_cells = [r for r in results if r["config"] == n and not r["accel_run"]]
        acc_cells = {(r["cond"], r["dx"], r["move_s"]): r for r in results if r["config"] == n and r["accel_run"]}
        for c in gate_cells:
            ar = acc_cells[(c["cond"], c["dx"], c["move_s"])]
            c["accel_guard_0p5_ended_cell"] = "tcp_accel" in str(ar.get("termination_reason"))
            c["accel_guard_termination"] = ar.get("termination_reason")
        report[n] = {"pass": all(c["pass"] for c in gate_cells), "cells": gate_cells}
    (out / "gate_calibration.json").write_text(json.dumps(report, indent=1, default=float))
    print(f"{'config':20s} {'cond':20s} dx    T  Y_mm  Z_mm  hf      band_gr  term/fail")
    for n in names:
        for c in report[n]["cells"]:
            print(f"{n:20s} {c['cond']:20s} {c['dx']:+.2f} {c['move_s']:g}  "
                  f"{(c.get('max_abs_y_drift_m') or 0) * 1e3:5.1f} {(c.get('max_abs_z_drift_m') or 0) * 1e3:5.1f} "
                  f"{c.get('hf_qd_rms') or 0:.4f}  {(c.get('band') or {}).get('growth_ratio', 0):6.1f}  "
                  f"{'PASS' if c['pass'] else 'FAIL ' + '; '.join(c['fail'])}  accel0.5:{c['accel_guard_0p5_ended_cell']}")
        print(f"==> {n}: gate {'PASS' if report[n]['pass'] else 'FAIL'}")
    bad = [n for n, want in CALIB_EXPECT.items() if n in report and report[n]["pass"] != want]
    if bad:
        print("GATE CALIBRATION FAILED (gate does not measure the real failure): " + ", ".join(bad), flush=True)
        return 3
    print("gate calibration OK")
    return 0


# ----------------------------------------------------------------------------------------------
# Validation (ONE look)
# ----------------------------------------------------------------------------------------------

def failure_reason(r: dict) -> str | None:
    """Why a pendulum rollout record failed (None = success). The EARLIER of the production rate-guard trip and
    the harness guard decides the class: mismatch (model/measured TCP motion), oscillation (HF qd), tcp_rate
    (TCP speed/accel), qd_gt_3 (|qd| guard), tip_floor, error; otherwise no_switch / hold_failed."""
    if r.get("success"):
        return None
    if r.get("error"):
        return "error"
    cands = []
    rt = r.get("rate_trip")
    if rt:
        txt = str(rt.get("reason", "")).lower()
        cls = ("mismatch" if "mismatch" in txt else "oscillation" if "oscillation" in txt else "tcp_rate")
        cands.append((float(rt.get("t_s", 0.0)), cls))
    hg = r.get("harness_guard")
    if hg:
        txt = str(hg).lower()
        cands.append((float(r.get("harness_guard_t_s") or 0.0), "qd_gt_3" if "qd" in txt else "harness_guard"))
    if cands:
        return min(cands)[1]
    if r.get("tip_trip"):
        return "tip_floor"
    if not r.get("switched"):
        return "no_switch"
    return "hold_failed"


def failure_counts(recs: list[dict]) -> dict:
    out: dict[str, int] = {}
    for r in recs:
        f = failure_reason(r)
        if f is not None:
            out[f] = out.get(f, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def select_best(evals_path: Path, n_worlds: int = 16) -> dict:
    """PRE-REGISTERED selection rule: among gate-passing candidates scored on ALL worlds, the lowest search cost
    (ties: key order). Returns the eval record."""
    recs = [json.loads(line) for line in Path(evals_path).read_text().splitlines()]
    ok = [r for r in recs if r.get("gate_pass") and r.get("n_worlds", 0) >= n_worlds]
    if not ok:
        raise ValueError("no gate-passing candidate scored on every world")
    return min(ok, key=lambda r: (r["cost"], r["key"]))


def cmd_select(a) -> int:
    r = select_best(Path(a.evals))
    Path(a.out).write_text(json.dumps({"params": r["params"], "key": r["key"], "cost": r["cost"], "gen": r["gen"],
                                       "n_success_search": r["n_success"], "source": str(a.evals)}, indent=2, default=float))
    print("selected", r["key"], "cost", r["cost"], "gen", r["gen"], "search successes", r["n_success"], "/", r["n_worlds"])
    return 0


def _suite_tasks(p, out, suites, tag=""):
    tasks, index = [], {}
    for name, ws in suites.items():
        k0 = name == "V3"
        ts = gos.make_tasks(p, ws, cfg_dir=out / "configs", hold_s=4.0 if k0 else gos.HOLD_S,
                            duration_s=30.0 if k0 else 20.0 + gos.HOLD_S,
                            K_override=[0.0, 0.0, 0.0, 0.0] if k0 else None, tag="_K0" if k0 else "")
        index[name] = [t["task_id"] for t in ts]
        tasks += ts
    gt = gate_task(p, out / "configs", full=True)
    gt["task_id"] += "_T"
    tasks.append(gt)
    return tasks, index, gt["task_id"]


def _suite_report(p, res, index, gt_id, n, label=None) -> dict:
    rep = {"params": p, "params_key": gos.params_key(p), "suites": {}}
    for name in index:
        recs = [res[t] for t in index[name]]
        if name == "V3":
            for r in recs:
                r["success"] = bool(r.get("flip_and_hold"))   # conservative: the harness hold counts
        s = gos._summ(recs)
        s["failure_reasons"] = failure_counts(recs)
        rule = PASS_RULES.get(name)
        if rule is not None:
            s["rule"] = f"{rule[0]} {rule[1]}/{n}"
            s["pass"] = bool(s["k_success"] >= rule[1]) if rule[0] == ">=" else bool(s["k_success"] <= rule[1])
        rep["suites"][name] = s
        print(f"{label or 'cand'} {name}: {s['k_success']}/{s['n']} CI95 [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}]"
              f"{'' if rule is None else '  rule ' + s['rule'] + ' -> ' + ('PASS' if s['pass'] else 'FAIL')}"
              f"  rate_trips {s['n_rate_trip']} guards {s['n_harness_guard']} reasons {s['failure_reasons']}", flush=True)
    tr = res[gt_id]
    rep["transport_gate"] = {"pass": bool(tr["pass"]), "cells": tr["cells"]}
    print(f"{label or 'cand'} T (transport gate, full 12 cells): {'PASS' if tr['pass'] else 'FAIL'}", flush=True)
    return rep


def cmd_validate(a) -> int:
    out = Path(a.out)
    if (out / "validation.json").exists() or (out / "LOOKED.json").exists():
        raise SystemExit(f"{out} already holds a validation look; the validation is ONE look (prereg). Refusing.")
    out.mkdir(parents=True, exist_ok=True)
    (out / "LOOKED.json").write_text(json.dumps({"params": a.params, "reference": a.reference, "t": time.time(),
                                                  "host": os.uname().nodename, "cpu": _cpu_model()}))
    p = load_seed(a.params)
    backend = make_backend(a.backend)
    suites = validation_suites(a.n)
    tasks, index, gt_id = _suite_tasks(p, out, suites)
    refs = {}
    for rname in a.reference:
        rp = load_seed(rname)
        rt, ri, rg = _suite_tasks(rp, out / "reference" / rname, suites)
        tasks += rt
        refs[rname] = (rp, ri, rg)
    res = backend.run(tasks)
    report = _suite_report(p, res, index, gt_id, a.n)
    report.update({"pass_rules": PASS_RULES, "cpu": _cpu_model(), "host": os.uname().nodename})
    for name in suites:
        (out / f"{name}.jsonl").write_text("\n".join(json.dumps(res[t], default=float) for t in index[name]) + "\n")
    report["reference_rows_NOT_CANDIDATES"] = {n: _suite_report(rp, res, ri, rg, a.n, label=f"REF {n}")
                                                for n, (rp, ri, rg) in refs.items()}
    report["all_pass"] = all(report["suites"][k]["pass"] for k in PASS_RULES) and bool(report["transport_gate"]["pass"])
    (out / "validation.json").write_text(json.dumps(report, indent=2, default=float))
    print("ALL PASS" if report["all_pass"] else "NOT ALL PASS", flush=True)
    return 0


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


# ----------------------------------------------------------------------------------------------
# Write v3n outputs
# ----------------------------------------------------------------------------------------------

V3N_CONFIG = REPO / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v3n.yaml"
V3N_BUNDLE = REPO / "config" / "real_pendulum_goal1_params_tuned_v3n.json"
# the brief names config/ur5e_real_pendulum_goal1_osc_tuned_v3n.yaml; bundle config/real_pendulum_goal1_params_tuned_v3n.json


def cmd_write(a) -> int:
    from controller_core.x_axis_cartesian_impedance import CartesianImpedanceConfig

    rep = json.loads(Path(a.validation).read_text())
    if not rep.get("all_pass"):
        raise SystemExit("validation did not pass every pre-registered rule (V1/V2/V3/T); refusing to write v3n files")
    p = rep["params"]
    for path in (V3N_CONFIG, V3N_BUNDLE):
        if path.exists():
            raise SystemExit(f"{path} exists; refusing to overwrite")
    src = MODELRATE
    v2 = yaml.safe_load(src.read_text())
    g2 = v2["controller"]["gains"]
    sup = f"noisy-search winner {rep['params_key']} ({a.search_dir})"
    lines = [f"# Goal 1 real cart-pole OSC, tuned v3n (NOISE-AWARE catch), {time.strftime('%Y-%m-%d')}: derived from {src.name}.",
             "# Inner-loop gains searched JOINTLY with LQR K/a_max and the energy-law swing-up under the MEASURED real-arm",
             "# noise (realistic + worst, wrist friction 0, delay 5) behind a hard +-5 cm transport gate",
             f"# (tools/diagnostics/goal1_noisy_search.py; prereg outputs/goal1_noisy_search_2026-12-04/prereg.md).",
             f"# Validation ({Path(a.validation).parent}, {rep.get('cpu')}):"]
    for k, s in rep["suites"].items():
        lines.append(f"#   {k}: {s['k_success']}/{s['n']} CI95 [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}]"
                     f"{'  rule ' + s['rule'] + (' PASS' if s.get('pass') else ' FAIL') if 'rule' in s else '  (report only)'}")
    lines.append(f"#   T transport gate: {'PASS' if rep['transport_gate']['pass'] else 'FAIL'} (12 cells)")
    lines.append("# Changed vs the source (every other field -- hardware, rate-guard envelopes -- copied unchanged):")
    for k in gos.INNER_GAIN_KEYS:
        if abs(float(g2[k]) - float(p[k])) > 1e-12:
            lines.append(f"#   gains.{k}: {g2[k]} -> {p[k]:.6g}  ({sup})")
    if bool(v2["controller"].get("lambda_diagonal_shaping")) != bool(p["diag"]):
        lines.append(f"#   lambda_diagonal_shaping: {v2['controller'].get('lambda_diagonal_shaping')} -> {bool(p['diag'])} ({sup})")
    lines.append("# friction_feedforward stays false (the real arm uses UR friction_comp). Posture gains unchanged (tuned_v2).")
    lines.append("# SIM-validated only; the real +-5 cm transport gate still applies before any flip attempt.")
    for k in gos.INNER_GAIN_KEYS:
        v2["controller"]["gains"][k] = float(p[k])
    v2["controller"]["lambda_diagonal_shaping"] = bool(p["diag"])
    v2["controller"]["friction_feedforward"] = False
    if isinstance(v2.get("pendulum"), dict):
        v2["pendulum"]["params_json"] = gos._rel(V3N_BUNDLE)
    V3N_CONFIG.write_text("\n".join(lines) + "\n" + yaml.safe_dump(v2, sort_keys=False), encoding="utf-8")
    chk_cfg = yaml.safe_load(V3N_CONFIG.read_text())
    c = CartesianImpedanceConfig.from_controller_yaml_section(chk_cfg["controller"])
    for k in gos.INNER_GAIN_KEYS:
        assert abs(float(getattr(c, k)) - float(p[k])) < 1e-9, k
    assert bool(c.lambda_diagonal_shaping) == bool(p["diag"]) and c.friction_feedforward is False
    src_cfg = yaml.safe_load(src.read_text())
    assert chk_cfg["envelopes"] == src_cfg["envelopes"], "rate-guard envelopes must be unchanged"
    assert chk_cfg["controller"].get("safety") == src_cfg["controller"].get("safety")
    b = json.loads(gos.BUNDLE.read_text())
    b["swingup"] = {**{k: float(v) for k, v in p["swingup"].items()}, "provenance": sup}
    b["lqr"] = {"K": [float(k) for k in p["K"]], "a_max": float(p["lqr_a_max"]), "v_max": float(b["lqr"]["v_max"]),
                "provenance": sup}
    b["config"] = f"{gos._rel(V3N_CONFIG)} (controller_kind impedance)"
    b["source"] = (f"{b.get('source', '')} | swingup/lqr re-solved JOINTLY with the inner loop under measured real-arm noise by "
                   f"tools/diagnostics/goal1_noisy_search.py ({time.strftime('%Y-%m-%d')}); rest copied from {gos.BUNDLE.name}")
    b["validation_tuned_v3n"] = {k: {kk: v.get(kk) for kk in ("n", "k_success", "ci95", "rule", "pass")}
                                 for k, v in rep["suites"].items()}
    b["validation_tuned_v3n"]["T_transport_gate"] = rep["transport_gate"]["pass"]
    b.pop("sim_envelope", None)
    V3N_BUNDLE.write_text(json.dumps(b, indent=2) + "\n", encoding="utf-8")
    chk = json.loads(V3N_BUNDLE.read_text())
    assert chk["lqr"]["K"] == [float(k) for k in p["K"]] and abs(chk["lqr"]["a_max"] - p["lqr_a_max"]) < 1e-12
    for k, v in p["swingup"].items():
        assert abs(chk["swingup"][k] - float(v)) < 1e-12, k
    print("wrote", V3N_CONFIG, V3N_BUNDLE)
    return 0


def cmd_worker(a) -> int:
    import multiprocessing as mp

    if a.procs == 1:   # in-process: the PID the watcher holds IS the worker, so SIGTERM drains it
        _worker_loop(str(a.queue), 0)
        return 0
    procs = [mp.get_context("spawn").Process(target=_worker_loop, args=(str(a.queue), i)) for i in range(a.procs)]
    for pr in procs:
        pr.start()
    for pr in procs:
        pr.join()
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gate-calib")
    g.add_argument("--out", required=True)
    g.add_argument("--configs", nargs="*", default=None)
    g.add_argument("--workers", type=int, default=8)
    s = sub.add_parser("search")
    s.add_argument("--out", required=True)
    s.add_argument("--backend", default="local:4")
    s.add_argument("--popsize", type=int, default=4)
    s.add_argument("--maxiter", type=int, default=40)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--hold-s", type=float, default=gos.HOLD_S)
    s.add_argument("--race-n", type=int, default=4)
    s.add_argument("--duration-s", type=float, default=18.0)
    s.add_argument("--seed-params", nargs="*", default=[])
    w = sub.add_parser("worker")
    w.add_argument("--queue", required=True)
    w.add_argument("--procs", type=int, default=1)
    v = sub.add_parser("validate")
    v.add_argument("--out", required=True)
    v.add_argument("--backend", default="local:4")
    v.add_argument("--params", required=True)
    v.add_argument("--n", type=int, default=50)
    v.add_argument("--reference", nargs="*", default=[], help="reference rows (NOT candidates), e.g. tuned_v2_oldK")
    sel = sub.add_parser("select")
    sel.add_argument("--evals", required=True)
    sel.add_argument("--out", required=True)
    wr = sub.add_parser("write")
    wr.add_argument("--validation", required=True)
    wr.add_argument("--search-dir", required=True)
    a = ap.parse_args(argv)
    return {"gate-calib": cmd_gate_calib, "search": cmd_search, "worker": cmd_worker, "validate": cmd_validate, "select": cmd_select,
            "write": cmd_write}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
