"""Robust Goal 1 swing-up search under realistic encoder sensing (SIM ONLY).

Problem: the validated swing-up peaks at orientation error 0.247 rad vs the 0.25 rad
``ImpedanceSafetyMonitor`` guard and trips it under realistic encoder latency. Here the
swing-up parameters (k_e, a_max, k_pos, k_vel, kick amplitude/duration), the velocity
estimator (n, order) and the delay predictor's assumed latency are searched together
by scipy ``differential_evolution`` against a SCENARIO SET per candidate, with the LQR
catch K UNCHANGED and all guards at their stock values.

Scenario set per candidate (24 rollouts): latency {1, 2, 4, 6} ms (+U(0, 0.5 ms) jitter)
x zero error {-2, 0, +2} deg x 2 seeds, dropout 0.001.

Per-rollout score (higher is better), ``viol`` = any margin violation
(peak orientation > 0.18 rad, |qd| > 2.4 rad/s, |x-x0| > 0.20 m, tip z < 0.10 m)::

    clean flip_and_hold : 1.0, minus 0.5 if viol        (hard penalty)
    otherwise           : 0.3*(1 - min_theta_dist/pi) - 0.2*guard_fired   (search gradient)

cost = -mean(score) + 0.05*mean(peak_orient/0.25)   (tie-break: lower peak orientation).
Staged: a 4-rollout screen first; the remaining 20 only if the screen mean score >= 0.5
(otherwise cost uses the screen only, the rest counted as 0). DE runs in a PROCESS pool
(CLAUDE.md s7: threads do not parallelise these GIL-bound loops). Every evaluation is
appended to a JSONL; DE is deterministic for a seed and rollouts are deterministic, so
``--resume`` replays the same candidates and serves them from the JSONL cache.

CLI::

    --search --config C --out DIR [--workers N --popsize P --maxiter M --seed S --max-hours H]
    --validate --winner DIR/winner.json --out DIR      (fresh seeds, 50 rollouts + K=0)
    --smoke                                            (1 candidate, 24 rollouts, wall time)

Real-arm conditions (WP3, 2026-12-03; every default = the pre-WP3 behaviour)::

    --config C                       OSC config (real arm: ur5e_real_pendulum_goal1_osc_tuned_v2.yaml)
    --params-json P                  bundle -> K, lqr a_max/v_max, switch, constants the LAW
                                     believes, and the DE start point (swingup + estimator)
    --guard-profile workspace|legacy_tube, --workspace-volume-yaml Y   (TCP + pendulum tip)
    --latencies-ms 2 4 6 8 10        encoder latency set (default 1 2 4 6)
    --delay-steps-set 0 3            actuation delay steps set (default 0)
    --frictionloss-scales 0.7 1 1.5  arm-joint frictionloss multipliers (default 1)
    --rod-scales 0.9 1 1.1           pendulum hub+rod mass&inertia multipliers (default 1)

The scenario count stays 24 per candidate: each extra factor is assigned to the scenarios
as a seeded, balanced, decorrelated sequence (``_balanced``), not crossed. ``opts.json`` in
the output directory pins these so ``--resume`` cannot silently mix worlds, and ``winner.json``
carries them so ``--validate`` replays the same worlds.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time as _time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.diagnostics.pendulum_goal1_cascade_sim import (  # noqa: E402
    REALISTIC_ENCODER, STOCK_CONFIG, SWINGUP, load_workspace_volume_yaml, params_bundle_kwargs,
    run_job, split_bundle_kwargs,
)

WRIST_ORIENT_CONFIG = REPO_ROOT / "config" / "ur5e_mujoco_torque_osc_tuned_wrist_orient_friction_ff.yaml"

# Margin thresholds (>= 25% margin to the 0.25 orientation guard; 20% to |qd| 3.0).
ORIENT_MARGIN_RAD = 0.18
QD_MARGIN_RADPS = 2.4
X_DEV_MARGIN_M = 0.20
TIP_Z_MARGIN_M = 0.10
ORIENT_GUARD_RAD = 0.25

SEARCH_HOLD_S = 2.0      # search rollouts hold 2 s after the switch (validation uses 4 s)
SEARCH_DURATION_S = 10.0
VALID_HOLD_S = 4.0
VALID_DURATION_S = 14.0

LATENCIES_MS = (1.0, 2.0, 4.0, 6.0)
ZERO_ERRORS_DEG = (-2.0, 0.0, 2.0)
SEARCH_SEEDS = (0, 1)
STAGE1 = ((2.0, 0.0, 0), (6.0, 2.0, 0), (1.0, -2.0, 1), (4.0, 0.0, 1))

PARAM_NAMES = ("log10_k_e", "a_max", "k_pos", "k_vel", "kick_amplitude_m", "kick_duration_s",
               "pred_latency_ms", "est_n", "est_order")
# WIDE bounds. pred_latency_ms == 0 means predictor off.
BOUNDS = [(1.0, 3.4), (2.0, 30.0), (1.0, 80.0), (1.0, 40.0), (0.02, 0.25), (0.2, 1.2),
          (0.0, 8.0), (4, 16), (1, 2)]
INTEGRALITY = [False] * 6 + [False, True, True]
OLD_X0 = [math.log10(SWINGUP["k_e"]), SWINGUP["a_max"], SWINGUP["k_pos"], SWINGUP["k_vel"],
          SWINGUP["kick_amplitude_m"], SWINGUP["kick_duration_s"], 3.0, 8, 2]


def decode(x) -> dict:
    x = [float(v) for v in x]
    swing = {"k_e": 10.0 ** x[0], "a_max": x[1], "k_pos": x[2], "k_vel": x[3],
             "kick_amplitude_m": x[4], "kick_duration_s": x[5]}
    pred_ms = x[6]
    return {"swingup": swing,
            "predictor": {"enabled": pred_ms > 1e-6, "assumed_latency_s": pred_ms * 1e-3},
            "estimator": {"n": int(round(x[7])), "order": int(round(x[8]))}}


def _balanced(values, n: int, salt: int) -> list:
    """``n`` entries covering ``values`` as evenly as possible, in a seeded shuffled order
    (deterministic across processes/resumes; decorrelated from the scenario enumeration)."""
    vals = list(values)
    seq = [vals[i % len(vals)] for i in range(n)]
    if len(vals) > 1:
        rng = np.random.default_rng(12345 + int(salt))
        order = rng.permutation(n)
        seq = [seq[i] for i in order]
    return seq


def scenarios(latencies=LATENCIES_MS, zeros=ZERO_ERRORS_DEG, seeds=SEARCH_SEEDS,
              delay_steps=(0,), fric_scales=(1.0,), rod_scales=(1.0,)) -> list[tuple]:
    """``(lat_ms, zero_deg, seed, delay_steps, frictionloss_scale, rod_scale)``; the 3 extra
    factors are balanced over the lat x zero x seed grid, not crossed with it."""
    base = [(lat, z, s) for lat in latencies for z in zeros for s in seeds]
    n = len(base)
    d = _balanced(delay_steps, n, 1)
    f = _balanced(fric_scales, n, 2)
    r = _balanced(rod_scales, n, 3)
    return [(*b, int(d[i]), float(f[i]), float(r[i])) for i, b in enumerate(base)]


def stage1_scenarios(all_scen: list[tuple]) -> list[tuple]:
    """The 4-rollout screen: today's ``STAGE1`` triples when the grid contains them, else 4
    scenarios evenly spread over the grid."""
    key = {sc[:3]: sc for sc in all_scen}
    if all(t in key for t in STAGE1):
        return [key[t] for t in STAGE1]
    idx = sorted({int(round(i)) for i in np.linspace(0, len(all_scen) - 1, 4)})
    return [all_scen[i] for i in idx]


def old_x0_for(swingup: dict | None = None, est: dict | None = None) -> list:
    """DE start point: the module's validated swing-up, or a bundle's swingup/estimator."""
    sw = SWINGUP if swingup is None else swingup
    n, o = (8, 2) if est is None else (est["n"], est["order"])
    return [math.log10(sw["k_e"]), sw["a_max"], sw["k_pos"], sw["k_vel"],
            sw["kick_amplitude_m"], sw["kick_duration_s"], 3.0, n, o]


def build_job(cand: dict, scen: tuple, config_path, *, hold_s: float, duration_s: float,
              seed_offset: int = 0, K=None, truth: bool = False,
              job_extra: dict | None = None) -> dict:
    """``scen`` = (lat, z, seed) or (lat, z, seed, delay_steps, frictionloss_scale, rod_scale).
    ``job_extra``: run_goal1_cascade_sim kwargs shared by every rollout (bundle K / constants /
    switch, guard_profile, workspace_volume); the candidate's swingup is applied on top."""
    lat, z, seed, *extras = scen
    delay, fric, rod = (extras + [0, 1.0, 1.0][len(extras):]) if extras else (0, 1.0, 1.0)
    enc = None
    if not truth:
        enc = dict(REALISTIC_ENCODER)
        enc.update(latency_ms=float(lat), jitter_ms=0.5, dropout=0.001, zero_error_deg=float(z),
                   ls_n=cand["estimator"]["n"], ls_order=cand["estimator"]["order"])
    tag = f"lat{lat}_z{z:+.0f}_s{seed + seed_offset}"
    if (delay, fric, rod) != (0, 1.0, 1.0):
        tag += f"_d{int(delay)}_f{fric:g}_r{rod:g}"
    job = dict(job_extra or {})
    job.update(tag=tag, mode="flip_hold",
               swingup=cand["swingup"], encoder=enc, seed=int(seed + seed_offset),
               predictor=cand["predictor"], config_path=Path(config_path),
               hold_s=hold_s, duration_s=duration_s,
               actuation_delay_steps=int(delay), frictionloss_scale=float(fric),
               rod_scale=float(rod))
    if K is not None:
        job["K"] = list(K)
    return job


def rollout_metrics(r: dict) -> dict:
    env = r["envelope"]
    peak = float(env["max_orientation_error_rad"])
    qd = max(env["max_abs_qd_radps"])
    tip = env["min_tip_z_m"]
    viol = {
        "orient": peak > ORIENT_MARGIN_RAD,
        "qd": qd > QD_MARGIN_RADPS,
        "x_dev": env["max_abs_x_dev_m"] > X_DEV_MARGIN_M,
        "tip_z": (tip is not None and tip < TIP_Z_MARGIN_M),
    }
    clean = bool(r["flip_and_hold"] and not r["guard_fired"])
    any_viol = any(viol.values())
    if clean:
        score = 1.0 - (0.5 if any_viol else 0.0)
    else:
        score = 0.3 * (1.0 - min(r["min_theta_dist_from_inverted_rad"], math.pi) / math.pi) \
            - (0.2 if r["guard_fired"] else 0.0)
    sw = r.get("switch")
    return {"tag": r.get("tag"), "success": clean, "score": float(score), "viol": viol,
            "any_viol": any_viol, "peak_orient": peak, "max_qd": float(qd),
            "max_x_dev": float(env["max_abs_x_dev_m"]), "min_tip_z": tip,
            "guard_reason": r["guard_reason"], "guard_t_s": r["guard_t_s"],
            "abs_s_switch": None if sw is None else abs(float(sw["unstable_mode_s"])),
            "switch_t_s": None if sw is None else float(sw["t_s"]),
            "final_abs_phi_deg": float(r["final_abs_phi_deg"])}


def _cost(metrics: list[dict], n_total: int) -> float:
    s = sum(m["score"] for m in metrics) / n_total
    tb = sum(m["peak_orient"] / ORIENT_GUARD_RAD for m in metrics) / max(len(metrics), 1)
    return float(-s + 0.05 * tb)


def scenarios_from_opts(opts: dict | None) -> list[tuple]:
    o = opts or {}
    return scenarios(
        latencies=tuple(o.get("latencies_ms") or LATENCIES_MS),
        delay_steps=tuple(o.get("delay_steps_set") or (0,)),
        fric_scales=tuple(o.get("fric_scales") or (1.0,)),
        rod_scales=tuple(o.get("rod_scales") or (1.0,)))


def evaluate_candidate(args: tuple) -> dict:
    """Pool worker. args = (x, config_path_str, opts). Serial staged rollout set."""
    x, config_path, opts = args
    cand = decode(x)
    hold_s = opts.get("hold_s", SEARCH_HOLD_S)
    duration_s = opts.get("duration_s", SEARCH_DURATION_S)
    t0 = _time.time()
    all_scen = scenarios_from_opts(opts)
    je = opts.get("job_extra")
    stage1 = stage1_scenarios(all_scen)
    rest = [s for s in all_scen if s not in stage1]
    ms = []
    for sc in stage1:
        ms.append(rollout_metrics(run_job(build_job(cand, sc, config_path, hold_s=hold_s,
                                                    duration_s=duration_s, job_extra=je))))
    stage = 1
    if opts.get("force_full") or (
            np.mean([m["score"] for m in ms]) >= 0.5 and not opts.get("screen_only", False)):
        stage = 2
        for sc in rest:
            ms.append(rollout_metrics(run_job(build_job(cand, sc, config_path, hold_s=hold_s,
                                                        duration_s=duration_s, job_extra=je))))
    cost = _cost(ms, len(all_scen))
    return {"x": [float(v) for v in x], "cost": cost, "stage": stage, "n_rollouts": len(ms),
            "success_frac": float(sum(m["success"] for m in ms) / len(all_scen)),
            "n_success": int(sum(m["success"] for m in ms)),
            "n_viol": int(sum(m["any_viol"] for m in ms)),
            "peak_orient_max": float(max(m["peak_orient"] for m in ms)),
            "wall_s": _time.time() - t0, "decoded": cand, "metrics": ms}


# --------------------------------------------------------------------------- DE driver
class CachedPoolMap:
    """``map``-like callable for scipy DE: evaluates the population in a process pool,
    serves repeats from the JSONL cache (resume) and appends each new evaluation."""

    def __init__(self, pool, config_path: str, jsonl: Path, opts: dict, deadline=None,
                 evaluator=None):
        self.evaluator = evaluator or evaluate_candidate
        self.pool, self.config_path, self.jsonl, self.opts = pool, config_path, jsonl, opts
        self.cache = {}
        self.n_new = 0
        self.deadline = deadline
        if jsonl.exists():
            for line in jsonl.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.cache[tuple(rec["x"])] = rec
        self.best = None

    def _key(self, x):
        return tuple(float(v) for v in x)

    def __call__(self, func, iterable):
        xs = [self._key(x) for x in iterable]
        todo = [x for x in dict.fromkeys(xs) if x not in self.cache]
        if todo:
            tasks = [(list(x), self.config_path, self.opts) for x in todo]
            with open(self.jsonl, "a") as f:
                for rec in self.pool.imap_unordered(self.evaluator, tasks):
                    self.cache[tuple(rec["x"])] = rec
                    self.n_new += 1
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
        out = []
        for x in xs:
            rec = self.cache[x]
            out.append(rec["cost"])
            if self.best is None or rec["cost"] < self.best["cost"]:
                self.best = rec
        return out


def run_search(config_path: Path, out_dir: Path, *, workers: int, popsize: int, maxiter: int,
               seed: int, max_hours: float, resume: bool, evaluator=None,
               opts: dict | None = None, x0=None) -> dict:
    import multiprocessing as mp
    from scipy.optimize import differential_evolution

    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = out_dir / "evaluations.jsonl"
    if jsonl.exists() and not resume:
        raise SystemExit(f"{jsonl} exists; pass --resume to continue or remove it")
    opts = dict(opts or {})
    opts_path = out_dir / "opts.json"
    opts_doc = json.dumps({"config_path": str(config_path), "opts": opts}, sort_keys=True,
                          default=str)
    if opts_path.exists() and opts_path.read_text() != opts_doc:
        raise SystemExit(f"{opts_path} differs from this invocation's world "
                         f"(config/bundle/sets): refusing to mix cached evaluations")
    opts_path.write_text(opts_doc)
    deadline = _time.time() + max_hours * 3600.0
    t0 = _time.time()
    gen_log = out_dir / "generations.jsonl"
    with mp.get_context("spawn").Pool(workers) as pool:
        mapper = CachedPoolMap(pool, str(config_path), jsonl, opts, deadline, evaluator)
        state = {"gen": 0}

        def cb(*a, **k):
            state["gen"] += 1
            b = mapper.best
            with open(gen_log, "a") as f:
                f.write(json.dumps({"gen": state["gen"], "t_s": _time.time() - t0,
                                    "n_cached": len(mapper.cache), "best_cost": b["cost"],
                                    "best_success_frac": b["success_frac"],
                                    "best_peak_orient_max": b["peak_orient_max"],
                                    "best_x": b["x"]}) + "\n")
            print(f"gen {state['gen']} t={_time.time()-t0:.0f}s best_cost={b['cost']:.4f} "
                  f"succ={b['success_frac']:.3f} peak_max={b['peak_orient_max']:.3f}", flush=True)
            return _time.time() > deadline

        res = differential_evolution(
            lambda x: 0.0, BOUNDS, integrality=INTEGRALITY, popsize=popsize, maxiter=maxiter,
            seed=seed, init="latinhypercube", x0=OLD_X0 if x0 is None else x0, updating="deferred", workers=mapper,
            polish=False, tol=0.0, atol=0.0, callback=cb, mutation=(0.5, 1.0),
            recombination=0.8)
    best = mapper.best
    winner = {"config_path": str(config_path), "opts": opts, "x": best["x"],
              "decoded": best["decoded"],
              "cost": best["cost"], "success_frac": best["success_frac"],
              "peak_orient_max": best["peak_orient_max"], "n_evaluated": len(mapper.cache),
              "generations": state["gen"], "wall_s": _time.time() - t0,
              "de_message": str(res.message), "bounds": dict(zip(PARAM_NAMES, BOUNDS)),
              "at_bound": bound_report(best["x"])}
    (out_dir / "winner.json").write_text(json.dumps(winner, indent=2))
    return winner


def bound_report(x) -> dict:
    rep = {}
    for n, (lo, hi), v in zip(PARAM_NAMES, BOUNDS, x):
        w = hi - lo
        if v - lo <= 0.01 * w:
            rep[n] = "at_lower"
        elif hi - v <= 0.01 * w:
            rep[n] = "at_upper"
    return rep


# --------------------------------------------------------------------------- validation
def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    from scipy.stats import beta
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def fresh_validation_jobs(cand: dict, config_path, *, seed_base: int = 1000,
                          opts: dict | None = None) -> list[dict]:
    """50 rollouts, seeds disjoint from the search's {0,1}: latency {1,2,4,6,8} ms x
    zero {-2,0,+2} deg x 3 seeds = 45, plus 5 truth-sensing seeds. With ``opts`` the latency
    set is ``opts["latencies_ms"]`` (if given) and delay/friction/rod are balanced over the 45
    (and the truth seeds cycle the same sets), all rollouts sharing ``opts["job_extra"]``."""
    o = opts or {}
    lats = tuple(o.get("latencies_ms") or (1.0, 2.0, 4.0, 6.0, 8.0))
    je = o.get("job_extra")
    grid = scenarios(latencies=lats, zeros=ZERO_ERRORS_DEG, seeds=(0, 1, 2),
                     delay_steps=tuple(o.get("delay_steps_set") or (0,)),
                     fric_scales=tuple(o.get("fric_scales") or (1.0,)),
                     rod_scales=tuple(o.get("rod_scales") or (1.0,)))
    jobs = [build_job(cand, sc, config_path, hold_s=VALID_HOLD_S, duration_s=VALID_DURATION_S,
                      seed_offset=seed_base, job_extra=je) for sc in grid]
    truth = scenarios(latencies=(0.0,), zeros=(0.0,), seeds=tuple(range(5)),
                      delay_steps=tuple(o.get("delay_steps_set") or (0,)),
                      fric_scales=tuple(o.get("fric_scales") or (1.0,)),
                      rod_scales=tuple(o.get("rod_scales") or (1.0,)))
    for sc in truth:
        j = build_job(cand, sc, config_path, hold_s=VALID_HOLD_S, duration_s=VALID_DURATION_S,
                      seed_offset=seed_base, truth=True, job_extra=je)
        j["tag"] = f"truth_s{sc[2] + seed_base}"
        jobs.append(j)
    return jobs


def pct(v, q):
    return float(np.percentile(np.asarray(v, dtype=float), q))


def summarize_validation(results: list[dict], k0: list[dict]) -> dict:
    ms = [rollout_metrics(r) for r in results]
    n = len(ms)
    k = sum(m["success"] for m in ms)
    lo, hi = clopper_pearson(k, n)
    peaks = [m["peak_orient"] for m in ms]
    env = [r["envelope"] for r in results]
    qd = np.max([e["max_abs_qd_radps"] for e in env], axis=0)
    tau = np.max([e["max_abs_tau_nm"] for e in env], axis=0)
    tips = [e["min_tip_z_m"] for e in env if e["min_tip_z_m"] is not None]
    s_sw = [m["abs_s_switch"] for m in ms if m["abs_s_switch"] is not None]
    out = {
        "n": n, "n_success": int(k), "success_rate": k / n,
        "success_ci95_exact": [lo, hi],
        "peak_orientation_rad": {"p50": pct(peaks, 50), "p95": pct(peaks, 95), "max": float(max(peaks))},
        "n_margin_violations": int(sum(m["any_viol"] for m in ms)),
        "n_guard_fired": int(sum(bool(r["guard_fired"]) for r in results)),
        "envelope_max": {
            "tcp_speed_mps": max(e["max_tcp_speed_mps"] for e in env),
            "tcp_accel_mps2": max(e["max_tcp_accel_mps2"] for e in env),
            "abs_qd_radps_per_joint": [float(v) for v in qd],
            "x_dev_m": max(e["max_abs_x_dev_m"] for e in env),
            "y_dev_m": max(e["max_abs_y_dev_m"] for e in env),
            "z_dev_m": max(e["max_abs_z_dev_m"] for e in env),
            "min_tip_z_m": float(min(tips)) if tips else None,
            "abs_tau_nm_per_joint": [float(v) for v in tau]},
        "switch_abs_s": ({"n": len(s_sw), "p50": pct(s_sw, 50), "p95": pct(s_sw, 95),
                          "max": float(max(s_sw))} if s_sw else None),
        "per_latency_success": {},
        "k0_counterfactual": [{"tag": r.get("tag"), "flip_and_hold": bool(r["flip_and_hold"]),
                               "final_abs_phi_deg": float(r["final_abs_phi_deg"]),
                               "guard_reason": r["guard_reason"]} for r in k0],
        "k0_all_fall": bool(all(not r["flip_and_hold"] for r in k0)),
        "failures": [{"tag": m["tag"], "guard_reason": m["guard_reason"],
                      "guard_t_s": m["guard_t_s"], "peak_orient": m["peak_orient"]}
                     for m in ms if not m["success"]],
    }
    for lat in ("lat1.0", "lat2.0", "lat4.0", "lat6.0", "lat8.0", "lat10.0", "truth"):
        sel = [m for m in ms if (m["tag"] or "").startswith(lat)]
        if sel:
            out["per_latency_success"][lat] = f"{sum(m['success'] for m in sel)}/{len(sel)}"
    return out


def run_validation(winner_path: Path, out_dir: Path, workers: int) -> dict:
    import multiprocessing as mp
    w = json.loads(Path(winner_path).read_text())
    cand = w["decoded"]
    cfg = w["config_path"]
    jobs = fresh_validation_jobs(cand, cfg, opts=w.get("opts"))
    k0_jobs = []
    for j in jobs[:: max(1, len(jobs) // 5)][:5]:
        j2 = dict(j)
        j2["K"] = [0.0, 0.0, 0.0, 0.0]
        j2["tag"] = "K0_" + j["tag"]
        k0_jobs.append(j2)
    with mp.get_context("spawn").Pool(workers) as pool:
        res = pool.map(run_job, jobs, chunksize=1)
        k0 = pool.map(run_job, k0_jobs, chunksize=1)
    for r in res + k0:
        r.pop("history", None)
    summ = summarize_validation(res, k0)
    summ["winner"] = w["decoded"]
    summ["config_path"] = cfg
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"validation_{Path(cfg).stem}.json").write_text(
        json.dumps({"summary": summ, "results": [rollout_metrics(r) for r in res]}, indent=2))
    return summ


def stub_evaluator(args: tuple) -> dict:
    """Test double (picklable, top-level): 0.3 s of 'work', smooth cost, same record keys."""
    x, _cfg, _opts = args
    _time.sleep(0.3)
    c = float(sum(((float(v) - lo) / (hi - lo) - 0.3) ** 2 for v, (lo, hi) in zip(x, BOUNDS)))
    return {"x": [float(v) for v in x], "cost": c, "stage": 1, "n_rollouts": 0,
            "success_frac": 0.0, "n_success": 0, "n_viol": 0, "peak_orient_max": 0.0,
            "wall_s": 0.3, "decoded": decode(x), "metrics": []}


def run_smoke(config_path: Path, opts: dict | None = None, x0=None) -> dict:
    """One candidate, all 24 rollouts (serial, one core): wall-time probe."""
    t0 = _time.time()
    rec = evaluate_candidate((OLD_X0 if x0 is None else x0, str(config_path),
                              dict(opts or {}, force_full=True)))
    return {"wall_s": _time.time() - t0, "rollouts": rec["n_rollouts"],
            "cost": rec["cost"], "n_success": rec["n_success"],
            "n_viol": rec["n_viol"], "peak_orient_max": rec["peak_orient_max"]}


def opts_from_args(a) -> tuple[dict, list | None]:
    """(opts, DE x0) from parsed CLI args. Empty opts / x0 None when no condition flag is
    given (= pre-WP3 behaviour)."""
    opts: dict = {}
    x0 = None
    job_extra: dict = {}
    if a.params_json is not None:
        job_extra, est = split_bundle_kwargs(params_bundle_kwargs(a.params_json))
        job_extra.pop("swingup")          # the candidate supplies it
        job_extra.pop("damp", None)       # flip_hold never uses it
        x0 = old_x0_for(params_bundle_kwargs(a.params_json)["swingup"], est)
    if a.guard_profile is not None:
        job_extra["guard_profile"] = a.guard_profile
    if a.workspace_volume_yaml is not None:
        job_extra["workspace_volume"] = load_workspace_volume_yaml(a.workspace_volume_yaml)
    if job_extra:
        opts["job_extra"] = job_extra
    for key, val in (("latencies_ms", a.latencies_ms), ("delay_steps_set", a.delay_steps_set),
                     ("fric_scales", a.frictionloss_scales), ("rod_scales", a.rod_scales)):
        if val:
            opts[key] = list(val)
    return opts, x0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--search", action="store_true")
    p.add_argument("--validate", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--config", type=Path, default=STOCK_CONFIG)
    p.add_argument("--params-json", type=Path, default=None,
                   help="params bundle: K / lqr / switch / constants for every rollout and the "
                        "DE start point (swingup + estimator)")
    p.add_argument("--guard-profile", choices=["workspace", "legacy_tube"], default=None)
    p.add_argument("--workspace-volume-yaml", type=Path, default=None)
    p.add_argument("--latencies-ms", type=float, nargs="+", default=None,
                   help="encoder latency set (default 1 2 4 6; validation 1 2 4 6 8)")
    p.add_argument("--delay-steps-set", type=int, nargs="+", default=None,
                   help="actuation delay steps (2 ms each) balanced over the scenarios; default 0")
    p.add_argument("--frictionloss-scales", type=float, nargs="+", default=None,
                   help="arm-joint dof_frictionloss multipliers; default 1")
    p.add_argument("--rod-scales", type=float, nargs="+", default=None,
                   help="pendulum hub+rod mass&inertia multipliers; default 1")
    p.add_argument("--winner", type=Path, default=None)
    p.add_argument("--out", type=Path, required=False, default=Path("outputs/goal1_robust_search_2026-11-30"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--popsize", type=int, default=8)
    p.add_argument("--maxiter", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-hours", type=float, default=1.6)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args(argv)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    opts, x0 = opts_from_args(a)
    if a.smoke:
        print(json.dumps(run_smoke(a.config, opts, x0), indent=2))
    elif a.search:
        w = run_search(a.config, a.out, workers=a.workers, popsize=a.popsize, maxiter=a.maxiter,
                       seed=a.seed, max_hours=a.max_hours, resume=a.resume, opts=opts, x0=x0)
        print(json.dumps(w, indent=2))
    elif a.validate:
        s = run_validation(a.winner, a.out, a.workers)
        print(json.dumps(s, indent=2))
    else:
        p.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
