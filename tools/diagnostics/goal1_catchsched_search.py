"""Goal 1 inner-loop arm A: swing up on tuned_v2, switch to CATCH gains at the LQR handoff (SIM ONLY).

WP7 arm A, 2026-12-03. Nothing here connects to hardware: every rollout is
``pendulum_goal1_cascade_sim.run_goal1_cascade_sim`` (MuJoCo + the real ``Goal1Cascade`` law +
the production ``XAxisCartesianImpedanceController`` + the production
``hardware.safety.CartesianMoveMonitor`` as a pure-numpy rate guard on the sim state).

What is searched (scipy differential_evolution, 16 dims, see ``PARAM_NAMES``/``BOUNDS``): the
catch inner-loop gain set (kp/kd x,y,z + lambda_diagonal_shaping + kp_rot/kd_rot) the OSC moves
to at the LQR switch, the blend window/shape, and the 4-gain LQR K + its a_max. The swing-up runs
on ``config/ur5e_real_pendulum_goal1_osc_tuned_v2.yaml`` unchanged. No gain may go ABOVE
tuned_v2: kp_y/kd_y/kp_z/kd_z/kp_rot/kd_rot are capped at tuned_v2's values, kd_x at 84;
posture / joint damping / wrist-orientation gains stay at tuned_v2. kp_rot/kd_rot were added
(run 3) after a measured ablation: with tuned_v2's task-rotation PD (40.26 / 26.319) NO catch
held even with truth sensing and zero delay, and lowering only those two recovers it
(outputs/goal1_catchsched_2026-12-03/ablation_probe.json). CAUTION: tuned_v2 raised them to
damp a REAL ~40 Hz rotation/vz oscillation the sim cannot reproduce, so a lowered catch value
is a sim-to-real risk.

Scored END TO END (swing-up -> switch -> 10 s hold) over a fixed, seeded scenario set drawn from
the randomized conditions (actuation delay 3 [and 5 on a quarter], encoder latency U{2..8} ms,
arm frictionloss scale {0.3, 1.0}, rod mass/inertia U[0.95, 1.05], controller friction
feedforward on/off). Guards ON: the harness's ImpedanceSafetyMonitor (|qd| 3.0, workspace
profile: tube = advisory) and the r3_flip_hold stage rate/integrity guards of
``config/ur5e_real_pendulum_goal1_osc_tuned_v2_modelrate.yaml`` (qd 3.0, TCP 1.5 m/s, accel 17.1
gap 2, vibration 0.03, model/measured mismatch) -- a trip ends the rollout as a failure.

Speed: the swing-up does not depend on any searched parameter (K, a_max and the catch schedule
act from the switch tick on), so each task runs ONE swing-up per scenario and ``os.fork``s one
child per candidate on the switch tick (``run_goal1_cascade_sim(switch_hook=...)`` re-steps that
tick with the candidate's K / a_max / schedule). A child is the same process state, so this is
exact; ``tests/mujoco/test_goal1_catch_schedule.py`` checks fork == full rollout.

Sub-commands: ``smoke``, ``search`` (one DE island per invocation; islands = shards, resumable
from ``evaluations.jsonl``), ``validate`` (fresh seeds, full rollouts, pre-registered rules),
``write-config`` (named YAML + re-parse assertions).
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

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from tools.diagnostics import pendulum_goal1_cascade_sim as g1  # noqa: E402

TUNED_V2 = REPO_ROOT / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v2.yaml"
MODELRATE = REPO_ROOT / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v2_modelrate.yaml"
BUNDLE = REPO_ROOT / "config" / "real_pendulum_goal1_params.json"
STAGE = "r3_flip_hold"
FALL_ABORT_RAD = 0.7          # = r3_flip_hold fall_phi_rad
HOLD_S = 10.0
DURATION_S = 40.0             # switch must happen by 30 s

# WP6 latency-robust K on the friction_ff loop (outputs/goal1_lqr_tuned_v2_2026-12-03/
# bundle_ffsearch_gen3.json, scratch, not validated) and the WP6 bisected catch inner loop
# (goal1_lqr_tuned_v2.CANDIDATE_*): the DE start point.
WP6_K = [9.157, -134.145, 732.033, 69.691]
WP6_A_MAX = 9.68
WP6_CATCH = {"kp_x": 400.0, "kd_x": 40.0, "kp_y": 80.0, "kd_y": 15.0, "kp_z": 120.0, "kd_z": 20.0}

# tuned_v2 values that cap the box (CLAUDE.md s7: re-parse, do not trust the file by eye;
# tests assert these equal the parsed config).
V2_CAPS = {"kp_y": 2799.701, "kd_y": 18.576, "kp_z": 2369.276, "kd_z": 30.608,
           "kp_rot": 40.26, "kd_rot": 26.319}
KD_X_MAX = 84.0

PARAM_NAMES = ("kp_x", "kd_x", "log10_kp_y", "kd_y", "log10_kp_z", "kd_z",
               "lambda_diagonal_shaping", "blend_s", "blend_smooth",
               "K_x", "K_v", "K_phi", "K_phidot", "lqr_a_max", "kp_rot", "kd_rot")
BOUNDS = [(150.0, 800.0), (20.0, KD_X_MAX),
          (math.log10(20.0), math.log10(V2_CAPS["kp_y"])), (3.0, V2_CAPS["kd_y"]),
          (math.log10(40.0), math.log10(V2_CAPS["kp_z"])), (3.0, V2_CAPS["kd_z"]),
          (0, 1), (0.0, 0.3), (0, 1),
          (-150.0, 150.0), (-600.0, 0.0), (100.0, 6000.0), (0.0, 600.0), (2.0, 25.0),
          (0.0, V2_CAPS["kp_rot"]), (0.0, V2_CAPS["kd_rot"])]
# K / a_max bounds widened 2026-12-03 after the first 8 DE generations pinned K_phi (2331/2500)
# and K_phidot (222/250) at their ceilings (CLAUDE.md: a bound-pinned optimum says nothing about
# feasibility); first-run box: K_x [-60,40], K_v [-300,0], K_phi [150,2500], K_phidot [0,250],
# a_max [3,20] (outputs/goal1_catchsched_2026-12-03/island{0,1}).
INTEGRALITY = [False] * 6 + [True, False, True] + [False] * 7
X0 = [WP6_CATCH["kp_x"], WP6_CATCH["kd_x"], math.log10(WP6_CATCH["kp_y"]), WP6_CATCH["kd_y"],
      math.log10(WP6_CATCH["kp_z"]), WP6_CATCH["kd_z"], 0, 0.1, 1, *WP6_K, WP6_A_MAX,
      0.0, 10.0]   # kp_rot / kd_rot start: the stock friction_ff config's values (ablation)

# Scenario sets. Search and validation seeds are disjoint (encoder seed ranges and RNG streams).
SEARCH_RNG_SEED = 2026120301
SEARCH_SEED_BASE = 100
N_SEARCH_SCEN = 16
SCREEN_IDX = (0, 4, 9, 11)           # stage-1 screen (all four reach the switch)
# Search scenarios whose tuned_v2 SWING-UP trips the r3_flip_hold vibration guard before the
# switch (measured, outputs/goal1_catchsched_2026-12-03/search_scenario_survey.json). No searched
# parameter acts before the switch, so their cost is a constant: skipped in the search (they are
# NOT skipped in validation, which counts them as failures).
SEARCH_SKIP = (1, 2, 6, 7, 12, 13, 15)
VALID_RNG_SEED = 2026120399
VALID_SEED_BASE = 5000
N_VALID = 50

# Pre-registered "torque step small" rule (fixed before the search ran): for every joint,
# max per-tick |d tau_cmd| over the blend window <= max(1.5 x the same over the 500 ms before
# the switch, 1% of that joint's torque limit).
TORQUE_LIMITS = (150.0, 150.0, 150.0, 28.0, 28.0, 28.0)
BUMP_RATIO_MAX = 1.5
BUMP_FLOOR_FRAC = 0.01


def decode(x) -> dict:
    x = [float(v) for v in x]
    gains = {"kp_x": x[0], "kd_x": x[1], "kp_y": 10.0 ** x[2], "kd_y": x[3],
             "kp_z": 10.0 ** x[4], "kd_z": x[5]}
    if len(x) > 14:  # run-3 box (16 dims); 14-dim records from runs 1-2 still decode
        gains.update(kp_rot=x[14], kd_rot=x[15])
    return {
        "catch_schedule": {"gains": gains, "lambda_diagonal_shaping": bool(int(round(x[6]))),
                           "blend_s": x[7], "blend_shape": "smooth" if int(round(x[8])) else "linear",
                           "method": "torque_blend"},
        "K": x[9:13], "lqr_a_max": x[13],
    }


NOISE_SPEC: dict | None = None   # real-arm noise model spec (simulation/real_arm_noise.py); None = off


def set_noise_spec(spec: dict | None) -> None:
    global NOISE_SPEC
    NOISE_SPEC = spec


def _attach_noise(scens: list[dict]) -> list[dict]:
    """Opt-in real-arm noise on every scenario. The episode then OWNS the actuation delay and the friction
    scale (scenario delay -> 0 so the drawn delay is used, fric -> 1.0 so friction is not drawn twice); the
    episode seed is the spec seed + the scenario seed. The spec rides in the scenario dict, so spawned pool
    workers and the world.json resume check both see it."""
    if NOISE_SPEC is None:
        return scens
    return [dict(s, noise={**NOISE_SPEC, "seed": int(NOISE_SPEC.get("seed", 0)) + int(s["seed"])},
                 delay=0, fric=1.0) for s in scens]


def make_scenarios(n: int, rng_seed: int, seed_base: int, *, delay5_frac: float = 0.25) -> list[dict]:
    """Seeded randomized conditions. delay / friction scale / friction_ff are BALANCED (exact
    shares, shuffled); latency U{2..8} ms integers and rod scale U[0.95, 1.05] drawn."""
    rng = np.random.default_rng(int(rng_seed))
    n5 = int(round(delay5_frac * n))
    delays = rng.permutation([5] * n5 + [3] * (n - n5))
    fric = rng.permutation([0.3 if i % 2 == 0 else 1.0 for i in range(n)])
    ffw = rng.permutation([bool(i % 2) for i in range(n)])
    lat = rng.integers(2, 9, size=n)
    rod = rng.uniform(0.95, 1.05, size=n)
    return _attach_noise([{"id": i, "seed": int(seed_base + i), "delay": int(delays[i]),
                           "latency_ms": float(lat[i]), "fric": float(fric[i]), "rod": float(rod[i]),
                           "ffw": bool(ffw[i])} for i in range(n)])


def search_scenarios() -> list[dict]:
    return make_scenarios(N_SEARCH_SCEN, SEARCH_RNG_SEED, SEARCH_SEED_BASE)


def validation_scenarios() -> list[dict]:
    """50 fresh seeds, delay 3 for all (the delay-5 / fixed-latency / fixed-friction variants are
    the SAME scenarios with one factor replaced)."""
    return make_scenarios(N_VALID, VALID_RNG_SEED, VALID_SEED_BASE, delay5_frac=0.0)


_BASE_KW = None


def base_kwargs() -> tuple[dict, dict]:
    global _BASE_KW
    if _BASE_KW is None:
        run_kw, est = g1.split_bundle_kwargs(g1.params_bundle_kwargs(BUNDLE))
        run_kw.pop("damp", None)
        _BASE_KW = (run_kw, est)
    return _BASE_KW


def scenario_job(scen: dict, *, hold_s: float = HOLD_S, duration_s: float = DURATION_S,
                 decoded: dict | None = None, rate_guard: bool = True) -> dict:
    """run_goal1_cascade_sim kwargs (minus the rig) for one scenario. ``decoded`` None -> the
    placeholder K / a_max (irrelevant before the switch; the fork hook replaces them)."""
    run_kw, est = base_kwargs()
    enc = dict(g1.REALISTIC_ENCODER, latency_ms=float(scen["latency_ms"]), ls_n=est["n"],
               ls_order=est["order"])
    job = dict(run_kw)
    job.update(mode="flip_hold", encoder=enc, seed=int(scen["seed"]), duration_s=float(duration_s),
               hold_s=float(hold_s), config_path=TUNED_V2,
               actuation_delay_steps=int(scen["delay"]), guard_profile="workspace",
               frictionloss_scale=float(scen["fric"]), rod_scale=float(scen["rod"]),
               controller_overrides=({"friction_feedforward": True} if scen["ffw"] else None),
               extra_metrics=True, fall_abort_rad=FALL_ABORT_RAD,
               K=list(WP6_K), lqr_a_max=WP6_A_MAX)
    if scen.get("noise"):
        job["noise"] = scen["noise"]
    if rate_guard:
        job["rate_guard"] = {"config": str(MODELRATE), "stage": STAGE}
    if decoded is not None:
        job["K"] = [float(v) for v in decoded["K"]]
        job["lqr_a_max"] = float(decoded["lqr_a_max"])
        job["catch_schedule"] = decoded["catch_schedule"]
    return job


def bump_check(ts: dict | None) -> dict:
    """Pre-registered torque-step rule (see BUMP_*)."""
    if not ts or ts.get("max_step_dtau_blend_nm") is None or ts.get(
            "max_step_dtau_pre_switch_500ms_nm") is None:
        return {"ok": None, "ratio": None}
    bl = np.asarray(ts["max_step_dtau_blend_nm"], float)
    pre = np.asarray(ts["max_step_dtau_pre_switch_500ms_nm"], float)
    allow = np.maximum(BUMP_RATIO_MAX * pre, BUMP_FLOOR_FRAC * np.asarray(TORQUE_LIMITS))
    ratio = bl / allow
    return {"ok": bool(np.all(ratio <= 1.0)), "ratio": float(ratio.max()),
            "worst_joint": int(np.argmax(ratio))}


def rollout_metrics(r: dict) -> dict:
    """Compact per-rollout record (JSON-able) + the scenario cost (lower is better)."""
    w = r.get("wp7") or {}
    rg = (w.get("rate_guard") or {})
    rmax = rg.get("max") or {}
    lim = rg.get("limits") or {}
    hold = w.get("hold") or {}
    fl = w.get("floor") or {}
    pe = w.get("phase_envelope") or {}
    sw = r.get("switch")
    ts = w.get("torque_step")
    bump = bump_check(ts)
    m = {
        "tag": r.get("tag"), "seed": r.get("seed"),
        "switched": bool(r["switched"]), "flip_and_hold": bool(r["flip_and_hold"]),
        "held": bool(r["held"]), "guard_fired": bool(r["guard_fired"]),
        "guard_reason": r["guard_reason"], "guard_t_s": r["guard_t_s"],
        "guard_phase": r.get("guard_phase"),
        "fall_abort_t_s": (r.get("fall_abort") or {}).get("t_s"),
        "switch_t_s": None if sw is None else float(sw["t_s"]),
        "abs_s_switch": None if sw is None else abs(float(sw["unstable_mode_s"])),
        "switch_phi_rad": None if sw is None else float(sw["phi_from_inverted_rad"]),
        "switch_thetadot": None if sw is None else float(sw["thetadot_radps"]),
        "switch_target_x_vel": None if sw is None else float(sw["target_x_vel_mps"]),
        "hold_s": float(r["hold_duration_s"]),
        "max_abs_phi_after_switch": float(r["max_abs_phi_after_switch_rad"]),
        "final_abs_phi": float(r["final_abs_phi_rad"]),
        "tail_1s_max_abs_phi": hold.get("tail_1s_max_abs_phi_rad"),
        "settle_0p05_s": hold.get("settle_0p05_s"),
        "rate_max": rmax, "rate_limits": lim, "rate_first_trip": rg.get("first_trip"),
        "max_tcp_speed_fd": r["envelope"]["max_tcp_speed_mps"],
        "max_abs_qd": max(r["envelope"]["max_abs_qd_radps"]),
        "y_dev": pe.get("y"), "z_dev": pe.get("z"), "orient": pe.get("orient"),
        "min_tip_z_m": r["min_tip_z_m"],
        "min_body_point_clearance_m": fl.get("min_body_point_clearance_m"),
        "min_moving_point_clearance_m": fl.get("min_moving_point_clearance_m"),
        "torque_step": ts, "bump": bump,
        "strict": bool(r["flip_and_hold"] and hold.get("tail_1s_max_abs_phi_rad") is not None
                       and hold["tail_1s_max_abs_phi_rad"] <= 0.05),
    }
    m["cost"] = scenario_cost(m)
    return m


def scenario_cost(m: dict) -> float:
    """Lower is better. Terms: hold success / hold fraction, settle (tail |phi|), peak |phi|,
    capture |s| at the switch (constant across candidates for a scenario: the swing-up is
    fixed), safety (any guard trip; rate-guard margins over 0.8 of each limit), the torque
    step, y/z excursion after the switch, tip / body floor clearance."""
    if not m["switched"]:
        return 12.0
    c = 0.0
    c += 4.0 * (1.0 - min(m["hold_s"] / HOLD_S, 1.0))
    c += 0.0 if m["flip_and_hold"] else 2.0
    tail = m["tail_1s_max_abs_phi"]
    c += 1.0 * min(1.0 if tail is None else tail, 0.5) / 0.5
    c += 0.5 * min(m["max_abs_phi_after_switch"], 1.0)
    c += 0.2 * min((m["abs_s_switch"] or 0.0) / 1.2, 3.0)
    if m["guard_fired"]:
        c += 2.0
    rm, lim = m["rate_max"] or {}, m["rate_limits"] or {}
    for k, lk in (("tcp_accel_mps2", "max_tcp_accel_mps2"), ("tcp_speed_mps", "max_tcp_speed_mps"),
                  ("abs_qd_radps", "qd_max_radps"), ("qd_hf_rms_radps", "max_qd_hf_rms_radps")):
        if rm.get(k) is not None and lim.get(lk):
            c += 3.0 * max(0.0, float(rm[k]) / float(lim[lk]) - 0.8)
    b = m["bump"]
    if b.get("ratio") is not None:
        c += 1.0 * max(0.0, b["ratio"] - 1.0)
    for key in ("y_dev", "z_dev"):
        v = (m.get(key) or {}).get("after_switch")
        if v is not None:
            c += 5.0 * max(0.0, float(v) - 0.03)
    if m["min_tip_z_m"] is not None:
        c += 10.0 * max(0.0, 0.10 - float(m["min_tip_z_m"]))
    if m["min_moving_point_clearance_m"] is not None:
        c += 10.0 * max(0.0, 0.05 - float(m["min_moving_point_clearance_m"]))
    return float(c)


# --------------------------------------------------------------------------- fork evaluation
class _ParentDone(Exception):
    pass


def _child_send(wfd: int, payload: dict) -> None:
    try:
        data = json.dumps(payload, default=float).encode()
        with os.fdopen(wfd, "wb") as f:
            f.write(data)
    finally:
        os._exit(0)


def eval_task(args: tuple) -> list[dict]:
    """Pool worker. args = (scenario, [x, ...]). One swing-up, one forked child per candidate
    at the switch tick. Returns one metrics dict per x (same order)."""
    scen, xs = args
    rig = g1._rig()
    out: list = [None] * len(xs)
    child: dict = {}

    def hook(_info):
        for i, x in enumerate(xs):
            rfd, wfd = os.pipe()
            pid = os.fork()
            if pid == 0:
                os.close(rfd)
                child["wfd"] = wfd
                d = decode(x)
                return {"K": d["K"], "lqr_a_max": d["lqr_a_max"],
                        "catch_schedule": d["catch_schedule"]}
            os.close(wfd)
            with os.fdopen(rfd, "rb") as f:
                data = f.read()
            os.waitpid(pid, 0)
            out[i] = json.loads(data) if data else {"error": "child produced no output"}
        raise _ParentDone()

    t0 = _time.time()
    job = scenario_job(scen)
    try:
        r = g1.run_goal1_cascade_sim(
            rig["model"], hanging_angle=rig["hanging_angle"], inverted_angle=rig["inverted_angle"],
            constants=rig["constants"], arm_q=rig["arm_q"], switch_hook=hook, **job)
    except _ParentDone:
        for i, o in enumerate(out):
            if o is not None and "error" not in o:
                o["scenario"] = scen["id"]
        return out
    except BaseException as e:  # noqa: BLE001
        if child:
            _child_send(child["wfd"], {"error": repr(e)})
        raise
    if child:
        r.pop("history", None)
        m = rollout_metrics(r)
        m["wall_s"] = _time.time() - t0
        _child_send(child["wfd"], m)
    # never switched / tripped before the switch: the same for every candidate
    m = rollout_metrics(r)
    m["scenario"] = scen["id"]
    m["no_fork"] = True
    return [dict(m) for _ in xs]


def _err_metrics(err: str) -> dict:
    return {"error": err, "cost": 20.0, "flip_and_hold": False, "switched": False}


class TwoStageMapper:
    """``map``-like callable for scipy DE. Stage 1: the SCREEN_IDX scenarios for every new
    candidate; stage 2: the remaining scenarios for candidates with >= 1 screen success.
    cost = mean scenario cost over all scenarios (stage-2 candidates) or mean screen cost + 5
    (screened out; always ranks below any promoted candidate). Every evaluation is appended to
    ``evaluations.jsonl``; DE is deterministic for a seed, so a resume replays the same
    candidates and serves them from the cache."""

    def __init__(self, pool, jsonl: Path, chunk: int = 8):
        self.pool, self.jsonl, self.chunk = pool, jsonl, int(chunk)
        self.scen = search_scenarios()
        self.cache: dict = {}
        self.best = None
        if jsonl.exists():
            for line in jsonl.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.cache[tuple(rec["x"])] = rec

    def _run(self, xs: list, scen_ids) -> dict:
        tasks = []
        for sid in scen_ids:
            for a in range(0, len(xs), self.chunk):
                tasks.append((self.scen[sid], [list(x) for x in xs[a:a + self.chunk]], sid, a))
        res: dict = {}
        for (sid, a), ms in zip([(t[2], t[3]) for t in tasks],
                                self.pool.imap(eval_task, [(t[0], t[1]) for t in tasks])):
            for j, m in enumerate(ms):
                res[(a + j, sid)] = m if m is not None else _err_metrics("missing")
        return res

    def __call__(self, func, iterable):
        xs = [tuple(float(v) for v in x) for x in iterable]
        todo = [x for x in dict.fromkeys(xs) if x not in self.cache]
        if todo:
            screen = list(SCREEN_IDX)
            active = [i for i in range(len(self.scen)) if i not in SEARCH_SKIP]
            rest = [i for i in active if i not in screen]
            r1 = self._run(todo, screen)
            prom = [i for i in range(len(todo))
                    if sum(bool(r1[(i, s)].get("flip_and_hold")) for s in screen) >= 1]
            r2 = self._run([todo[i] for i in prom], rest) if prom else {}
            with open(self.jsonl, "a") as f:
                for i, x in enumerate(todo):
                    ms = {s: r1[(i, s)] for s in screen}
                    if i in prom:
                        k = prom.index(i)
                        ms.update({s: r2[(k, s)] for s in rest})
                        cost = float(np.mean([ms[s]["cost"] for s in active]))
                        stage = 2
                    else:
                        cost = float(np.mean([ms[s]["cost"] for s in screen])) + 5.0
                        stage = 1
                    n_succ = int(sum(bool(m.get("flip_and_hold")) for m in ms.values()))
                    rec = {"x": list(x), "cost": cost, "stage": stage, "n_success": n_succ,
                           "n_eval": len(ms), "decoded": decode(x),
                           "metrics": {str(s): ms[s] for s in sorted(ms)}}
                    self.cache[x] = rec
                    f.write(json.dumps(rec, default=float) + "\n")
                    f.flush()
        out = []
        for x in xs:
            rec = self.cache[x]
            out.append(rec["cost"])
            if self.best is None or rec["cost"] < self.best["cost"]:
                self.best = rec
        return out


def bound_report(x) -> dict:
    rep = {}
    for n, (lo, hi), v in zip(PARAM_NAMES, BOUNDS, x):
        w = hi - lo
        if v - lo <= 0.01 * w:
            rep[n] = "at_lower"
        elif hi - v <= 0.01 * w:
            rep[n] = "at_upper"
    return rep


def run_search(out_dir: Path, *, workers: int, popsize: int, maxiter: int, seed: int,
               max_hours: float, resume: bool, chunk: int = 8) -> dict:
    import multiprocessing as mp
    from scipy.optimize import differential_evolution
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = out_dir / "evaluations.jsonl"
    if jsonl.exists() and not resume:
        raise SystemExit(f"{jsonl} exists; pass --resume or use a new directory")
    world = json.dumps({"bounds": BOUNDS, "integrality": INTEGRALITY, "x0": X0,
                        "scenarios": search_scenarios(), "screen": SCREEN_IDX,
                        "skip": SEARCH_SKIP,
                        "de_seed": seed, "popsize": popsize, "hold_s": HOLD_S,
                        "config": str(TUNED_V2.relative_to(REPO_ROOT)),
                        "rate_guard": [str(MODELRATE.relative_to(REPO_ROOT)), STAGE]},
                       sort_keys=True)
    wp = out_dir / "world.json"
    if wp.exists() and wp.read_text() != world:
        raise SystemExit(f"{wp} differs from this invocation: refusing to mix cached evaluations")
    wp.write_text(world)
    t0 = _time.time()
    deadline = t0 + max_hours * 3600.0
    gen_log = out_dir / "generations.jsonl"
    with mp.get_context("spawn").Pool(workers) as pool:
        mapper = TwoStageMapper(pool, jsonl, chunk=chunk)
        state = {"gen": 0}

        def cb(*_a, **_k):
            state["gen"] += 1
            b = mapper.best
            with open(gen_log, "a") as f:
                f.write(json.dumps({"gen": state["gen"], "t_s": _time.time() - t0,
                                    "n_cached": len(mapper.cache), "best_cost": b["cost"],
                                    "best_n_success": b["n_success"], "best_stage": b["stage"],
                                    "best_x": b["x"]}) + "\n")
            print(f"gen {state['gen']} t={_time.time() - t0:.0f}s best={b['cost']:.3f} "
                  f"succ={b['n_success']}/{b['n_eval']} n={len(mapper.cache)}", flush=True)
            return _time.time() > deadline

        res = differential_evolution(
            lambda x: 0.0, BOUNDS, integrality=INTEGRALITY, popsize=popsize, maxiter=maxiter,
            seed=seed, init="latinhypercube", x0=X0, updating="deferred", workers=mapper,
            polish=False, tol=0.0, atol=0.0, callback=cb, mutation=(0.5, 1.0),
            recombination=0.8)
    best = mapper.best
    winner = {"x": best["x"], "decoded": best["decoded"], "cost": best["cost"],
              "n_success": best["n_success"], "n_eval": best["n_eval"], "stage": best["stage"],
              "n_evaluated": len(mapper.cache), "generations": state["gen"],
              "wall_s": _time.time() - t0, "de_message": str(res.message),
              "de_seed": seed, "at_bound": bound_report(best["x"])}
    (out_dir / "winner.json").write_text(json.dumps(winner, indent=2, default=float))
    return winner


# --------------------------------------------------------------------------- validation
def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    from scipy.stats import beta
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def _full_job(args: tuple) -> dict:
    """Full end-to-end rollout (NO fork) -- the validation path."""
    scen, decoded, over = args
    rig = g1._rig()
    job = scenario_job(scen, decoded=decoded, hold_s=over.get("hold_s", HOLD_S))
    if over.get("zero_k"):
        job["K"] = [0.0, 0.0, 0.0, 0.0]
    t0 = _time.time()
    r = g1.run_goal1_cascade_sim(
        rig["model"], hanging_angle=rig["hanging_angle"], inverted_angle=rig["inverted_angle"],
        constants=rig["constants"], arm_q=rig["arm_q"], **job)
    r.pop("history", None)
    m = rollout_metrics(r)
    m.update(scenario=scen, wall_s=_time.time() - t0, set=over.get("set"))
    return m


VALID_SETS = {
    # name: (scenario transform, overrides). Pre-registered rules apply to main / delay5 / k0.
    "main": (lambda s: s, {}),
    "delay5": (lambda s: dict(s, delay=5), {}),
    "k0": (lambda s: s, {"zero_k": True, "hold_s": 4.0}),
    "lat2": (lambda s: dict(s, latency_ms=2.0), {}),
    "lat4": (lambda s: dict(s, latency_ms=4.0), {}),
    "lat6": (lambda s: dict(s, latency_ms=6.0), {}),
    "lat8": (lambda s: dict(s, latency_ms=8.0), {}),
    "fric0.3": (lambda s: dict(s, fric=0.3), {}),
    "fric1.0": (lambda s: dict(s, fric=1.0), {}),
}
PASS_RULES = {"main": (">=", 45), "delay5": (">=", 40), "k0": ("<=", 5)}


def summarize_set(ms: list[dict]) -> dict:
    n = len(ms)
    k = sum(bool(m.get("flip_and_hold")) for m in ms)
    lo, hi = clopper_pearson(k, n)
    sw = [m for m in ms if m.get("switched")]

    def mx(key, sub=None):
        vals = []
        for m in ms:
            v = m.get(key)
            if sub is not None:
                v = (v or {}).get(sub)
            if v is not None:
                vals.append(float(v))
        return vals

    def stats(v):
        return None if not v else {"p50": float(np.percentile(v, 50)),
                                   "p95": float(np.percentile(v, 95)), "max": float(max(v)),
                                   "min": float(min(v))}
    out = {
        "n": n, "n_flip_and_hold": k, "ci95": [lo, hi],
        "n_strict_tail_0p05": sum(bool(m.get("strict")) for m in ms),
        "n_switched": len(sw), "n_guard_fired": sum(bool(m.get("guard_fired")) for m in ms),
        "guard_reasons": sorted({str(m.get("guard_reason")) for m in ms if m.get("guard_fired")}),
        "n_fall_abort": sum(m.get("fall_abort_t_s") is not None for m in ms),
        "abs_s_switch": stats(mx("abs_s_switch")),
        "switch_t_s": stats(mx("switch_t_s")),
        "settle_0p05_s": stats(mx("settle_0p05_s")),
        "tail_1s_max_abs_phi": stats(mx("tail_1s_max_abs_phi")),
        "rate_tcp_speed_mps": stats(mx("rate_max", "tcp_speed_mps")),
        "rate_tcp_accel_mps2": stats(mx("rate_max", "tcp_accel_mps2")),
        "rate_qd_hf_rms_radps": stats(mx("rate_max", "qd_hf_rms_radps")),
        "rate_abs_qd_radps": stats(mx("rate_max", "abs_qd_radps")),
        "rate_model_mismatch_m": stats(mx("rate_max", "model_measured_mismatch_m")),
        "y_dev_after_switch_m": stats(mx("y_dev", "after_switch")),
        "z_dev_after_switch_m": stats(mx("z_dev", "after_switch")),
        "y_dev_swingup_m": stats(mx("y_dev", "swingup")),
        "z_dev_swingup_m": stats(mx("z_dev", "swingup")),
        "orient_after_switch_rad": stats(mx("orient", "after_switch")),
        "orient_swingup_rad": stats(mx("orient", "swingup")),
        "min_tip_z_m": stats(mx("min_tip_z_m")),
        "min_moving_point_clearance_m": stats(mx("min_moving_point_clearance_m")),
        "min_body_point_clearance_m": stats(mx("min_body_point_clearance_m")),
        "bump_ratio": stats([m["bump"]["ratio"] for m in ms
                             if (m.get("bump") or {}).get("ratio") is not None]),
        "n_bump_ok": sum(bool((m.get("bump") or {}).get("ok")) for m in ms),
        "switch_hard_bump_nm_max": (np.max([m["torque_step"]["switch_hard_bump_nm"] for m in ms
                                            if (m.get("torque_step") or {}).get(
                                                "switch_hard_bump_nm")], axis=0).tolist()
                                    if any((m.get("torque_step") or {}).get("switch_hard_bump_nm")
                                           for m in ms) else None),
        "max_step_dtau_blend_nm_max": (np.max([m["torque_step"]["max_step_dtau_blend_nm"]
                                               for m in ms if (m.get("torque_step") or {}).get(
                                                   "max_step_dtau_blend_nm")], axis=0).tolist()
                                       if any((m.get("torque_step") or {}).get(
                                           "max_step_dtau_blend_nm") for m in ms) else None),
    }
    return out


def run_validation(winner: dict, out_dir: Path, workers: int, sets=None) -> dict:
    import multiprocessing as mp
    out_dir.mkdir(parents=True, exist_ok=True)
    decoded = winner["decoded"]
    scen = validation_scenarios()
    sets = list(VALID_SETS) if sets is None else list(sets)
    jobs = []
    for name in sets:
        tf, over = VALID_SETS[name]
        for s in scen:
            jobs.append((tf(dict(s)), decoded, dict(over, set=name)))
    t0 = _time.time()
    with mp.get_context("spawn").Pool(workers) as pool:
        res = list(pool.imap(_full_job, jobs, chunksize=1))
    by: dict = {}
    for m in res:
        by.setdefault(m["set"], []).append(m)
    summary = {name: summarize_set(ms) for name, ms in by.items()}
    if "main" in by:
        for fr in (0.3, 1.0):
            sel = [m for m in by["main"] if abs(m["scenario"]["fric"] - fr) < 1e-9]
            summary[f"main|fric{fr}"] = summarize_set(sel)
        for ff in (False, True):
            sel = [m for m in by["main"] if bool(m["scenario"]["ffw"]) == ff]
            summary[f"main|ffw{int(ff)}"] = summarize_set(sel)
    verdict = {}
    for name, (op, thr) in PASS_RULES.items():
        if name in summary:
            k = summary[name]["n_flip_and_hold"]
            verdict[name] = {"rule": f"{op} {thr}/50", "k": k,
                             "pass": bool(k >= thr if op == ">=" else k <= thr)}
    doc = {"winner": winner, "scenarios": scen, "summary": summary, "verdict": verdict,
           "all_pass": bool(verdict and all(v["pass"] for v in verdict.values())
                            and len(verdict) == len(PASS_RULES)),
           "wall_s": _time.time() - t0, "results": res}
    (out_dir / "validation.json").write_text(json.dumps(doc, indent=2, default=float))
    return {"summary": summary, "verdict": verdict, "all_pass": doc["all_pass"]}


# --------------------------------------------------------------------------- config / bundle
CATCH_CONFIG_DEFAULT = REPO_ROOT / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v2_catchsched.yaml"


def write_catchsched_config(out_path: Path, decoded: dict, *, header: str,
                            src: Path = MODELRATE) -> Path:
    """``src`` (tuned_v2 gains + model-rate guards) + a top-level ``catch_schedule:`` section.
    The ``hardware:`` section is REMOVED: the real loops do not read ``catch_schedule`` yet, so
    a real entry point must not be able to load this file as-is (it would silently run the
    swing-up gains through the catch). Verified by re-parsing (``load_catch_schedule``)."""
    import yaml
    d = yaml.safe_load(Path(src).read_text())
    d.pop("hardware", None)
    cs = decoded["catch_schedule"]
    d["catch_schedule"] = {
        "method": cs["method"], "blend_s": float(cs["blend_s"]), "blend_shape": cs["blend_shape"],
        "lambda_diagonal_shaping": bool(cs["lambda_diagonal_shaping"]),
        "gains": {k: float(v) for k, v in cs["gains"].items()},
        "lqr": {"K": [float(v) for v in decoded["K"]], "a_max": float(decoded["lqr_a_max"])},
    }
    # every header line is a YAML comment and the header ends with a newline (a bare CLI string
    # would otherwise swallow the first key into the comment line)
    lines = [ln if ln.startswith("#") else "# " + ln for ln in header.splitlines() if ln.strip()]
    header = "".join(ln + "\n" for ln in lines)
    Path(out_path).write_text(header + yaml.safe_dump(d, sort_keys=False), encoding="utf-8")
    got = load_catch_schedule(out_path)
    assert got["catch_schedule"] == g1.validated_catch_schedule(cs), (got, cs)
    for k, v in cs["gains"].items():
        assert abs(getattr(got["catch_cfg"], k) - float(v)) < 1e-9, k
    assert got["catch_cfg"].lambda_diagonal_shaping is bool(cs["lambda_diagonal_shaping"])
    return Path(out_path)


def load_catch_schedule(path: Path) -> dict:
    """Parse a catchsched YAML through the REAL parser: the swing-up config
    (``CartesianImpedanceConfig.from_controller_yaml_section`` of ``controller:``), the catch
    config (same parser on ``controller:`` with the catch gains / bool overlaid), and the
    validated schedule dict the harness takes."""
    import copy
    import yaml
    from controller_core.x_axis_cartesian_impedance import CartesianImpedanceConfig
    d = yaml.safe_load(Path(path).read_text())
    cs = dict(d["catch_schedule"])
    lqr = cs.pop("lqr", None)
    sched = g1.validated_catch_schedule(cs)
    base = CartesianImpedanceConfig.from_controller_yaml_section(d["controller"])
    cc = copy.deepcopy(d["controller"])
    cc["gains"] = dict(cc["gains"], **sched["gains"])
    if sched["lambda_diagonal_shaping"] is not None:
        cc["lambda_diagonal_shaping"] = sched["lambda_diagonal_shaping"]
    catch = CartesianImpedanceConfig.from_controller_yaml_section(cc)
    return {"catch_schedule": sched, "base_cfg": base, "catch_cfg": catch, "lqr": lqr,
            "raw": d}


def write_params_bundle(out_path: Path, decoded: dict, *, validation: dict, provenance: str) -> dict:
    b = json.loads(BUNDLE.read_text())
    b["lqr"] = {"K": [float(v) for v in decoded["K"]], "a_max": float(decoded["lqr_a_max"]),
                "v_max": float(b["lqr"]["v_max"]), "provenance": provenance}
    b["catch_schedule"] = dict(decoded["catch_schedule"])
    b["lqr_validation_catchsched"] = validation
    b["source"] = (f"{b.get('source', '')} | lqr + catch_schedule by "
                   f"tools/diagnostics/goal1_catchsched_search.py (WP7 arm A, 2026-12-03); "
                   f"everything else copied unchanged from {BUNDLE.name}")
    Path(out_path).write_text(json.dumps(b, indent=2) + "\n", encoding="utf-8")
    return b


# --------------------------------------------------------------------------- CLI
def cmd_smoke(a) -> int:
    scen = search_scenarios()[a.scenario]
    xs = [X0] + [list(np.asarray(X0) * 0 + np.array([lo + (hi - lo) * f for lo, hi in BOUNDS]))
                 for f in (0.3, 0.7)][: max(a.n_cand - 1, 0)]
    t0 = _time.time()
    ms = eval_task((scen, xs))
    print(json.dumps({"scenario": scen, "wall_s": _time.time() - t0,
                      "results": [{k: m.get(k) for k in ("flip_and_hold", "cost", "guard_reason",
                                                         "switch_t_s", "abs_s_switch", "hold_s",
                                                         "tail_1s_max_abs_phi", "bump", "wall_s",
                                                         "error")} for m in ms]},
                     indent=1, default=float))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s0 = sub.add_parser("smoke")
    s0.add_argument("--scenario", type=int, default=0)
    s0.add_argument("--n-cand", type=int, default=2)
    s1 = sub.add_parser("search")
    s1.add_argument("--out", type=Path, required=True)
    s1.add_argument("--workers", type=int, default=8)
    s1.add_argument("--popsize", type=int, default=5)
    s1.add_argument("--maxiter", type=int, default=40)
    s1.add_argument("--seed", type=int, default=0, help="DE seed (one island per seed)")
    s1.add_argument("--chunk", type=int, default=8)
    s1.add_argument("--max-hours", type=float, default=6.0)
    s1.add_argument("--resume", action="store_true")
    s2 = sub.add_parser("validate")
    s2.add_argument("--winner", type=Path, required=True)
    s2.add_argument("--out", type=Path, required=True)
    s2.add_argument("--workers", type=int, default=8)
    s2.add_argument("--sets", nargs="+", default=None, choices=sorted(VALID_SETS))
    s3 = sub.add_parser("write-config")
    s3.add_argument("--winner", type=Path, required=True)
    s3.add_argument("--out", type=Path, required=True)
    s3.add_argument("--header", default="")
    from simulation.real_arm_noise import add_noise_arguments, noise_spec_from_args
    for sp in (s0, s1, s2):
        add_noise_arguments(sp)
    a = p.parse_args(argv)
    set_noise_spec(noise_spec_from_args(a, default_seed=0) if hasattr(a, "noise_level") else None)
    if a.cmd == "smoke":
        return cmd_smoke(a)
    if a.cmd == "search":
        w = run_search(a.out, workers=a.workers, popsize=a.popsize, maxiter=a.maxiter,
                       seed=a.seed, max_hours=a.max_hours, resume=a.resume, chunk=a.chunk)
        print(json.dumps(w, indent=2, default=float))
        return 0
    if a.cmd == "validate":
        w = json.loads(Path(a.winner).read_text())
        s = run_validation(w, a.out, a.workers, a.sets)
        print(json.dumps({"verdict": s["verdict"], "all_pass": s["all_pass"],
                          "summary": {k: {kk: v[kk] for kk in ("n", "n_flip_and_hold", "ci95")}
                                      for k, v in s["summary"].items()}}, indent=1))
        return 0
    if a.cmd == "write-config":
        w = json.loads(Path(a.winner).read_text())
        write_catchsched_config(a.out, w["decoded"], header=a.header)
        print(f"wrote {a.out}")
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
