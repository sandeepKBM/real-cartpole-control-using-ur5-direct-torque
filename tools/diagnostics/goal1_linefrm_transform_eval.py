#!/usr/bin/env python3
"""Goal 1 cart-pole: base X (original params) vs line frame + transform, SAME worlds, SAME seeds. SIM ONLY.

User ruling 2026-12-08 ("Transform + sim check", docs/status/decisions.md): the high-level law keeps its
fitted parameters and is mapped onto line X by ``controller_core/cartpole/line_transform.LineFrameLaw``
(k = c_X / c_L measured from the model at the start pose). The real stage keeps refusing the line frame
until THIS comparison passes (a separate decision lifts it).

Arms (identical worlds: same noise episode, encoder latency, rod scale, seed):
  * ``base``: config/ur5e_real_pendulum_goal1_osc_tuned_v3n.yaml, drive along base X, params v3n.
  * ``line``: config/ur5e_real_pendulum_goal1_osc_tuned_v3n_linefrm.yaml (same file + controller.line_frame),
              drive along line X, the SAME params through the transform.
Worlds / noise: ``tools/diagnostics/goal1_noisy_search.noisy_worlds`` (the measured real-arm noise model,
delay / wrist gain / friction scale drawn per world), identical to the v3n validation machinery.
Rollout: ``pendulum_goal1_cascade_sim.run_goal1_cascade_sim`` with the PRODUCTION rate guards running in the
loop (hard) for BOTH arms, the r3_flip_hold envelope, a fall abort at 0.7 rad.

Per episode (one JSONL line, atomic write, resumable): flip / catch / hold success, time upright, max |line
travel|, max |sideways|, guard trips (types), min tip z.
  flip  = the cascade reached the LQR switch gate.
  catch = flip and the pendulum never left |phi| <= 0.7 rad (the real fall limit) after the switch.
  hold  = flip_and_hold (held ``--hold-s`` seconds, bounded, converged) with no guard trip and the tip above
          the stage's min_tip_z_m.

Usage:
  python tools/diagnostics/goal1_linefrm_transform_eval.py run --out-dir DIR --n 100 [--shard I/N] [--workers W]
  python tools/diagnostics/goal1_linefrm_transform_eval.py summarize --out-dir DIR
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.diagnostics import goal1_noisy_search as gns  # noqa: E402
from tools.diagnostics import goal1_osc_gain_search as gos  # noqa: E402

ARMS = ("base", "line")
BASE_CONFIG = gns.V3N_CONFIG
LINE_CONFIG = REPO / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v3n_linefrm.yaml"
BUNDLE = gns.V3N_BUNDLE
RATE_STAGE = "r3_flip_hold"
FALL_PHI_RAD = gos.FALL_PHI_RAD            # 0.7
DEFAULT_BASE_SEED = 74000                  # disjoint from the v3n validation suites (70000..73000) and the search
DEFAULT_WORLD_KIND = "real"                # realistic noise, delay drawn by the noise episode (V1 composition)
CYLINDER_HALF_LENGTH_M = 0.40

PREREG = (
    "PRE-REGISTERED PASS RULE (user ruling 2026-12-08, fixed before any run):\n"
    "  (1) line-frame hold (flip&hold) success is not lower than base X beyond the CI overlap, i.e. the\n"
    "      exact 95% Clopper-Pearson intervals overlap (line_hi >= base_lo) or line k/n >= base k/n;\n"
    "  (2) no NEW guard type: every guard type tripped in the line arm also trips in the base arm;\n"
    "  (3) max line travel (max over line episodes) <= 0.40 m, the X-line cylinder half length."
)


# --------------------------------------------------------------------------------------------- pure helpers
def classify_guard(reason) -> str | None:
    """Guard class of a trip reason text (None = no trip). Same classes as goal1_noisy_search.failure_reason."""
    if not reason:
        return None
    t = str(reason).lower()
    if "mismatch" in t:
        return "mismatch"
    if "oscillation" in t:
        return "oscillation"
    if "workspace" in t or "volume" in t or "cylinder" in t or "plane" in t:
        return "workspace"
    if "qd" in t or "joint speed" in t or "joint velocity" in t:
        return "qd_gt_3"
    if "rate_guard" in t or "accel" in t or "speed" in t:
        return "tcp_rate"
    if "orientation" in t:
        return "orientation"
    return "other"


def episode_record(arm: str, idx: int, world: dict, r: dict, *, hold_s: float, duration_s: float,
                   min_tip_z_limit, wall_s: float) -> dict:
    """Flatten one ``run_goal1_cascade_sim`` result into the per-episode record."""
    env = r["envelope"]
    min_tip = r.get("min_tip_z_m")
    guards = []
    g = classify_guard(r.get("guard_reason")) if r.get("guard_fired") else None
    if g:
        guards.append(g)
    tip_trip = bool(min_tip is not None and min_tip_limit_violated(min_tip, min_tip_z_limit))
    if tip_trip:
        guards.append("tip_floor")
    flip = bool(r["switched"])
    catch = bool(flip and float(r["max_abs_phi_after_switch_rad"]) <= FALL_PHI_RAD)
    hold = bool(r["flip_and_hold"] and not guards)
    rec = {
        "arm": arm, "idx": int(idx), "wid": world["wid"], "seed": int(world["seed"]),
        "flip": flip, "catch": catch, "hold": hold,
        "time_upright_s": float(r["hold_duration_s"]) if flip else 0.0,
        "max_abs_line_travel_m": float(env["max_abs_x_dev_m"]),
        "max_abs_sideways_m": float(env["max_abs_y_dev_m"]),
        "max_abs_z_m": float(env["max_abs_z_dev_m"]),
        "guards": guards, "guard_reason": r.get("guard_reason"), "guard_t_s": r.get("guard_t_s"),
        "min_tip_z_m": None if min_tip is None else float(min_tip),
        "switch": r.get("switch"), "final_abs_phi_rad": float(r["final_abs_phi_rad"]),
        "hold_s": float(hold_s), "duration_s": float(duration_s), "wall_s": float(wall_s),
        "world": world,
    }
    if "line_frame" in r:
        rec["line_transform"] = r["line_frame"]["transform"]   # the k USED (identified record or static)
    return rec


def min_tip_limit_violated(min_tip: float, limit) -> bool:
    return limit is not None and float(min_tip) < float(limit)


def quantiles(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0, "p50": None, "p95": None, "max": None}
    s = sorted(float(v) for v in vals)
    n = len(s)

    def q(p):   # linear interpolation, numpy 'linear'
        pos = p * (n - 1)
        lo = int(math.floor(pos))
        hi = min(lo + 1, n - 1)
        return s[lo] + (s[hi] - s[lo]) * (pos - lo)

    return {"n": n, "p50": q(0.50), "p95": q(0.95), "max": s[-1]}


def summarize_arm(recs: list[dict]) -> dict:
    n = len(recs)
    out: dict = {"n": n}
    for key in ("flip", "catch", "hold"):
        k = sum(bool(r[key]) for r in recs)
        lo, hi = gos.clopper_pearson(k, n)
        out[key] = {"k": k, "n": n, "rate": (k / n if n else None), "ci95": [lo, hi]}
    out["time_upright_s"] = quantiles([r["time_upright_s"] for r in recs])
    out["travel_m"] = quantiles([r["max_abs_line_travel_m"] for r in recs])
    out["sideways_m"] = quantiles([r["max_abs_sideways_m"] for r in recs])
    guards: dict[str, int] = {}
    for r in recs:
        for g in r["guards"]:
            guards[g] = guards.get(g, 0) + 1
    out["guard_trips"] = dict(sorted(guards.items()))
    tips = [r["min_tip_z_m"] for r in recs if r["min_tip_z_m"] is not None]
    out["min_tip_z_m"] = min(tips) if tips else None
    return out


def evaluate_pass_rule(base: dict, line: dict, *, cyl_half_m: float = CYLINDER_HALF_LENGTH_M) -> dict:
    b, l = base["hold"], line["hold"]
    c1 = bool(l["k"] / max(l["n"], 1) >= b["k"] / max(b["n"], 1) or l["ci95"][1] >= b["ci95"][0])
    new_guards = sorted(set(line["guard_trips"]) - set(base["guard_trips"]))
    c2 = not new_guards
    max_travel = line["travel_m"]["max"]
    c3 = bool(max_travel is not None and max_travel <= cyl_half_m)
    return {"success_not_lower": c1, "no_new_guard_type": c2, "new_guard_types": new_guards,
            "travel_within_cylinder": c3, "line_max_travel_m": max_travel,
            "overall_pass": bool(c1 and c2 and c3)}


def format_summary(summ: dict) -> str:
    lines = [f"Goal 1 line-frame transform eval  (episodes per arm: base {summ['base']['n']}, line {summ['line']['n']})", ""]
    for arm in ARMS:
        a = summ[arm]
        lines.append(f"[{arm}]")
        for key in ("flip", "catch", "hold"):
            s = a[key]
            lines.append(f"  {key:5s} {s['k']}/{s['n']} = {s['rate']:.3f}  CP95 [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}]"
                         if s["n"] else f"  {key:5s} no episodes")
        for nm in ("travel_m", "sideways_m", "time_upright_s"):
            q = a[nm]
            if q["n"]:
                lines.append(f"  {nm:15s} p50 {q['p50']:.4f}  p95 {q['p95']:.4f}  max {q['max']:.4f}")
        lines.append(f"  guard trips: {a['guard_trips'] or 'none'}   min tip z: {a['min_tip_z_m']}")
        lines.append("")
    lines.append(PREREG)
    pr = summ["pass_rule"]
    lines += ["", f"  (1) success not lower beyond CI overlap : {'PASS' if pr['success_not_lower'] else 'FAIL'}",
              f"  (2) no new guard type                    : {'PASS' if pr['no_new_guard_type'] else 'FAIL'}"
              + (f" (new: {pr['new_guard_types']})" if pr['new_guard_types'] else ""),
              f"  (3) max line travel <= {CYLINDER_HALF_LENGTH_M} m           : {'PASS' if pr['travel_within_cylinder'] else 'FAIL'}"
              f" (max {pr['line_max_travel_m']})",
              f"  OVERALL: {'PASS' if pr['overall_pass'] else 'FAIL'}"]
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------- IO
def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def episode_path(out_dir: Path, arm: str, idx: int, wid: str) -> Path:
    return Path(out_dir) / "episodes" / arm / f"{idx:05d}_{wid}.jsonl"


def load_records(out_dir: Path) -> dict[str, list[dict]]:
    res: dict[str, list[dict]] = {a: [] for a in ARMS}
    for arm in ARMS:
        for p in sorted((Path(out_dir) / "episodes" / arm).glob("*.jsonl")):
            for line in p.read_text().splitlines():
                if line.strip():
                    res[arm].append(json.loads(line))
    return res


def summarize_dir(out_dir: Path) -> dict:
    recs = load_records(out_dir)
    # only compare episodes present in BOTH arms (identical world set)
    common = {r["wid"] for r in recs["base"]} & {r["wid"] for r in recs["line"]}
    sub = {a: [r for r in recs[a] if r["wid"] in common] for a in ARMS}
    summ = {a: summarize_arm(sub[a]) for a in ARMS}
    summ["pass_rule"] = evaluate_pass_rule(summ["base"], summ["line"])
    summ["n_common_worlds"] = len(common)
    summ["n_unpaired"] = {a: len(recs[a]) - len(sub[a]) for a in ARMS}
    transforms = [r["line_transform"] for r in recs["line"] if "line_transform" in r]
    summ["line_transform_k"] = quantiles([t["k"] for t in transforms])
    atomic_write_text(Path(out_dir) / "summary.json", json.dumps(summ, indent=1, default=float))
    atomic_write_text(Path(out_dir) / "summary.txt", format_summary(summ) + "\n")
    return summ


# --------------------------------------------------------------------------------------------- rollout
def _params() -> dict:
    gos.BUNDLE = BUNDLE      # constants / estimator / switch / v_max come from the v3n bundle
    return json.loads(BUNDLE.read_text())


def run_episode(arm: str, idx: int, world: dict, *, duration_s: float, hold_s: float,
                line_k: str = "identified") -> dict:
    """One rollout of ``arm`` in ``world`` (no file IO). SIM ONLY."""
    from tools.diagnostics import pendulum_goal1_cascade_sim as g1sim

    b = _params()
    rig = gos._catch_rig()
    cc = {k: float(b["constants"][k]) for k in ("omega", "i_pivot", "mgr", "e_top")}
    swingup = {k: float(v) for k, v in b["swingup"].items() if isinstance(v, (int, float))}
    _, env = gos.stage_move_limits(BASE_CONFIG, RATE_STAGE)
    t0 = time.time()
    r = g1sim.run_goal1_cascade_sim(
        rig["model"], frictionloss_scale=world["fs"], rod_scale=world["rod_scale"], mode="flip_hold",
        swingup=swingup, K=list(b["lqr"]["K"]), lqr_a_max=float(b["lqr"]["a_max"]),
        hanging_angle=rig["hanging_angle"], inverted_angle=rig["inverted_angle"], constants=rig["constants"],
        config_path=LINE_CONFIG if arm == "line" else BASE_CONFIG, arm_q=rig["arm_q"],
        duration_s=float(duration_s), hold_s=float(hold_s), s_switch=float(b["switch"]["s_switch"]),
        phi_switch_max_rad=float(b["switch"]["phi_switch_max_rad"]), v_max=float(b["lqr"]["v_max"]),
        encoder=gos._encoder(world["latency_ms"]), seed=int(world["seed"]),
        actuation_delay_steps=int(world["delay"]), guard_profile="workspace", cascade_constants=cc,
        noise=world["noise"], rate_guard={"config": BASE_CONFIG, "stage": RATE_STAGE, "hard": True},
        fall_abort_rad=FALL_PHI_RAD, line_frame=(arm == "line"),
        line_transform=None if line_k == "identified" else "static")
    r.pop("history", None)
    return episode_record(arm, idx, world, r, hold_s=hold_s, duration_s=duration_s,
                          min_tip_z_limit=env.min_tip_z_m, wall_s=time.time() - t0)


def _task(task: dict) -> str:
    p = Path(task["path"])
    if p.exists():
        return "skip"
    rec = run_episode(task["arm"], task["idx"], task["world"], duration_s=task["duration_s"], hold_s=task["hold_s"],
                      line_k=task.get("line_k", "identified"))
    atomic_write_text(p, json.dumps(rec, default=float) + "\n")
    return "done"


def build_tasks(args) -> list[dict]:
    worlds = gns.noisy_worlds(int(args.n), int(args.base_seed), args.world_kind, "g1l_")
    si, sn = (int(v) for v in args.shard.split("/"))
    tasks = []
    j = 0
    for idx, w in enumerate(worlds):
        for arm in ARMS:           # both arms of a world are adjacent; sharding is by task index
            if j % sn == si:
                tasks.append({"arm": arm, "idx": idx, "world": w, "duration_s": float(args.duration_s),
                              "hold_s": float(args.hold_s), "line_k": args.line_k,
                              "path": str(episode_path(args.out_dir, arm, idx, w["wid"]))})
            j += 1
    return tasks


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True,
                              timeout=10).stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def cmd_run(args) -> int:
    out_dir = Path(args.out_dir)
    si, sn = (int(v) for v in args.shard.split("/"))
    if not (0 <= si < sn):
        raise SystemExit(f"--shard must be I/N with 0 <= I < N; got {args.shard}")
    tasks = build_tasks(args)
    atomic_write_text(out_dir / f"manifest_shard{si}of{sn}.json", json.dumps({
        "script": str(Path(__file__).relative_to(REPO)), "git_commit": _git_commit(), "argv": sys.argv,
        "n_per_arm": args.n, "base_seed": args.base_seed, "world_kind": args.world_kind,
        "duration_s": args.duration_s, "hold_s": args.hold_s, "line_k": args.line_k, "configs": {"base": str(BASE_CONFIG), "line": str(LINE_CONFIG)},
        "params_bundle": str(BUNDLE), "pass_rule": PREREG, "n_tasks_this_shard": len(tasks),
        "started": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
    print(f"{len(tasks)} tasks in shard {args.shard} ({sum(Path(t['path']).exists() for t in tasks)} already done)", flush=True)
    if args.workers <= 1:
        for t in tasks:
            st = _task(t)
            print(f"{st} {t['arm']} {t['world']['wid']}", flush=True)
    else:
        import concurrent.futures as cf
        with cf.ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
            futs = {ex.submit(_task, t): t for t in tasks}
            for f in cf.as_completed(futs):
                t = futs[f]
                print(f"{f.result()} {t['arm']} {t['world']['wid']}", flush=True)
    if sn == 1:
        print(format_summary(summarize_dir(out_dir)))
    return 0


def cmd_summarize(args) -> int:
    print(format_summary(summarize_dir(Path(args.out_dir))))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run (or resume) episodes of both arms")
    r.add_argument("--out-dir", type=Path, required=True)
    r.add_argument("--n", type=int, default=100, help="episodes (worlds) per arm")
    r.add_argument("--base-seed", type=int, default=DEFAULT_BASE_SEED)
    r.add_argument("--world-kind", choices=sorted(gns.WORLD_KINDS), default=DEFAULT_WORLD_KIND)
    r.add_argument("--duration-s", type=float, default=30.0, help="rollout cap (swing-up + hold)")
    r.add_argument("--hold-s", type=float, default=10.0, help="LQR hold required after the switch")
    r.add_argument("--line-k", choices=("identified", "static"), default="identified",
                   help="line arm: closed-loop IDENTIFIED k at the start pose (default, same method as the real "
                   "stage) or the static pure-translation c_X/c_L (comparison only)")
    r.add_argument("--shard", default="0/1", help="I/N: run task j with j %% N == I (both arms of a world are adjacent)")
    r.add_argument("--workers", type=int, default=1)
    r.set_defaults(func=cmd_run)
    s = sub.add_parser("summarize", help="aggregate the episodes under --out-dir (paired worlds only)")
    s.add_argument("--out-dir", type=Path, required=True)
    s.set_defaults(func=cmd_summarize)
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    return int(a.func(a))


if __name__ == "__main__":
    raise SystemExit(main())
