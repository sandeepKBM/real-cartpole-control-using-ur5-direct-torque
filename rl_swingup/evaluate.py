"""Evaluation CLI: score actors on the gain search's pre-registered worlds with its pass rules.

Actors (``--actors``, any number, scored on IDENTICAL worlds):
  law_harness        the energy law at 500 Hz through the gain search's own ``run_world``
  law_iface          the energy law through the env interface (decimation d, zero-order hold)
  stage1:<ckpt.pt>   a stage-1 policy        ppo:<model.zip>   a stage-2 policy
  off:<ckpt.pt>      an off-policy actor from ``rl_swingup.offpolicy`` (residual / rlpd / ibrl composition
                     included), deterministic; IBRL's selector runs on the env's privileged obs if asymmetric
Suites: V1 / V2 / V3 (gain search ``validation_suites``: 50 worlds, delay 3 / delay 5 / K=0
counterfactual, hold 4 s) and CAL30 (decimation-calibration set, pre-registered seeds 400000..).
Scoring = ``Goal1SwingupEnv.official_score`` = the gain search ``run_world`` success (harness
flip-and-hold AND no post-hoc CartesianMoveMonitor replay trip AND no tip-floor trip); the K=0
suite counts the harness flip-and-hold, as ``cmd_catch_validate``. Pass rules: V1 >= 45/50,
V2 >= 40/50, V3 <= 5/50.

Example::

    python -m rl_swingup.evaluate --actors law_harness law_iface stage1:out/stage1/policy.pt \
        --suites V1 V2 V3 --workers 40 --decimation 5 --out outputs/rl_swingup/eval_stage1
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from rl_swingup import worlds as W
from rl_swingup.rollout import run_tasks

SUITES = {"V1": "V1_delay3_latU2_8", "V2": "V2_delay5_latU2_8", "V3": "V3_K0_delay3_hold4"}
NOISY_SUITES = {"NV1": "V1", "NV2": "V2", "NV3": "V3"}   # noisy search: realistic / worst d5 / K=0 realistic
CAL_BASE, CAL_N = 400_000, 30
PILOT_BASE = 600_000
FRESH_BASE = 610_000   # N50B: the method comparison's one-look validation set (never used before the look)


def suite_worlds(name: str, n: int) -> list[dict]:
    if name == "CAL30":
        return W.gs_module().random_worlds(CAL_N, CAL_BASE, delay=3, prefix="d")
    if name == "N50":   # noise-pilot set: delay 0 so the noise model supplies the actuation delay
        return W.gs_module().random_worlds(n, PILOT_BASE, delay=0, prefix="n")
    if name == "N50B":   # same construction as N50 on fresh seeds
        return W.gs_module().random_worlds(n, FRESH_BASE, delay=0, prefix="m")
    if name in NOISY_SUITES:   # the noisy gain search's own validation worlds (world["noise"] carried verbatim)
        return W.noisy_validation_worlds(NOISY_SUITES[name], n)
    return W.validation_worlds(SUITES[name], n)


def suite_settings(name: str) -> dict:
    if name in NOISY_SUITES:
        return W.suite_run_settings("V3" if NOISY_SUITES[name] == "V3" else "V1")
    if name in ("CAL30", "N50", "N50B"):
        return W.suite_run_settings("V1")
    return W.suite_run_settings(SUITES[name])


def env_kwargs_for(a, st: dict) -> dict:
    kw = {"params": a.params, "decimation": a.decimation, "history_k": a.history_k,
          "hold_s": st["hold_s"], "duration_s": st["duration_s"], "k_override": st["k_override"],
          "online_rate_guard": bool(a.online_guard), "online_tip_guard": bool(a.online_guard), "record_series": True,
          "action_scale": a.action_scale if a.action_scale in (None, "kick_peak") else float(a.action_scale),
          "cfg_dir": str(a.cfg_dir)}
    if a.noise_spec:
        kw["noise"] = json.loads(a.noise_spec)
    from rl_swingup import stage2
    ff = stage2.force_ff_from(a)
    if ff is not None:
        kw["force_ff"] = ff
    if getattr(a, "gravity_ff_model", None) is not None:
        kw["gravity_feedforward_model"] = a.gravity_ff_model
    dist = stage2.disturbance_from(a)   # evaluation: no curriculum, active in every episode
    if dist is not None:
        kw["disturbance"] = dist
    if any(str(lb).startswith("off:") for lb in a.actors):
        kw["privileged_obs"] = True   # only fills info["priv_obs"] (IBRL + asym critic selector); obs / dynamics unchanged
    return kw


def actor_spec(label: str) -> dict:
    if label in ("law_iface", "expert"):
        return {"kind": "expert"}
    if label.startswith("stage1:"):
        return {"kind": "stage1", "path": label.split(":", 1)[1]}
    if label.startswith("ppo:"):
        return {"kind": "ppo", "path": label.split(":", 1)[1]}
    if label.startswith("off:"):
        return {"kind": "off", "path": label.split(":", 1)[1]}
    raise ValueError(f"unknown actor {label!r}")


def build_tasks(a, suites: list[str]) -> tuple[list[dict], list[tuple]]:
    tasks, index = [], []
    for su in suites:
        st = suite_settings(su)
        ws = suite_worlds(su, a.n)
        for label in a.actors:
            for w in ws:
                if label == "law_harness":
                    t = {"kind": "harness", "world": w, "params": a.params, "hold_s": st["hold_s"],
                         "duration_s": st["duration_s"], "k_override": st["k_override"],
                         "cfg_dir": str(a.cfg_dir)}
                else:
                    t = {"kind": "episode", "env": env_kwargs_for(a, st), "seed": w["seed"], "world": w,
                         "actor": actor_spec(label)}
                    if label == "law_iface" and a.probe:
                        t["probe"] = actor_spec(a.probe)
                t["tag"] = f"{su}|{label}"
                tasks.append(t)
                index.append((su, label, w["wid"]))
    return tasks, index


def summarize(recs: list[dict], suite: str) -> dict:
    gs = W.gs_module()
    ok = [r for r in recs if "error" not in r]
    k0 = suite.startswith("V3") or suite == "NV3"
    succ = [bool(r["flip_and_hold"] if k0 else r["success"]) for r in recs]
    k, n = int(sum(succ)), len(recs)
    lo, hi = gs.clopper_pearson(k, n)
    s_true = [abs(r["switch"]["s_true"]) for r in ok if r.get("switch")]
    se = sum(r["sq_err_sum"] for r in ok)
    nn = sum(r["n_swing_steps"] for r in ok)
    sp = sum(r.get("sq_err_probe_sum", 0.0) for r in ok)
    npn = sum(r.get("n_probe_steps", 0) for r in ok)
    out = {"n": n, "k_success": k, "ci95": [lo, hi], "n_switched": sum(bool(r.get("switch")) for r in ok),
           "n_rate_trip": sum(r.get("rate_trip") is not None for r in ok),
           "n_tip_trip": sum(r.get("tip_trip") is not None for r in ok),
           "n_guard": sum(bool(r.get("guard")) for r in ok), "n_error": n - len(ok),
           "abs_s_switch": None if not s_true else {"p50": float(np.median(s_true)),
                                                   "p95": float(np.percentile(s_true, 95)),
                                                   "max": float(max(s_true)), "n": len(s_true)},
           "action_rmse_on_own_states": float(np.sqrt(se / nn)) if nn else None,
           "action_rmse_probe_on_law_states": float(np.sqrt(sp / npn)) if npn else None,
           "success_by_world": succ}
    rules = W.pass_rules()
    if suite in NOISY_SUITES:
        op, thr = W.noisy_pass_rules()[NOISY_SUITES[suite]]
        out["rule"] = f"{op} {thr}/{n}"
        out["pass"] = bool(k >= thr) if op == ">=" else bool(k <= thr)
    elif suite in SUITES.values() or suite in SUITES:
        full = SUITES.get(suite, suite)
        if full in rules:
            op, thr = rules[full]
            out["rule"] = f"{op} {thr}/{n}"
            out["pass"] = bool(k >= thr) if op == ">=" else bool(k <= thr)
    return out


def paired(a_succ: list[bool], b_succ: list[bool]) -> dict:
    a, b = np.asarray(a_succ), np.asarray(b_succ)
    return {"both": int((a & b).sum()), "only_first": int((a & ~b).sum()),
            "only_second": int((~a & b).sum()), "neither": int((~a & ~b).sum())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--actors", nargs="+", required=True)
    ap.add_argument("--suites", nargs="+", default=["V1"], choices=list(SUITES) + list(NOISY_SUITES) + ["CAL30", "N50", "N50B"])
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--params", default=None, help="parameter set (default cand_s2_g17)")
    ap.add_argument("--decimation", type=int, default=5)
    ap.add_argument("--history-k", type=int, default=8)
    ap.add_argument("--action-scale", default="kick_peak", help="kick_peak (default, calibrated) | None (= a_max) | float")
    ap.add_argument("--online-guard", action="store_true", help="also END episodes on the online SimRateGuard / tip guard "
                    "(sees the NOISY state, as training does); default: gain-search post-hoc replay on the true series")
    ap.add_argument("--probe", default=None, help="actor evaluated on law_iface's states (RMSE)")
    ap.add_argument("--gravity-ff-model", default=None, choices=["live", "nominal"],
                    help="arm gravity feedforward: live (default) = true plant payload; nominal = unperturbed rod "
                         "(rod_scale worlds become a real mass mismatch)")
    ap.add_argument("--noise-spec", default=None, help="JSON real-arm noise spec (stage 2); default clean")
    ap.add_argument("--cfg-dir", default=str(W.default_cfg_dir()))
    from rl_swingup.stage2 import add_ff_disturb_args
    add_ff_disturb_args(ap)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.action_scale in ("None", "none"):
        a.action_scale = None
    if "law_harness" in a.actors and (a.ff != "world" or a.disturb not in ("off", "none", "")):
        print("WARNING: --ff / --disturb act on env-interface actors only; law_harness (gain search run_world) ignores them, "
              "so it is NOT paired with the others under these flags", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks, index = build_tasks(a, a.suites)
    print(f"{len(tasks)} rollouts, {a.workers} workers", flush=True)
    t0 = time.time()
    recs = run_tasks(tasks, a.workers, label="eval")
    report = {"args": vars(a), "wall_s": time.time() - t0, "suites": {}, "paired": {}}
    by = {}
    for (su, label, wid), r in zip(index, recs):
        by.setdefault((su, label), []).append(r)
    for (su, label), rs in by.items():
        s = summarize(rs, su)
        report["suites"].setdefault(su, {})[label] = s
        print(f"{su} {label}: {s['k_success']}/{s['n']} CI95 [{s['ci95'][0]:.3f},{s['ci95'][1]:.3f}] "
              f"rate_trips {s['n_rate_trip']} guards {s['n_guard']} |s|sw {s['abs_s_switch']} "
              f"rmse_own {s['action_rmse_on_own_states']} rmse_probe {s['action_rmse_probe_on_law_states']} "
              f"{s.get('rule', '')} {'PASS' if s.get('pass') else ('FAIL' if 'pass' in s else '')}", flush=True)
        (out / f"{su}__{label.replace(':', '_').replace('/', '_')}.jsonl").write_text(
            "\n".join(json.dumps(r, default=float) for r in rs) + "\n")
    for su, d in report["suites"].items():
        labels = list(d)
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                report["paired"][f"{su}: {labels[i]} vs {labels[j]}"] = paired(
                    d[labels[i]]["success_by_world"], d[labels[j]]["success_by_world"])
    (out / "report.json").write_text(json.dumps(report, indent=1, default=float))
    print(json.dumps(report["paired"], indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
