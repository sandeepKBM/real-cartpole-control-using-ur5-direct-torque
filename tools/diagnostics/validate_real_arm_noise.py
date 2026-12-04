#!/usr/bin/env python3
"""Sim-vs-real validation of the real-arm noise model (simulation/real_arm_noise.py).

Subcommands (all sim-only; the real logs are read from disk, nothing connects to hardware):

  still    (a) Goal 1 pose, nothing commanded: observed q std per joint vs the real still capture,
           qd exactly 0, model-TCP speed / accel / vibration hf-RMS 0, stale fraction vs the drawn p.
  transport  (b)/(c) one real-style +5 cm / 3 s min-jerk transport through the rollout engine
           (tools/ur5e_mujoco_torque_experiments.py) with a given config + noise settings; the SAME analysers
           that fitted the real data (tools/analysis/fit_real_noise_model.py: guard_series, production
           CartesianMoveMonitor replay, envelope_growth) are run on the OBSERVED sim trace.
  delay-margin  (d) largest actuation delay (steps) with no instability, with / without the wrist gain.

Every number printed is MEASURED-sim (this script's output) unless it is labelled with the real run it is
compared to.

PRE-REGISTERED hypotheses and refutations (written 2026-12-04 BEFORE any run of this script):
 (a) H: observed q std per joint is within +-30 % of the real still capture, qd is exactly 0, model-TCP speed /
     accel / vibration hf-RMS are exactly 0, and the observed stale fraction is the drawn p (within 3 binomial
     sigma over a long run). REFUTED by: any joint ratio outside [0.7, 1.3]; any nonzero qd / speed / accel / hf.
 (b) H: base gains + noise realistic + delay 3 is stable (no growing 25-50 Hz mode) and the guard quantities
     (model speed, accel gap5, |qd|, qd hf-RMS) have p99.9 within a factor 2 of the real tq_p05 run.
     REFUTED by: a growing oscillation or any guard trip; any p99.9 outside [0.5x, 2x] of real.
 (c) H: tuned_v1 + noise realistic (delay 3-4, wrist gain = the measured 0.43-0.49) shows an oscillation at
     30-37 Hz growing at sigma 8-21 /s from ~0.5 s and trips the vibration guard at 0.91-0.97 s (real).
     REFUTED by: stable run; frequency outside 25-45 Hz; trip time outside 0.7-1.3 s. Contrast: noise off +
     delay 0 is stable (REFUTED by any growing oscillation).
 (d) H (loop model of the fit): tuned_v2 with gain 1 is stable through delay 5 and unstable at 6; with gain 0.5
     stable through 6. REFUTED by a margin that differs by >= 2 steps.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import glob
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

REAL_REPO = Path(os.environ.get("REAL_CARTPOLE_ROOT", "/common/users/ss5772/real_Cartpole"))
GOAL1_Q = [-2.3688, -2.1801, -1.8838, -0.7962, -1.5707963267948966, 0.0206]
MODELRATE = REPO / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v2_modelrate.yaml"
CFG = {
    "base": REPO / "config" / "ur5e_real_pendulum_goal1_osc.yaml",
    "tuned_v1": REPO / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v1.yaml",
    "tuned_v2": REPO / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v2.yaml",
}
PY = sys.executable
STAGES = ["r1_shadow", "r2_damp", "r3_catch", "r3_flip_hold"]


def _real(path: str) -> Path:
    for root in (REPO, REAL_REPO):
        if (root / path).exists():
            return root / path
    raise FileNotFoundError(path)


def _fit():
    from tools.analysis import fit_real_noise_model as fit
    return fit


def _rotvec(q):
    from tools.diagnostics.pendulum_goal1_cascade_sim import _rotvec_from_quat_wxyz
    return _rotvec_from_quat_wxyz(q)


def _dyn():
    from hardware.local_dynamics import LocalMujocoDynamics
    return LocalMujocoDynamics()


def _stage_limits():
    from hardware.pendulum_osc_transport import load_pendulum_osc_config
    cfg = load_pendulum_osc_config(MODELRATE)
    return {st: cfg.envelope_for(st).move_limits for st in STAGES}


def guard_summary(rows, dyn) -> dict:
    fit = _fit()
    kin = fit._kin(rows, dyn)
    ser = fit.guard_series(rows, kin)
    out = {k: {"p99.9": float(np.percentile(v, 99.9)), "max": float(np.max(v))} for k, v in ser.items()
           if len(v) and k in ("model_speed_mps", "model_accel_gap5_mps2", "model_accel_gap2_mps2",
                               "max_abs_qd_radps", "qd_hf_rms_radps", "model_measured_mismatch_m")}
    return out, kin


def rows_from_sim_trace(trace: Path) -> list[dict]:
    """Real-trace-shaped rows from the OBSERVED sim state (what the real RTDE log would hold)."""
    rows = []
    for line in open(trace):
        r = json.loads(line)
        if "obs_q" not in r:
            raise SystemExit(f"{trace}: no obs_* fields -- the run was made without --noise-level")
        pos = np.asarray(r["obs_ee_pos"], float)
        rows.append({"time_s": r["time_s"], "q": r["obs_q"], "qd": r["obs_qd"],
                     "tcp_pose": np.concatenate([pos, _rotvec(r["obs_ee_quat"])]).tolist(),
                     "stale": bool(r.get("obs_stale", False)), "qd_true": r["qd"], "x_error": r["x_error"]})
    return rows


# ------------------------------------------------------------------------------------------- (a)
def cmd_still(a) -> int:
    from simulation.real_arm_noise import RealArmNoise, draw_episode, load_noise_model, make_fk
    from simulation.ur5e_mujoco_torque import build_mujoco_state
    from tools.diagnostics.pendulum_goal1_cascade_sim import ARM_Q_W2NEG90, make_rig
    import mujoco

    fit = _fit()
    dyn = _dyn()
    rig = make_rig()
    model = rig["model"]
    data = mujoco.MjData(model)
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in
            ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint",
             "wrist_3_joint")]
    data.qpos[:6] = np.asarray(ARM_Q_W2NEG90)
    mujoco.mj_forward(model, data)
    st = build_mujoco_state(model, data, site_id=site, joint_ids=jids, time_s=0.0, dt_s=0.002, target_x=0.0)

    real_rows = fit.load_rows(_real("outputs/real_pendulum/state_noise_goal1_still.jsonl"))
    real_q = fit.arr(real_rows, "q")
    real_std = real_q.std(0)
    real_qd = fit.arr(real_rows, "qd")
    nm = load_noise_model(a.noise_model)
    res = []
    for seed in range(a.seeds):
        ep = draw_episode(nm, a.level, seed)
        rt = RealArmNoise(ep, fk=make_fk(model, site, jids))
        rows = []
        for i in range(a.cycles):
            o = rt.observe(st)
            pos = np.asarray(o.ee_pos, float)
            rows.append({"time_s": i * 0.002, "q": o.q.tolist(), "qd": o.qd.tolist(),
                         "tcp_pose": np.concatenate([pos, _rotvec(o.ee_quat)]).tolist()})
        q = np.asarray([r["q"] for r in rows])
        qd = np.asarray([r["qd"] for r in rows])
        gs, _ = guard_summary(rows[: min(len(rows), 6000)], dyn)
        res.append({"seed": seed, "q_std_rad": q.std(0).tolist(), "q_std_ratio_to_real": (q.std(0) / real_std).tolist(),
                    "qd_zero_fraction": float(np.mean(qd == 0.0)), "stale_drawn_p": ep.stale_fraction,
                    "stale_observed": rt.n_stale / max(rt.n_obs, 1), "guards_6000": gs})
    out = {"real_q_std_rad": real_std.tolist(), "real_qd_zero_fraction": float(np.mean(real_qd == 0.0)),
           "real_stale_p_rows_all_q_identical": float(np.mean(fit.stale_mask(real_q))),
           "cycles": a.cycles, "level": a.level, "episodes": res}
    ratios = np.array([r["q_std_ratio_to_real"] for r in res])
    out["verdict"] = {
        "q_std_within_30pct_all_joints_all_seeds": bool(np.all((ratios > 0.7) & (ratios < 1.3))),
        "q_std_ratio_min_max": [float(ratios.min()), float(ratios.max())],
        "qd_exact_zero_all": bool(all(r["qd_zero_fraction"] == 1.0 for r in res)),
        "tcp_speed_accel_hf_all_zero": bool(all(
            r["guards_6000"].get(k, {"max": 0.0})["max"] == 0.0
            for r in res for k in ("model_speed_mps", "model_accel_gap5_mps2", "model_accel_gap2_mps2",
                                   "qd_hf_rms_radps"))),
    }
    print(json.dumps(out, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
    return 0


# ------------------------------------------------------------------------------------------- (b)(c)
def run_engine(cfg: Path, out: Path, *, dx: float, move_s: float, dur_s: float, seed: int, extra: list[str]) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", MUJOCO_GL="egl")
    cmd = [PY, str(REPO / "tools" / "ur5e_mujoco_torque_experiments.py"), "--mode", "x-transport-minjerk",
           "--config", str(cfg), "--start-q-rad", *[str(v) for v in GOAL1_Q], "--target-x-delta", str(dx),
           "--move-duration", str(move_s), "--duration", str(dur_s), "--seed", str(seed), "--no-plot",
           "--output-dir", str(out), "--rate-guard-config", str(MODELRATE), "--rate-guard-stage", "r1_shadow", *extra]
    subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=3600)
    s = sorted(out.glob("**/summary.json"))
    if not s:
        raise RuntimeError(f"no summary in {out}")
    return s[-1].parent


def analyse_transport(run_dir: Path, dyn, *, band=(25.0, 50.0)) -> dict:
    fit = _fit()
    summ = json.loads((run_dir / "summary.json").read_text())
    rows = rows_from_sim_trace(run_dir / "trace.jsonl")
    gs, kin = guard_summary(rows, dyn)
    limits = _stage_limits()
    vib = fit._vibration_trip_times(rows, kin, limits, STAGES)
    qd = np.asarray([r["qd"] for r in rows])
    qdt = np.asarray([r["qd_true"] for r in rows])
    t = np.asarray([r["time_s"] for r in rows])
    trip_t = None
    rg = (summ.get("rate_guard") or {}).get("first_trip")
    if rg:
        trip_t = rg.get("t_s")
    if summ.get("termination_reason") not in (None, "duration_complete") and trip_t is None:
        trip_t = float(t[-1])
    env = {}
    t_hi = float(trip_t) if trip_t is not None else float(t[-1])
    if t_hi > 0.6:
        best = None
        for j in range(6):
            try:
                eg = fit.envelope_growth(qd[:, j], 500.0, band, t_window=(0.5, t_hi))
            except Exception:
                continue
            if best is None or eg["env_max"] > best[1]["env_max"]:
                best = (j, eg)
        if best is not None:
            env = {"joint": fit.JOINTS[best[0]], "freq_hz": best[1]["freq_hz"], "sigma_per_s": best[1]["sigma_per_s"],
                   "zeta": best[1]["zeta"], "env_max_radps": best[1]["env_max"]}
    hf_true = fit.qd_hf_rms_series(qdt)
    return {"termination_reason": summ.get("termination_reason"), "in_loop_trip_t_s": trip_t,
            "in_loop_first_trip": rg, "n_rows": len(rows), "stale_cycles": int(sum(r["stale"] for r in rows)),
            "guards_observed_p99.9_max": gs, "vibration_replay_first_trip_by_stage": vib,
            "true_qd_hf_rms_max": float(hf_true.max()) if len(hf_true) else None,
            "oscillation_fit_obs_qd": env, "achieved_x_delta_m": summ.get("achieved_x_delta_m"),
            "max_abs_qd_radps_true": summ.get("max_abs_qd_radps"), "noise": summ.get("noise")}


def real_reference(name: str) -> dict:
    d = json.loads(_real("outputs/real_noise_model_2026-12-03/analysis_details.json").read_text())
    ds = d["guards"]["datasets"][name]
    keep = ("model_speed_mps", "model_accel_gap5_mps2", "model_accel_gap2_mps2", "max_abs_qd_radps",
            "qd_hf_rms_radps", "model_measured_mismatch_m")
    return {"guards_p99.9_max": {k: {"p99.9": ds[k]["p99.9"], "max": ds[k]["p100"]} for k in keep if k in ds},
            "vibration_trip_first_t_s": ds.get("vibration_trip_first_t_s")}


def cmd_transport(a) -> int:
    dyn = _dyn()
    cfg = CFG.get(a.config, None) or Path(a.config)
    extra = []
    if a.noise_level != "off":
        extra += ["--noise-level", a.noise_level, "--noise-seed", str(a.noise_seed)]
    if a.delay is not None:
        extra += ["--actuation-delay-steps", str(a.delay)]
    if a.noise_delay_steps is not None:
        extra += ["--noise-delay-steps", str(a.noise_delay_steps)]
    if a.noise_wrist_gain is not None:
        extra += ["--noise-wrist-gain", str(a.noise_wrist_gain)]
    if a.noise_friction_scale is not None:
        extra += ["--noise-friction-scale", str(a.noise_friction_scale)]
    if a.noise_friction_scale_joints is not None:
        extra += ["--noise-friction-scale-joints", *map(str, a.noise_friction_scale_joints)]
    if a.noise_damping_scale_joints is not None:
        extra += ["--noise-damping-scale-joints", *map(str, a.noise_damping_scale_joints)]
    extra += list(a.extra or [])
    out = Path(a.out)
    rd = run_engine(cfg, out, dx=a.dx, move_s=a.move_s, dur_s=a.duration, seed=a.seed, extra=extra)
    if a.noise_level == "off":
        # no obs_* in the trace: analyse the TRUE state as if observed (this is the contrast case)
        rows = []
        for line in open(rd / "trace.jsonl"):
            r = json.loads(line)
            rows.append({"time_s": r["time_s"], "q": r["q"], "qd": r["qd"],
                         "tcp_pose": np.concatenate([r["ee_pos"], _rotvec(r["ee_quat"])]).tolist()})
        fit = _fit()
        gs, kin = guard_summary(rows, dyn)
        summ = json.loads((rd / "summary.json").read_text())
        res = {"termination_reason": summ["termination_reason"], "guards_true_state_p99.9_max": gs,
               "vibration_replay_first_trip_by_stage": fit._vibration_trip_times(rows, kin, _stage_limits(), STAGES),
               "in_loop_first_trip": (summ.get("rate_guard") or {}).get("first_trip")}
        qd = np.asarray([r["qd"] for r in rows])
        t = np.asarray([r["time_s"] for r in rows])
        t_hi = float(t[-1])
        eg = {}
        for j in range(6):
            try:
                e = fit.envelope_growth(qd[:, j], 500.0, (25.0, 50.0), t_window=(0.5, t_hi))
                if not eg or e["env_max"] > eg["env_max_radps"]:
                    eg = {"joint": fit.JOINTS[j], "freq_hz": e["freq_hz"], "sigma_per_s": e["sigma_per_s"],
                          "env_max_radps": e["env_max"]}
            except Exception:
                pass
        res["oscillation_fit_true_qd"] = eg
    else:
        res = analyse_transport(rd, dyn)
    res["run_dir"] = str(rd)
    res["settings"] = {"config": str(cfg), "noise_level": a.noise_level, "noise_seed": a.noise_seed,
                       "delay": a.delay, "extra": extra, "dx": a.dx, "move_s": a.move_s, "duration": a.duration}
    if a.real:
        res["real_reference"] = real_reference(a.real)
    print(json.dumps(res, indent=1, default=float))
    (out / "validation.json").write_text(json.dumps(res, indent=1, default=float))
    return 0


# ------------------------------------------------------------------------------------------- (d)
def _margin_job(job: dict) -> dict:
    cfg, d, g, seed, out = job["cfg"], job["delay"], job["gain"], job["seed"], Path(job["out"])
    extra = ["--noise-level", "realistic", "--noise-seed", str(seed), "--noise-delay-steps", str(d),
             "--noise-disable", "friction", "late"]
    extra += ["--noise-wrist-gain", str(g)]
    if d == 0:
        extra += ["--actuation-delay-steps", "0"]
    rd = run_engine(Path(cfg), out, dx=0.05, move_s=3.0, dur_s=job["duration"], seed=seed, extra=extra)
    summ = json.loads((rd / "summary.json").read_text())
    fit = _fit()
    qdt = np.asarray([json.loads(l)["qd"] for l in open(rd / "trace.jsonl")])
    hf = fit.qd_hf_rms_series(qdt)
    t = len(qdt) * 0.002
    last = hf[-int(1.0 / 0.002):] if len(hf) else np.zeros(1)
    trip = (summ.get("rate_guard") or {}).get("first_trip")
    return {"delay": d, "gain": g, "seed": seed, "termination": summ.get("termination_reason"),
            "rate_guard_trip": trip, "hf_last1s_max": float(last.max()), "hf_max": float(hf.max()) if len(hf) else 0.0,
            "unstable": bool(trip is not None or summ.get("termination_reason") != "duration_complete"
                             or float(last.max()) > job["hf_thresh"]), "t_end_s": t}


def cmd_delay_margin(a) -> int:
    cfg = CFG.get(a.config, None) or Path(a.config)
    out = Path(a.out)
    jobs = []
    for g in a.gains:
        for d in a.delays:
            for s in range(a.seeds):
                jobs.append({"cfg": str(cfg), "delay": d, "gain": g, "seed": s, "duration": a.duration,
                             "hf_thresh": a.hf_thresh, "out": str(out / f"g{g}_d{d}_s{s}")})
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(_margin_job, jobs))
    table = {}
    for g in a.gains:
        row = {}
        for d in a.delays:
            rs = [r for r in res if r["gain"] == g and r["delay"] == d]
            row[d] = {"n_unstable": sum(r["unstable"] for r in rs), "n": len(rs),
                      "hf_last1s_max": max(r["hf_last1s_max"] for r in rs)}
        margin = max([d for d in a.delays if row[d]["n_unstable"] == 0 and all(
            row[dd]["n_unstable"] == 0 for dd in a.delays if dd <= d)], default=None)
        table[str(g)] = {"by_delay": {str(k): v for k, v in row.items()}, "largest_stable_delay_steps": margin}
    rep = {"config": str(cfg), "hf_thresh_radps": a.hf_thresh, "table": table, "runs": res}
    print(json.dumps({"config": str(cfg), "table": table}, indent=1))
    (out / "delay_margin.json").write_text(json.dumps(rep, indent=1, default=float))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("still")
    s.add_argument("--level", default="realistic", choices=("realistic", "worst"))
    s.add_argument("--cycles", type=int, default=4909)
    s.add_argument("--seeds", type=int, default=5)
    s.add_argument("--noise-model", default=None)
    s.add_argument("--out", default=None)
    t = sub.add_parser("transport")
    t.add_argument("--config", default="tuned_v1", help="base|tuned_v1|tuned_v2 or a yaml path")
    t.add_argument("--noise-level", default="realistic", choices=("off", "realistic", "worst"))
    t.add_argument("--noise-seed", type=int, default=0)
    t.add_argument("--delay", type=int, default=None, help="explicit actuation delay (steps); default: from noise")
    t.add_argument("--dx", type=float, default=0.05)
    t.add_argument("--move-s", type=float, default=3.0)
    t.add_argument("--duration", type=float, default=6.0)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--noise-delay-steps", type=int, default=None, help="noise episode delay override")
    t.add_argument("--noise-wrist-gain", type=float, default=None, help="noise episode wrist gain override")
    t.add_argument("--noise-friction-scale", type=float, default=None, help="noise episode friction scale override")
    t.add_argument("--noise-friction-scale-joints", type=float, nargs=6, default=None)
    t.add_argument("--noise-damping-scale-joints", type=float, nargs=6, default=None)
    t.add_argument("--real", default=None, help="analysis_details dataset name to compare against")
    t.add_argument("--extra", nargs="*", default=None, help="extra engine flags")
    t.add_argument("--out", required=True)
    d = sub.add_parser("delay-margin")
    d.add_argument("--config", default="tuned_v2")
    d.add_argument("--delays", type=int, nargs="+", default=list(range(0, 9)))
    d.add_argument("--gains", type=float, nargs="+", default=[1.0, 0.45])
    d.add_argument("--seeds", type=int, default=2)
    d.add_argument("--duration", type=float, default=3.5)
    d.add_argument("--hf-thresh", type=float, default=0.01)
    d.add_argument("--workers", type=int, default=6)
    d.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"still": cmd_still, "transport": cmd_transport, "delay-margin": cmd_delay_margin}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
