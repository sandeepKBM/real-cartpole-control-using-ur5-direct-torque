"""Goal 1 LQR catch re-solve for the REAL inner loop (tuned_v2 OSC + actuation delay).

WP6, 2026-12-03. The bundled K (config/real_pendulum_goal1_params.json) was found against
``config/ur5e_mujoco_torque_osc_tuned_friction_ff.yaml`` with no actuation delay; with the
real-arm OSC ``config/ur5e_real_pendulum_goal1_osc_tuned_v2.yaml`` + 3-step (6 ms) delay
flip_hold is 0/50 (outputs/goal1_real_conditions_C1/c1_tuned_v2_delay3.json).

Sub-commands (all SIM ONLY; nothing here connects to hardware):

  diagnose   LQR-only catch from a placed-inverted start and from the C1 arrival state
             (moving cart), {friction_ff, tuned_v2} x delay {0, 3} x {truth, encoder 2 ms}.
  identify   commanded cart accel u -> actual pivot accel along world X, pendulum present
             but welded at inverted (temporary hinge spring, restored afterwards), zero-mean
             reference-velocity sines/chirp at 3 amplitudes, {tuned_v2 fs 1/0.01,
             friction_ff} x delay {0, 3}. Fits delay + continuous 2nd-order model per case.
  design     4-gain K (the only K shape Goal1Cascade accepts) optimised on the identified
             augmented linear model, robust over actuation delay 2..5 steps and encoder
             latency 0..8 ms (spectral radius + LQR-style quadratic cost), then checked in
             closed-loop MuJoCo.
  envelope   capture grid phi x thetadot (and cart velocity) for a K, with K=0
             counterfactual on every captured cell.
  search     MuJoCo-in-the-loop differential evolution over [K(4), a_max] on a fixed set
             of catch scenarios (delays 2-4, encoder latency 2-8 ms), any OSC config.
  e2e        flip_hold N seeds with a params bundle; exact binomial (Clopper-Pearson) CI.

Also: ``write_candidate_config`` (tuned_v2 + the bisected inner-loop overrides, SIM ONLY),
``write_bundle`` (copy of the bundle with only lqr/switch replaced).

The cascade law is NOT modified: every MuJoCo rollout here goes through
``pendulum_goal1_cascade_sim.run_goal1_cascade_sim`` (the real ``Goal1Cascade`` class).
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

from tools.diagnostics import pendulum_goal1_cascade_sim as g1sim  # noqa: E402

TUNED_V2 = REPO_ROOT / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v2.yaml"
FRICTION_FF = REPO_ROOT / "config" / "ur5e_mujoco_torque_osc_tuned_friction_ff.yaml"
BUNDLE = REPO_ROOT / "config" / "real_pendulum_goal1_params.json"
CONTROL_DT = 1.0 / 500.0
OMEGA = 10.833413288051156

# C1 arrival (median of the 50 C1 switch states, outputs/goal1_real_conditions_C1).
C1_ARRIVAL = {"phi_up_rad": 0.0855, "thetadot": 0.16, "cart_vel_mps": -0.41}
PLACED = {"phi_up_rad": 0.05, "thetadot": 0.0}

# Strict capture: what "held" means for the envelope/diagnosis (the harness's own "held"
# allows final |phi| up to 0.35 rad, too loose to call a catch).
CAPTURE_FINAL_PHI_RAD = 0.05


# ------------------------------------------------------------------------------------
# MuJoCo rollouts (through the real Goal1Cascade class)
# ------------------------------------------------------------------------------------

def catch_job(*, tag: str, config: Path, delay: int, K, a_max: float, v_max: float = 1.0,
              start: dict, encoder: dict | None = None, seed: int = 0,
              hold_s: float = 4.0, guard_profile: str = "workspace") -> dict:
    """Job dict for ``g1sim.run_job``: catch_only with the switch test forced open at
    t=0 (s_switch, phi_switch_max huge) so the LQR runs from the given start."""
    return dict(tag=tag, mode="catch_only", config_path=Path(config),
                actuation_delay_steps=int(delay), K=[float(k) for k in K],
                lqr_a_max=float(a_max), v_max=float(v_max), start=dict(start),
                encoder=encoder, seed=int(seed), duration_s=float(hold_s) + 0.05,
                hold_s=float(hold_s), s_switch=1e9, phi_switch_max_rad=math.pi,
                guard_profile=guard_profile)


def encoder_cfg(latency_ms: float | None, *, ls_n: int = 8, ls_order: int = 2) -> dict | None:
    if latency_ms is None:
        return None
    return g1sim._enc("realistic", latency_ms=float(latency_ms), ls_n=ls_n, ls_order=ls_order)


def summarize(r: dict) -> dict:
    # harness "held": switched, no guard, full hold, max|phi| <= max(0.35, entry), final <= 0.35
    captured = bool(r["held"] and r["final_abs_phi_rad"] <= CAPTURE_FINAL_PHI_RAD)
    return {
        "tag": r.get("tag"), "captured": captured,
        "guard": r["guard_reason"], "guard_t_s": r["guard_t_s"],
        "hold_s": r["hold_duration_s"],
        "max_abs_phi_rad": r["max_abs_phi_after_switch_rad"],
        "final_abs_phi_rad": r["final_abs_phi_rad"],
        "max_u": r["max_abs_cart_accel_cmd_mps2"],
        "max_abs_x_dev_m": r["envelope"]["max_abs_x_dev_m"],
        "max_tcp_speed_mps": r["envelope"]["max_tcp_speed_mps"],
        "max_abs_qd": max(r["envelope"]["max_abs_qd_radps"]),
        "min_tip_z_m": r["min_tip_z_m"],
    }


def run_jobs(jobs, workers):
    return g1sim.run_jobs(jobs, workers)


# ------------------------------------------------------------------------------------
# 1. diagnose
# ------------------------------------------------------------------------------------

def bundle_lqr(path: Path = BUNDLE) -> dict:
    b = json.loads(Path(path).read_text())
    return {"K": b["lqr"]["K"], "a_max": b["lqr"]["a_max"], "v_max": b["lqr"]["v_max"]}


def cmd_diagnose(a) -> int:
    lq = bundle_lqr(a.bundle)
    K = lq["K"] if a.K is None else json.loads(a.K)
    amax = lq["a_max"] if a.a_max is None else a.a_max
    jobs = []
    for cname, cfg in (("friction_ff", FRICTION_FF), ("tuned_v2", TUNED_V2)):
        for d in a.delays:
            for sname, st in (("placed", PLACED), ("c1_arrival", C1_ARRIVAL)):
                for ename, lat in (("truth", None), ("enc2ms", 2.0)):
                    for k_tag, kk in (("K", K), ("K0", [0, 0, 0, 0])):
                        if k_tag == "K0" and (ename != "truth" or d != 0):
                            continue
                        jobs.append(catch_job(
                            tag=f"{cname}|d{d}|{sname}|{ename}|{k_tag}", config=cfg, delay=d,
                            K=kk, a_max=amax, v_max=lq["v_max"], start=st,
                            encoder=encoder_cfg(lat), seed=0, hold_s=a.hold_s))
    t0 = _time.time()
    res = run_jobs(jobs, a.workers)
    rows = [summarize(r) for r in res]
    for row in rows:
        print(f"{row['tag']:42s} cap={row['captured']!s:5s} max|phi|={row['max_abs_phi_rad']:.3f} "
              f"final={row['final_abs_phi_rad']:.3f} guard={row['guard']} @{row['guard_t_s']} "
              f"max_u={row['max_u']:.2f} xdev={row['max_abs_x_dev_m']:.3f} qd={row['max_abs_qd']:.2f}")
    out = {"K": K, "a_max": amax, "rows": rows, "wall_s": _time.time() - t0}
    if a.output_json:
        g1sim.write_output_json(a.output_json, out)
    return 0


# ------------------------------------------------------------------------------------
# 2. identify: u (commanded cart accel) -> actual pivot accel, pendulum present
# ------------------------------------------------------------------------------------

def _hinge_dof(model):
    import mujoco
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "/pendulum_hinge")
    return jid, int(model.jnt_qposadr[jid]), int(model.jnt_dofadr[jid])


def inner_loop_rollout(model, rig, *, config: Path, delay: int, u_seq: np.ndarray,
                       weld_stiffness: float = 50.0, weld_damping: float = 0.5,
                       v_max: float = 1.0, guard_profile: str = "workspace") -> dict:
    """Open-loop u sequence through the cascade's own reference integration
    (target_x_vel += u dt, clipped to v_max; target_x += v dt -- the LQR branch of
    Goal1Cascade) into the OSC, pendulum PRESENT at the inverted angle and held there by
    a temporary hinge spring (qpos_spring = inverted angle; restored in ``finally``), so
    the arm carries the real rod's reaction load without the pole falling.

    Records per tick: u, site X position/velocity (what the LQR sees as x_cart/v_cart),
    and two accelerations: ``a_site`` = d(v_site)/dt, and ``a_eq`` = the world-X pivot
    acceleration EQUIVALENT to the hinge forcing the arm's actual qacc produces
    (M[h,arm] qacc_arm / M[h,arm] qacc_unitX) -- what the pendulum actually feels,
    including any tool rotation."""
    import copy as _copy
    import mujoco
    from simulation.ur5e_mujoco_torque import build_initial_state_and_adapter, build_mujoco_state
    cfg = g1sim.load_config(config)
    arm_q = np.asarray(rig["arm_q"], dtype=np.float64)
    inv = float(rig["inverted_angle"])
    jid, qadr, dadr = _hinge_dof(model)
    saved = (float(model.jnt_stiffness[jid]), float(model.qpos_spring[qadr]),
             float(model.dof_damping[dadr]))
    try:
        model.jnt_stiffness[jid] = weld_stiffness
        model.qpos_spring[qadr] = inv
        model.dof_damping[dadr] = weld_damping
        data = mujoco.MjData(model)
        data.qpos[:6] = arm_q
        data.qpos[qadr] = inv
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
        joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in g1sim._JOINTS]
        ccfg = _copy.deepcopy(cfg["controller"])
        sec = dict(ccfg.get("safety") or {})
        sec["guard_profile"] = guard_profile
        ccfg["safety"] = sec
        state0, adapter = build_initial_state_and_adapter(
            model, data, site_id, joint_ids, controller_cfg=ccfg, transport_axis_index=0,
            target_x_delta=0.0, controller_kind="impedance", force_hold_current_pose=False,
            gravity_mode=cfg["mujoco"].get("gravity_mode", "gravity_comp"),
            gravity_source=cfg["mujoco"].get("gravity_source", "pinocchio"),
            coriolis_feedforward=bool(cfg["mujoco"].get("coriolis_feedforward", True)),
            torque_limit_scale=1.0)
        adapter.actuation_delay_steps = int(delay)
        x0 = float(state0.ee_pos[0])
        jp = np.zeros((3, model.nv)); jr = np.zeros((3, model.nv))
        Mfull = np.zeros((model.nv, model.nv))
        tx, tv = x0, 0.0
        n = len(u_seq)
        out = {k: np.full(n, np.nan) for k in ("u", "x", "v", "a_eq", "a_site", "phi", "tv")}
        guard = None
        for k in range(n):
            t = k * CONTROL_DT
            state = build_mujoco_state(model, data, site_id=site_id, joint_ids=joint_ids,
                                       time_s=t, dt_s=CONTROL_DT, target_x=x0,
                                       target_x_vel=0.0, target_x_accel=0.0,
                                       reference_quat=state0.ee_quat, transport_axis_index=0,
                                       gravity_compensation=True)
            u = float(u_seq[k])
            tv = float(np.clip(tv + u * CONTROL_DT, -v_max, v_max))
            tx = tx + tv * CONTROL_DT
            state.target_x = tx; state.target_x_vel = tv; state.target_x_accel = u
            out["u"][k] = u; out["tv"][k] = tv
            out["x"][k] = float(state.ee_pos[0]) - x0
            out["v"][k] = float(state.ee_lin_vel[0])
            out["phi"][k] = float(data.qpos[qadr]) - inv
            tau, diag = adapter.step(state=state)
            if not bool(diag.get("safety_ok", True)):
                guard = {"t_s": t, "reason": str(diag.get("safety_reason"))}
                break
            data.ctrl[:6] = np.asarray(tau, dtype=np.float64).reshape(6)
            mujoco.mj_step(model, data)
            mujoco.mj_jacSite(model, data, jp, jr, site_id)
            j6 = np.vstack([jp[:, :6], jr[:, :6]])
            q_unit = np.linalg.lstsq(j6, np.array([1.0, 0, 0, 0, 0, 0]), rcond=None)[0]
            mujoco.mj_fullM(model, Mfull, data.qM)
            mha = Mfull[dadr, :6]
            out["a_eq"][k] = float(mha @ data.qacc[:6]) / float(mha @ q_unit)
        out["a_site"][:-1] = np.diff(out["v"]) / CONTROL_DT
        return {"signals": out, "guard": guard, "n": n}
    finally:
        model.jnt_stiffness[jid] = saved[0]
        model.qpos_spring[qadr] = saved[1]
        model.dof_damping[dadr] = saved[2]


def _u_from_vref(v: np.ndarray) -> np.ndarray:
    """u[k] such that the cascade's integration tv[k] = sum_{j<=k} u[j] dt equals v[k+1]:
    the reference VELOCITY is the designed zero-mean signal (no drift of the arm)."""
    vv = np.concatenate([[0.0], v])
    return np.diff(vv) / CONTROL_DT


def sine_u(omega: float, amp: float, duration_s: float, ramp_s: float = 0.4) -> np.ndarray:
    """Reference velocity (amp/omega) sin(omega t) * ramp, i.e. u ~ amp cos(omega t)."""
    t = np.arange(int(round(duration_s / CONTROL_DT))) * CONTROL_DT
    w = np.clip(t / ramp_s, 0, 1)
    w = 0.5 - 0.5 * np.cos(np.pi * w)
    return _u_from_vref(w * (amp / omega) * np.sin(omega * t))


def chirp_u(w0: float, w1: float, amp_fn, duration_s: float) -> np.ndarray:
    """Exponential sweep; reference velocity amp(w)/w * sin(phase) (zero mean)."""
    t = np.arange(int(round(duration_s / CONTROL_DT))) * CONTROL_DT
    w = w0 * (w1 / w0) ** (t / duration_s)
    ph = np.cumsum(w) * CONTROL_DT
    ramp = np.clip(t / 0.4, 0, 1)
    ramp = 0.5 - 0.5 * np.cos(np.pi * ramp)
    return _u_from_vref(ramp * amp_fn(w) / w * np.sin(ph))


def ident_amp_cap(omega: float) -> float:
    """Largest u amplitude with |v_ref| <= 0.4 m/s and |x_ref| <= 4 cm at this frequency."""
    return float(min(0.4 * omega, 0.04 * omega * omega))


def frf_point(u: np.ndarray, y: np.ndarray, omega: float, t_from: float) -> complex:
    """Complex gain y/u at omega over an integer number of periods from t_from."""
    k0 = int(round(t_from / CONTROL_DT))
    t = np.arange(len(u)) * CONTROL_DT
    per = 2 * np.pi / omega
    n_per = max(int((t[-1] - t_from) / per), 1)
    k1 = min(k0 + int(round(n_per * per / CONTROL_DT)), len(u))
    yy = y[k0:k1]; uu = u[k0:k1]
    m = np.isfinite(yy) & np.isfinite(uu)
    e = np.exp(-1j * omega * t[k0:k1])[m]
    return complex(np.sum(yy[m] * e) / np.sum(uu[m] * e))


def fit_arx(u: np.ndarray, y: np.ndarray, d: int, na: int = 2, nb: int = 2):
    """y[k] = -sum_i a_i y[k-i] + sum_{j<nb} b_j u[k-d-j]; least squares."""
    m = np.isfinite(u) & np.isfinite(y)
    n = len(u) if m.all() else int(np.argmin(m))
    u = u[:n]; y = y[:n]
    k0 = max(na, d + nb)
    A = np.array([[-y[k - i] for i in range(1, na + 1)] + [u[k - d - j] for j in range(nb)]
                  for k in range(k0, n)])
    b = y[k0:n]
    th, *_ = np.linalg.lstsq(A, b, rcond=None)
    res = b - A @ th
    return th[:na], th[na:], float(np.sqrt(np.mean(res ** 2)) / np.sqrt(np.mean(b ** 2)))


def arx_frf(a, b, d: int, omega: float) -> complex:
    z = np.exp(1j * omega * CONTROL_DT)
    num = sum(bj * z ** (-(d + j)) for j, bj in enumerate(b))
    den = 1 + sum(ai * z ** (-(i + 1)) for i, ai in enumerate(a))
    return complex(num / den)


def arx_sim(a, b, d: int, u: np.ndarray) -> np.ndarray:
    """Free-run (simulation, not one-step prediction) of the ARX model."""
    y = np.zeros(len(u))
    for k in range(len(u)):
        acc = 0.0
        for i, ai in enumerate(a):
            if k - i - 1 >= 0:
                acc -= ai * y[k - i - 1]
        for j, bj in enumerate(b):
            if k - d - j >= 0:
                acc += bj * u[k - d - j]
        y[k] = acc
    return y


IDENT_OMEGAS = (3.0, 5.0, 8.0, 10.83, 15.0, 20.0, 30.0, 45.0, 60.0)
IDENT_FRACS = (0.1, 0.3, 1.0)      # of min(ident_amp_cap(w), IDENT_AMAX)
IDENT_AMAX = 8.0
# (label, config, arm frictionloss_scale). fs=1 is the C1 sim condition (sim arm friction,
# tuned_v2 has friction_feedforward OFF); fs=0.01 isolates the linear OSC+delay dynamics.
IDENT_CASES = (("tuned_v2_fs1", "tuned_v2", 1.0), ("tuned_v2_fs0.01", "tuned_v2", 0.01),
               ("friction_ff_fs1", "friction_ff", 1.0))
_CFG = {"tuned_v2": TUNED_V2, "friction_ff": FRICTION_FF}


def _ident_job(job):
    rig = g1sim._rig()
    amp_fn = lambda w: np.minimum(job["amp"], np.minimum(0.4 * w, 0.04 * w * w))  # noqa: E731
    if job["kind"] == "sine":
        u = sine_u(job["omega"], job["amp"], job["duration_s"])
    else:
        u = chirp_u(job["w0"], job["w1"], amp_fn, job["duration_s"])
    with g1sim.perturbed_model(rig["model"], frictionloss_scale=job["fs"]):
        r = inner_loop_rollout(rig["model"], rig, config=_CFG[job["cfg"]], delay=job["delay"],
                               u_seq=u)
    r["job"] = job
    return r


def ident_jobs(delays) -> list[dict]:
    jobs = []
    for lab, cfg, fs in IDENT_CASES:
        for d in delays:
            base = dict(case=lab, cfg=cfg, fs=fs, delay=d)
            jobs.append(dict(base, kind="chirp", w0=3.0, w1=120.0, amp=IDENT_AMAX,
                             duration_s=14.0))
            for w in IDENT_OMEGAS:
                for fr in IDENT_FRACS:
                    jobs.append(dict(base, kind="sine", omega=w,
                                     amp=fr * min(ident_amp_cap(w), IDENT_AMAX),
                                     duration_s=max(2.5, 0.8 + 8 * 2 * np.pi / w)))
    return jobs


def fit_report(res: list[dict], case: str, d: int) -> dict:
    ch = [r for r in res if r["job"]["kind"] == "chirp" and r["job"]["case"] == case
          and r["job"]["delay"] == d][0]
    sg = ch["signals"]
    u = sg["u"][:-1]; y = sg["a_site"][:-1]
    fits = []
    for dd in range(0, 9):
        aa, bb, nrmse = fit_arx(u, y, dd)
        ysim = arx_sim(aa, bb, dd, np.nan_to_num(u))
        m = np.isfinite(y)
        sim_nrmse = float(np.sqrt(np.mean((ysim[m] - y[m]) ** 2)) / np.sqrt(np.mean(y[m] ** 2)))
        fits.append({"d": dd, "a": aa.tolist(), "b": bb.tolist(), "pred_nrmse": nrmse,
                     "sim_nrmse": sim_nrmse})
    best = min(fits, key=lambda f: f["sim_nrmse"])
    frf = []
    for r in res:
        j = r["job"]
        if j["kind"] != "sine" or j["case"] != case or j["delay"] != d:
            continue
        s = r["signals"]
        t_from = max(0.8, j["duration_s"] - 6 * 2 * np.pi / j["omega"])
        g_site = frf_point(s["u"], s["a_site"], j["omega"], t_from)
        g_eq = frf_point(s["u"], s["a_eq"], j["omega"], t_from)
        g_fit = arx_frf(best["a"], best["b"], best["d"], j["omega"])
        frf.append({"omega": j["omega"], "amp": j["amp"], "guard": r["guard"],
                    "gain_site": abs(g_site), "phase_site_deg": math.degrees(np.angle(g_site)),
                    "gain_eq": abs(g_eq), "phase_eq_deg": math.degrees(np.angle(g_eq)),
                    "gain_fit": abs(g_fit), "phase_fit_deg": math.degrees(np.angle(g_fit)),
                    "max_abs_v": float(np.nanmax(np.abs(s["v"]))),
                    "max_abs_x": float(np.nanmax(np.abs(s["x"]))),
                    "max_abs_phi_weld": float(np.nanmax(np.abs(s["phi"])))})
    return {"best": best, "all": fits, "chirp_guard": ch["guard"], "frf": frf}


def cmd_identify(a) -> int:
    import multiprocessing as mp
    jobs = ident_jobs(a.delays)
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = pool.map(_ident_job, jobs, chunksize=1)
    report = {"note": (
        "u = commanded cart accel into the cascade's v/x reference integration (the LQR "
        "branch of Goal1Cascade); y = a_site = d(v_site)/dt, world X, 2 ms; a_eq = equivalent "
        "world-X pivot accel felt by the hinge (M[h,arm] qacc / M[h,arm] J6^+ e_x). Pendulum "
        "present at inverted, held by a temporary hinge spring. ARX: a[k] = -a1 a[k-1] - "
        "a2 a[k-2] + b0 u[k-d] + b1 u[k-d-1], fit on a 3->120 rad/s chirp with amplitude "
        "min(8, 0.4 w, 0.04 w^2) m/s^2; FRF from single sines at fractions 0.1/0.3/1.0 of that "
        "cap."), "cases": {}}
    for lab, _cfg, _fs in IDENT_CASES:
        for d in a.delays:
            rep = fit_report(res, lab, d)
            key = f"{lab}|delay{d}"
            report["cases"][key] = rep
            b = rep["best"]
            print(f"== {key}: ARX d={b['d']} a={np.round(b['a'], 4)} b={np.round(b['b'], 4)} "
                  f"sim_nrmse={b['sim_nrmse']:.3f} chirp_guard={rep['chirp_guard']}")
            for f in rep["frf"]:
                print(f"   w={f['omega']:6.2f} A={f['amp']:5.2f} site {f['gain_site']:.3f}/"
                      f"{f['phase_site_deg']:7.1f}  eq {f['gain_eq']:.3f}/{f['phase_eq_deg']:7.1f}"
                      f"  fit {f['gain_fit']:.3f}/{f['phase_fit_deg']:7.1f} guard={f['guard']}")
    if a.output_json:
        g1sim.write_output_json(a.output_json, report)
    return 0


# ------------------------------------------------------------------------------------
# 3. design: augmented discrete model + 4-gain output feedback
# ------------------------------------------------------------------------------------
#
# Pendulum about inverted (phi = theta - inverted_angle), measured off the compiled model at
# ARM_Q_W2NEG90 / realrod (see report): I phidd = mgr*phi + Q_a*a - b*phid, Q_a = hinge
# generalised force per unit world-X pivot accel (from M[h,arm] and J6^+ e_x). Hinge
# frictionloss is NOT in the linear model (CLAUDE.md "LQR CATCH FIXED": frictionloss hides
# the instability from a linearizer) -- the closed-loop MuJoCo checks keep it.
PEND_B_PER_A = 8.393588797515447       # phidd per (m/s^2) of world-X pivot accel, at inverted
PEND_C_DAMP = 0.0001 / 0.00023746980581744643


def pendulum_discrete(omega: float = OMEGA, b: float = PEND_B_PER_A, c: float = PEND_C_DAMP,
                      dt: float = CONTROL_DT):
    from scipy.linalg import expm
    A = np.array([[0.0, 1.0], [omega ** 2, -c]])
    B = np.array([[0.0], [b]])
    M = np.zeros((3, 3)); M[:2, :2] = A; M[:2, 2:] = B
    E = expm(M * dt)
    return E[:2, :2], E[:2, 2:]


def fit_ct_model(frf: list[dict], key: str = "eq", *, d_steps_grid=range(0, 6)) -> dict:
    """Fit G(s) = k (1 + s/z) / (1 + 2 zeta s/wn + s^2/wn^2) * exp(-s d dt) to FRF points
    (complex least squares, relative error), d an integer number of 2 ms steps (grid).
    ``frf`` items: {"omega", "gain_<key>", "phase_<key>_deg"}."""
    from scipy.optimize import least_squares
    w = np.array([f["omega"] for f in frf])
    g = np.array([f[f"gain_{key}"] * np.exp(1j * math.radians(f[f"phase_{key}_deg"])) for f in frf])

    def model(p, d, ww):
        k, z, zeta, wn = p
        s = 1j * ww
        return k * (1 + s / z) / (1 + 2 * zeta * s / wn + (s / wn) ** 2) * np.exp(-s * d * CONTROL_DT)

    best = None
    for d in d_steps_grid:
        def res(p):
            e = (model(p, d, w) - g) / np.abs(g)
            return np.concatenate([e.real, e.imag])
        for z0 in (10.0, 30.0, 100.0):
            for wn0 in (15.0, 30.0, 60.0):
                try:
                    r = least_squares(res, [1.0, z0, 0.7, wn0],
                                      bounds=([0.1, 1.0, 0.05, 2.0], [3.0, 1e4, 5.0, 1e3]))
                except Exception:
                    continue
                c = float(np.sum(r.fun ** 2))
                if best is None or c < best["cost"]:
                    best = {"cost": c, "p": r.x.tolist(), "d": int(d)}
    k, z, zeta, wn = best["p"]
    fit = model(best["p"], best["d"], w)
    best.update({"k": k, "z": z, "zeta": zeta, "wn": wn,
                 "max_rel_err": float(np.max(np.abs(fit - g) / np.abs(g))),
                 "points": [{"omega": float(ww), "meas_gain": float(abs(gg)),
                             "meas_phase_deg": float(np.degrees(np.angle(gg))),
                             "fit_gain": float(abs(ff)),
                             "fit_phase_deg": float(np.degrees(np.angle(ff)))}
                            for ww, gg, ff in zip(w, g, fit)]})
    return best


def ct_to_discrete(fit: dict, *, gain_scale: float = 1.0, extra_delay: int = 0) -> dict:
    """ZOH-discretise the rational part; the delay becomes d = fit d + extra_delay steps.
    Returns {"a": [a1, a2], "b": [b0, b1, b2], "d": d} for
    y[k] = -a1 y[k-1] - a2 y[k-2] + b0 u[k-d] + b1 u[k-d-1] + b2 u[k-d-2]."""
    from scipy.signal import cont2discrete
    k, z, zeta, wn = fit["k"], fit["z"], fit["zeta"], fit["wn"]
    num = [k * gain_scale / z, k * gain_scale]
    den = [1.0 / wn ** 2, 2 * zeta / wn, 1.0]
    nd, dd, _ = cont2discrete((num, den), CONTROL_DT, method="zoh")
    nd = np.atleast_1d(np.squeeze(nd)); dd = np.atleast_1d(np.squeeze(dd))
    nd = nd / dd[0]; dd = dd / dd[0]
    b = list(np.pad(nd, (3 - len(nd), 0))[-3:])   # coefficients of z^0, z^-1, z^-2
    return {"a": [float(dd[1]), float(dd[2])], "b": [float(v) for v in b],
            "d": int(fit["d"]) + int(extra_delay)}


def build_augmented(models: dict, *, meas_delay: int = 0, omega: float = OMEGA,
                    b_pend: float = PEND_B_PER_A):
    """Discrete closed-loop-ready model, 2 ms step, from two inner-loop models sharing u:
    ``models["site"]`` (u -> TCP world-X accel: drives the cart x, v the LQR reads) and
    ``models["eq"]`` (u -> equivalent pivot accel the hinge feels: drives phi). Each is
    {"a": [a1, a2], "b": [b0, b1, b2], "d": d} (see ``ct_to_discrete``).

    State z = [x, v, phi, phid, ys[k-1], ys[k-2], ye[k-1], ye[k-2], u[k-1..k-D],
               phi[k-1..k-m], phid[k-1..k-m]].
    y = [x, v, phi[k-m], phid[k-m]]: cart state current (sim reads TCP truth); encoder chain
    as a pure m-step delay (order-2 LS slope is unbiased at the newest sample).
    Returns (A, B, C, idx)."""
    D = max(max(int(models[k]["d"]) + 2 for k in ("site", "eq")), 1)
    m = int(meas_delay)
    idx = {"ys1": 4, "ys2": 5, "ye1": 6, "ye2": 7, "u0": 8, "D": D, "m": m,
           "ph0": 8 + D, "pd0": 8 + D + m}
    n = 8 + D + 2 * m
    A = np.zeros((n, n)); B = np.zeros((n, 1))

    def row(mod, i1, i2):
        ra = np.zeros(n); rb = 0.0
        ra[i1] = -mod["a"][0]; ra[i2] = -mod["a"][1]
        for j, coef in enumerate(mod["b"]):
            lag = int(mod["d"]) + j
            if lag == 0:
                rb += coef
            else:
                ra[idx["u0"] + lag - 1] += coef
        return ra, rb

    rs, bs = row(models["site"], idx["ys1"], idx["ys2"])
    re_, be = row(models["eq"], idx["ye1"], idx["ye2"])
    dt = CONTROL_DT
    Ap, Bp = pendulum_discrete(omega, b_pend)
    A[0, 0] = 1.0; A[0, 1] = dt
    A[1, 1] = 1.0; A[1, :] += dt * rs; B[1, 0] += dt * bs
    A[2:4, 2:4] = Ap
    A[2:4, :] += Bp @ re_[None, :]; B[2:4, 0] += Bp[:, 0] * be
    A[idx["ys1"], :] = rs; B[idx["ys1"], 0] = bs; A[idx["ys2"], idx["ys1"]] = 1.0
    A[idx["ye1"], :] = re_; B[idx["ye1"], 0] = be; A[idx["ye2"], idx["ye1"]] = 1.0
    B[idx["u0"], 0] = 1.0
    for j in range(2, D + 1):
        A[idx["u0"] + j - 1, idx["u0"] + j - 2] = 1.0
    for j in range(1, m + 1):
        if j == 1:
            A[idx["ph0"], 2] = 1.0; A[idx["pd0"], 3] = 1.0
        else:
            A[idx["ph0"] + j - 1, idx["ph0"] + j - 2] = 1.0
            A[idx["pd0"] + j - 1, idx["pd0"] + j - 2] = 1.0
    C = np.zeros((4, n))
    C[0, 0] = 1.0; C[1, 1] = 1.0
    if m == 0:
        C[2, 2] = 1.0; C[3, 3] = 1.0
    else:
        C[2, idx["ph0"] + m - 1] = 1.0; C[3, idx["pd0"] + m - 1] = 1.0
    return A, B, C, idx


def closed_loop(A, B, C, K):
    K = np.asarray(K, dtype=np.float64).reshape(1, 4)
    return A - B @ K @ C


def spectral_radius(M) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(M))))


def initial_state(idx: dict, n: int, *, x=0.0, v=0.0, phi=0.0, phid=0.0) -> np.ndarray:
    """Cart moving at v with no accel; encoder delay lines filled with the constant-velocity
    past of phi."""
    z = np.zeros(n)
    z[0] = x; z[1] = v; z[2] = phi; z[3] = phid
    for j in range(1, idx["m"] + 1):
        z[idx["ph0"] + j - 1] = phi - phid * CONTROL_DT * j
        z[idx["pd0"] + j - 1] = phid
    return z


# Design scenario set: actuation delay 2..5 steps (the delay-3 fit + pure extra delay: the
# real delay sits INSIDE the OSC loop, where it costs less phase than at the input, so this
# is conservative), measurement (encoder) delay 0..5 steps (latency 0..8 ms + up to ~1.5 ms
# sample age/jitter), inner-loop gain scale (describing-function gain loss to arm stiction:
# measured 0.3-0.45 at 4-8 m/s^2 vs 0.67-0.78 frictionless, see identify.json).
DESIGN_ACT_DELAYS = (2, 3, 4, 5)
DESIGN_MEAS_DELAYS = (0, 1, 2, 3, 4, 5)
DESIGN_GAIN_SCALES = (0.4, 0.7, 1.0, 1.2)
# Initial conditions for the linear rollouts: C1-type arrivals (moving cart) + placed starts.
DESIGN_ICS = (
    dict(x=0.0, v=-0.41, phi=0.0855, phid=0.16),
    dict(x=0.0, v=-0.41, phi=-0.0855, phid=-0.16),
    dict(x=0.0, v=0.41, phi=0.0855, phid=0.16),
    dict(x=0.0, v=0.41, phi=-0.0855, phid=-0.16),
    dict(x=0.0, v=-0.41, phi=-0.076, phid=1.87),
    dict(x=0.0, v=0.0, phi=0.05, phid=0.0),
    dict(x=0.0, v=0.0, phi=-0.10, phid=1.08),
)
V_LIMIT_MPS = 0.85      # |qd| > 3 rad/s trips at ~1.0 m/s cart speed at this pose (CLAUDE.md)
X_LIMIT_M = 0.25        # config envelopes max_drive_travel_m


def design_scenarios(fits: dict, *, act_delays=DESIGN_ACT_DELAYS, meas_delays=DESIGN_MEAS_DELAYS,
                     gain_scales=DESIGN_GAIN_SCALES):
    """(label, A, B, C, idx) per (actuation delay, meas delay, gain scale); ``fits`` =
    {"site": fit_ct_model(...), "eq": ...} identified AT actuation delay 3."""
    out = []
    for dact in act_delays:
        for m in meas_delays:
            for gs in gain_scales:
                models = {k: ct_to_discrete(fits[k], gain_scale=gs, extra_delay=dact - 3)
                          for k in ("site", "eq")}
                A, B, C, idx = build_augmented(models, meas_delay=m)
                out.append((f"act{dact}_meas{m}_g{gs}", A, B, C, idx))
    return out


def design_objective(K, scen, *, a_max: float, v_max: float = 1.0, rollout_steps: int = 1500,
                     rollout_subset=None, details: bool = False):
    """worst-case spectral radius over the scenario set + penalties from saturated linear
    rollouts (a and v_ref clipped as in Goal1Cascade) from DESIGN_ICS on a subset of
    scenarios. Lower is better; rho >= 1 anywhere is heavily penalised."""
    rhos = [spectral_radius(closed_loop(A, B, C, K)) for _, A, B, C, _ in scen]
    rho_w = max(rhos)
    f = rho_w
    if rho_w >= 1.0:
        f += 10.0 + 10.0 * (rho_w - 1.0)
        return (f, {"rho_worst": rho_w, "rho_all": rhos}) if details else f
    sub = scen if rollout_subset is None else [scen[i] for i in rollout_subset]
    pen = 0.0
    worst = {"u": 0.0, "v": 0.0, "x": 0.0, "phi": 0.0, "final_phi": 0.0}
    Kr = np.asarray(K, dtype=np.float64).reshape(1, 4)
    for lab, A, B, C, idx in sub:
        Z = np.stack([initial_state(idx, A.shape[0], **ic) for ic in DESIGN_ICS], 1)
        tv = Z[1].copy()                          # cascade reference velocity, carried in
        KC = (Kr @ C)[0]
        pu = np.zeros(Z.shape[1]); pv = pu.copy(); px = pu.copy(); pp = pu.copy()
        for _ in range(rollout_steps):
            u = np.clip(-(KC @ Z), -a_max, a_max)
            # v_max clip on the integrated reference: the part of u that would push |tv|
            # past v_max is not realised (Goal1Cascade clips target_x_vel).
            tv_new = np.clip(tv + u * CONTROL_DT, -v_max, v_max)
            u = (tv_new - tv) / CONTROL_DT
            tv = tv_new
            pu = np.maximum(pu, np.abs(u))
            Z = A @ Z + np.outer(B[:, 0], u)
            pv = np.maximum(pv, np.abs(Z[1])); px = np.maximum(px, np.abs(Z[0]))
            pp = np.maximum(pp, np.abs(Z[2]))
            if np.any(pp > 3.0) or not np.all(np.isfinite(Z)):
                break
        fin = np.abs(Z[2])
        bad = (pp > 3.0) | ~np.isfinite(fin)
        fin = np.where(bad, 3.0, fin)
        worst["u"] = max(worst["u"], float(pu.max())); worst["v"] = max(worst["v"], float(pv.max()))
        worst["x"] = max(worst["x"], float(px.max())); worst["phi"] = max(worst["phi"], float(pp.max()))
        worst["final_phi"] = max(worst["final_phi"], float(fin.max()))
        pen += float(np.sum(np.maximum(0.0, pv - V_LIMIT_MPS))) * 20.0
        pen += float(np.sum(np.maximum(0.0, px - X_LIMIT_M))) * 20.0
        pen += float(np.sum(np.maximum(0.0, fin - 0.01))) * 50.0
        pen += 20.0 * float(np.sum(bad))
    f += pen
    if details:
        return f, {"rho_worst": rho_w, "rho_all": rhos, "penalty": pen, "worst_peaks": worst}
    return f


DESIGN_K_BOUNDS = ((-150.0, 0.0), (-250.0, 0.0), (20.0, 2500.0), (0.0, 250.0))


def _rollout_subset(scen) -> list[int]:
    want = {"act3_meas1_g1.0", "act5_meas5_g0.4", "act2_meas0_g1.2", "act4_meas3_g0.7",
            "act5_meas5_g1.2", "act2_meas0_g0.4"}
    return [i for i, s in enumerate(scen) if s[0] in want]


def identified_fits(identify_json: Path, case: str = "tuned_v2_fs0.01|delay3",
                    min_amp_frac: float = 0.99) -> dict:
    """Continuous fits of u->a_site and u->a_eq from the single-sine FRF points at the
    largest amplitude per frequency (omega >= 5 rad/s)."""
    ident = json.loads(Path(identify_json).read_text())
    frf = ident["cases"][case]["frf"]
    byw = {}
    for f in frf:
        if f["omega"] < 4.9 or f["guard"] is not None:
            continue
        if f["omega"] not in byw or f["amp"] > byw[f["omega"]]["amp"]:
            byw[f["omega"]] = f
    pts = [byw[w] for w in sorted(byw)]
    return {"site": fit_ct_model(pts, "site"), "eq": fit_ct_model(pts, "eq"), "case": case}


def cmd_design(a) -> int:
    import functools
    from scipy.optimize import differential_evolution
    fits = identified_fits(a.identify_json, a.case)
    for k in ("site", "eq"):
        f = fits[k]
        print(f"fit {k}: k={f['k']:.3f} z={f['z']:.2f} zeta={f['zeta']:.3f} wn={f['wn']:.2f} "
              f"d={f['d']} max_rel_err={f['max_rel_err']:.3f}")
    scen = design_scenarios(fits)
    sub = _rollout_subset(scen)
    old = bundle_lqr()
    f_old, det_old = design_objective(old["K"], scen, a_max=a.a_max, rollout_subset=sub,
                                      details=True)
    print(f"old K: f={f_old:.4f} rho_worst={det_old['rho_worst']:.5f}")
    obj = functools.partial(design_objective, scen=scen, a_max=a.a_max, rollout_subset=sub,
                            rollout_steps=a.rollout_steps)
    res = differential_evolution(obj, DESIGN_K_BOUNDS, maxiter=a.maxiter, popsize=a.popsize,
                                 seed=a.seed, tol=1e-7, polish=True, workers=a.workers,
                                 updating="deferred" if a.workers != 1 else "immediate")
    K = [float(v) for v in res.x]
    f_new, det = design_objective(K, scen, a_max=a.a_max, rollout_subset=sub, details=True)
    rho_tab = {s[0]: r for s, r in zip(scen, det["rho_all"])}
    print(f"new K = {K}  f={f_new:.4f} rho_worst={det['rho_worst']:.5f} "
          f"penalty={det.get('penalty')} peaks={det.get('worst_peaks')}")
    g1sim.write_output_json(a.output_json, {
        "case": a.case, "fits": fits, "a_max": a.a_max, "K": K, "f": f_new, "details": det,
        "rho_by_scenario": rho_tab, "old_K": old["K"], "old_f": f_old,
        "old_rho_by_scenario": {s[0]: r for s, r in zip(scen, det_old["rho_all"])},
        "scenario_set": {"act_delays": DESIGN_ACT_DELAYS, "meas_delays": DESIGN_MEAS_DELAYS,
                         "gain_scales": DESIGN_GAIN_SCALES, "ics": DESIGN_ICS,
                         "v_limit": V_LIMIT_MPS, "x_limit": X_LIMIT_M},
        "de": {"maxiter": a.maxiter, "popsize": a.popsize, "seed": a.seed, "nfev": int(res.nfev)}})
    return 0


# ------------------------------------------------------------------------------------
# 3b. MuJoCo-in-the-loop refinement of the 4-gain K (option (a) of the WP: the cascade only
#     takes a 4-state K, so the augmented-state optimum is approached by optimising the 4
#     gains directly in closed-loop sim under the real conditions).
# ------------------------------------------------------------------------------------

# (start, actuation delay, encoder latency ms). C1-type arrivals: phi ~ 5 deg, |s| ~ 1,
# cart moving +-0.41 m/s in both relative signs; plus placed starts.
SEARCH_SCENARIOS = (
    ({"phi_up_rad": 0.05, "thetadot": 0.0}, 3, 2.0),
    ({"phi_up_rad": -0.05, "thetadot": 0.0}, 4, 6.0),
    ({"phi_up_rad": 0.0855, "thetadot": 0.16, "cart_vel_mps": -0.41}, 3, 2.0),
    ({"phi_up_rad": -0.0855, "thetadot": -0.16, "cart_vel_mps": 0.41}, 4, 6.0),
    ({"phi_up_rad": 0.0855, "thetadot": 0.16, "cart_vel_mps": 0.41}, 2, 8.0),
    ({"phi_up_rad": -0.0855, "thetadot": -0.16, "cart_vel_mps": -0.41}, 3, 4.0),
    ({"phi_up_rad": -0.076, "thetadot": 1.87, "cart_vel_mps": -0.41}, 4, 2.0),
    ({"phi_up_rad": 0.0, "thetadot": 0.8, "cart_vel_mps": 0.0}, 2, 6.0),
)
# Placed-inverted only (arm at rest): the minimum a bundle K must do.
SEARCH_SCENARIOS_PLACED = (
    ({"phi_up_rad": 0.05, "thetadot": 0.0}, 3, 2.0),
    ({"phi_up_rad": -0.05, "thetadot": 0.0}, 4, 6.0),
    ({"phi_up_rad": 0.08, "thetadot": -0.5}, 2, 4.0),
    ({"phi_up_rad": -0.03, "thetadot": 0.6}, 3, 8.0),
)
SCENARIO_SETS = {"full": SEARCH_SCENARIOS, "placed": SEARCH_SCENARIOS_PLACED}


def search_cost(params, *, hold_s: float = 3.0, frictionloss_scale: float = 1.0,
                scenarios=SEARCH_SCENARIOS, v_max: float = 1.0, return_rows: bool = False,
                config=TUNED_V2):
    """Mean over scenarios of a catch score (lower is better), single process."""
    K = [float(v) for v in params[:4]]
    a_max = float(params[4]) if len(params) > 4 else 9.99
    rig = g1sim._rig()
    total = 0.0
    rows = []
    for i, (st, d, lat) in enumerate(scenarios):
        job = catch_job(tag=f"s{i}", config=config, delay=d, K=K, a_max=a_max, v_max=v_max,
                        start=st, encoder=encoder_cfg(lat), seed=i, hold_s=hold_s)
        job.pop("tag")
        r = g1sim.run_goal1_cascade_sim(
            rig["model"], hanging_angle=rig["hanging_angle"],
            inverted_angle=rig["inverted_angle"], constants=rig["constants"],
            arm_q=rig["arm_q"], frictionloss_scale=frictionloss_scale, **job)
        frac = r["hold_duration_s"] / hold_s
        c = (1.0 - frac) * 5.0                                  # fell / tripped early
        c += min(r["final_abs_phi_rad"], 1.0) * 3.0
        c += min(r["max_abs_phi_after_switch_rad"], 1.0)
        if r["guard_fired"]:
            c += 2.0
        c += max(0.0, r["envelope"]["max_abs_x_dev_m"] - 0.2) * 5.0
        total += c
        rows.append({"start": st, "delay": d, "lat": lat, "cost": c,
                     "held": bool(r["held"]), "final_phi": r["final_abs_phi_rad"],
                     "max_phi": r["max_abs_phi_after_switch_rad"], "guard": r["guard_reason"]})
    total /= len(scenarios)
    return (total, rows) if return_rows else total


def cmd_search(a) -> int:
    import functools
    from scipy.optimize import differential_evolution
    lo = json.loads(a.lower); hi = json.loads(a.upper)
    bounds = list(zip(lo, hi))
    scen = SCENARIO_SETS[a.scenario_set]
    obj = functools.partial(search_cost, hold_s=a.hold_s, frictionloss_scale=a.frictionloss_scale,
                            scenarios=scen, config=Path(a.config))
    x0 = None if a.x0 is None else np.asarray(json.loads(a.x0), dtype=float)
    hist = []

    def cb(xk, convergence=None):
        hist.append([float(v) for v in xk])
        print("gen best", [round(float(v), 3) for v in xk], flush=True)

    res = differential_evolution(obj, bounds, maxiter=a.maxiter, popsize=a.popsize, seed=a.seed,
                                 tol=1e-6, polish=False, workers=a.workers, x0=x0,
                                 updating="deferred", callback=cb, init="sobol")
    best = [float(v) for v in res.x]
    f, rows = search_cost(best, hold_s=a.hold_s, frictionloss_scale=a.frictionloss_scale,
                          scenarios=scen, return_rows=True, config=Path(a.config))
    print("best", best, "f", f)
    for r in rows:
        print("  ", r)
    g1sim.write_output_json(a.output_json, {"best": best, "f": f, "rows": rows, "bounds": bounds,
                                            "hist": hist, "nfev": int(res.nfev),
                                            "hold_s": a.hold_s,
                                            "frictionloss_scale": a.frictionloss_scale,
                                            "scenario_set": a.scenario_set, "scenarios": scen,
                                            "config": str(a.config)})
    return 0


# Inner-loop change that restores the catch with the UNCHANGED bundle K (bisected 2026-12-03,
# from tuned_v2 toward the old friction_ff config, old K, delay 3, encoder 2 ms):
#   * kd_x 20.636 -> 40  is REQUIRED (kp_x 368 vs 400 is irrelevant: kp_x-only revert holds,
#     kd_x-only revert falls);
#   * lambda_diagonal_shaping true -> false  AND  soft y/z (kp_y/kd_y 2800/18.6 -> 80/15,
#     kp_z/kd_z 2369/30.6 -> 120/20) are required TOGETHER (either alone falls);
#   * controller friction_feedforward is NOT required (kept false, per the 2026-12-03 ruling);
#   * rot/posture/kd_joint gains of tuned_v2 are kept.
# These are the OSC config's own fields; the cascade is untouched.
CANDIDATE_GAIN_OVERRIDES = {"kp_x": 400.0, "kd_x": 40.0, "kp_y": 80.0, "kd_y": 15.0,
                            "kp_z": 120.0, "kd_z": 20.0}
CANDIDATE_CONTROLLER_OVERRIDES = {"lambda_diagonal_shaping": False}


def write_candidate_config(out_path: Path, src: Path = TUNED_V2) -> Path:
    """Write tuned_v2 + CANDIDATE_* overrides as a SIM-ONLY yaml (the ``hardware`` section is
    removed so no real-arm entry point can load it as-is). Verified by re-parsing."""
    import yaml
    from controller_core.x_axis_cartesian_impedance import CartesianImpedanceConfig
    d = yaml.safe_load(Path(src).read_text())
    d["controller"]["gains"].update(CANDIDATE_GAIN_OVERRIDES)
    d["controller"].update(CANDIDATE_CONTROLLER_OVERRIDES)
    d.pop("hardware", None)
    header = (f"# SIM-ONLY WP6 candidate (2026-12-03): {Path(src).name} + inner-loop overrides\n"
              f"# gains {CANDIDATE_GAIN_OVERRIDES}, controller {CANDIDATE_CONTROLLER_OVERRIDES}.\n"
              f"# Generated by tools/diagnostics/goal1_lqr_tuned_v2.py::write_candidate_config;\n"
              f"# hardware section removed on purpose. Not real-arm validated.\n")
    Path(out_path).write_text(header + yaml.safe_dump(d, sort_keys=False), encoding="utf-8")
    c = CartesianImpedanceConfig.from_controller_yaml_section(
        yaml.safe_load(Path(out_path).read_text())["controller"])
    g = c.gains if hasattr(c, "gains") else c
    for k, v in CANDIDATE_GAIN_OVERRIDES.items():
        assert abs(float(getattr(g, k)) - v) < 1e-12, (k, getattr(g, k))
    assert c.lambda_diagonal_shaping is False and c.friction_feedforward is False
    return Path(out_path)


def write_bundle(out_path: Path, *, K, a_max: float, v_max: float, s_switch: float,
                 phi_switch_max_rad: float, provenance: str, switch_provenance: str,
                 validation: dict | None = None, src: Path = BUNDLE) -> dict:
    """Copy ``src`` and replace ONLY the lqr and switch blocks (plus a top-level note)."""
    b = json.loads(Path(src).read_text())
    b["lqr"] = {"K": [float(k) for k in K], "a_max": float(a_max), "v_max": float(v_max),
                "provenance": provenance}
    b["switch"] = {"s_switch": float(s_switch), "phi_switch_max_rad": float(phi_switch_max_rad),
                   "provenance": switch_provenance}
    b["source"] = (f"{b.get('source', '')} | lqr/switch re-solved by "
                   f"tools/diagnostics/goal1_lqr_tuned_v2.py (WP6, 2026-12-03) for "
                   f"config/ur5e_real_pendulum_goal1_osc_tuned_v2.yaml + actuation delay; "
                   f"everything else copied unchanged from {Path(src).name}")
    if validation is not None:
        b["lqr_validation_tuned_v2"] = validation
    Path(out_path).write_text(json.dumps(b, indent=2) + "\n", encoding="utf-8")
    return b


# ------------------------------------------------------------------------------------
# 4. envelope (MuJoCo) + e2e flip_hold
# ------------------------------------------------------------------------------------

def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    from scipy.stats import beta
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def envelope_jobs(*, label: str, K, a_max: float, v_max: float, config: Path, delay: int,
                  latency_ms: float | None, phi_deg, thetadot, cart_vel, seed: int = 0,
                  hold_s: float = 4.0, k_zero: bool = True) -> list[dict]:
    jobs = []
    for pd in phi_deg:
        for td in thetadot:
            for cv in cart_vel:
                st = {"phi_up_rad": math.radians(pd), "thetadot": float(td),
                      "cart_vel_mps": float(cv)}
                tag = f"{label}|d{delay}|lat{latency_ms}|phi{pd}|td{td}|v{cv}"
                jobs.append(catch_job(tag=tag + "|K", config=config, delay=delay, K=K,
                                      a_max=a_max, v_max=v_max, start=st,
                                      encoder=encoder_cfg(latency_ms), seed=seed, hold_s=hold_s))
                if k_zero:
                    jobs.append(catch_job(tag=tag + "|K0", config=config, delay=delay,
                                          K=[0, 0, 0, 0], a_max=a_max, v_max=v_max, start=st,
                                          encoder=encoder_cfg(latency_ms), seed=seed,
                                          hold_s=hold_s))
    return jobs


def cmd_envelope(a) -> int:
    K = json.loads(a.K)
    jobs = []
    for d in a.delays:
        for lat in a.latencies:
            jobs += envelope_jobs(label=a.label, K=K, a_max=a.a_max, v_max=a.v_max,
                                  config=a.config, delay=d,
                                  latency_ms=None if lat < 0 else lat,
                                  phi_deg=a.phi_deg, thetadot=a.thetadot,
                                  cart_vel=a.cart_vel, hold_s=a.hold_s,
                                  k_zero=not a.no_k_zero)
    for j in jobs:
        j["frictionloss_scale"] = float(a.frictionloss_scale)
    t0 = _time.time()
    res = run_jobs(jobs, a.workers)
    rows = [summarize(r) for r in res]
    by = {}
    for r in rows:
        key = "|".join(r["tag"].split("|")[:3])
        kk = r["tag"].split("|")[-1]
        by.setdefault(key, {"K": [0, 0], "K0": [0, 0]})
        by[key][kk][0] += int(r["captured"]); by[key][kk][1] += 1
    for key, v in by.items():
        print(f"{key}: K captured {v['K'][0]}/{v['K'][1]}   K=0 captured {v['K0'][0]}/{v['K0'][1]}")
    g1sim.write_output_json(a.output_json, {"K": K, "a_max": a.a_max, "v_max": a.v_max,
                                            "config": str(a.config), "rows": rows,
                                            "frictionloss_scale": a.frictionloss_scale,
                                            "summary": by, "wall_s": _time.time() - t0})
    return 0


def cmd_e2e(a) -> int:
    pk = g1sim.params_bundle_kwargs(a.bundle)
    run_kw, est = g1sim.split_bundle_kwargs(pk)
    run_kw.pop("damp", None)
    enc = g1sim._enc("realistic", latency_ms=a.latency_ms,
                     ls_n=None if est is None else est["n"],
                     ls_order=None if est is None else est["order"])
    jobs = [dict(tag=f"e2e_seed{s}", mode="flip_hold", encoder=enc, seed=s,
                 duration_s=a.duration_s, hold_s=a.hold_s, config_path=Path(a.config),
                 actuation_delay_steps=a.delay, guard_profile="workspace",
                 frictionloss_scale=float(a.frictionloss_scale), **run_kw)
            for s in range(a.seeds)]
    if a.zero_k:
        for j in jobs:
            j["K"] = [0.0, 0.0, 0.0, 0.0]
    t0 = _time.time()
    res = run_jobs(jobs, a.workers)
    k = sum(bool(r["flip_and_hold"]) for r in res)
    strict = sum(bool(r["flip_and_hold"] and r["final_abs_phi_rad"] <= CAPTURE_FINAL_PHI_RAD)
                 for r in res)
    sw = sum(bool(r["switched"]) for r in res)
    lo, hi = clopper_pearson(k, len(res))
    print(f"switched {sw}/{len(res)}  flip_and_hold {k}/{len(res)}  95% CI [{lo:.3f}, {hi:.3f}]"
          f"  strict(final|phi|<=0.05) {strict}/{len(res)}")
    for r in res:
        s = r["switch"]
        print(f"  {r['tag']}: fh={r['flip_and_hold']} guard={r['guard_reason']} "
              f"max|phi|={r['max_abs_phi_after_switch_rad']:.3f} final={r['final_abs_phi_rad']:.3f}"
              f" sw_t={None if s is None else round(s['t_s'], 2)} "
              f"|s|={None if s is None else round(abs(s['unstable_mode_s']), 3)}")
    g1sim.write_output_json(a.output_json, {
        "bundle": str(a.bundle), "config": str(a.config), "delay": a.delay,
        "latency_ms": a.latency_ms, "frictionloss_scale": a.frictionloss_scale,
        "zero_k": bool(a.zero_k), "n": len(res), "n_switched": sw, "n_flip_and_hold": k,
        "n_strict": strict, "ci95": [lo, hi], "results": res, "wall_s": _time.time() - t0})
    return 0


# ------------------------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("diagnose")
    d.add_argument("--bundle", type=Path, default=BUNDLE)
    d.add_argument("--K", type=str, default=None, help="JSON list of 4 gains (override)")
    d.add_argument("--a-max", type=float, default=None)
    d.add_argument("--delays", type=int, nargs="+", default=[0, 3])
    d.add_argument("--hold-s", type=float, default=4.0)
    d.add_argument("--workers", type=int, default=4)
    d.add_argument("--output-json", type=Path, default=None)
    i = sub.add_parser("identify")
    i.add_argument("--delays", type=int, nargs="+", default=[0, 3])
    i.add_argument("--workers", type=int, default=4)
    i.add_argument("--output-json", type=Path, default=None)
    g = sub.add_parser("design")
    g.add_argument("--identify-json", type=Path, required=True)
    g.add_argument("--case", default="tuned_v2_fs0.01|delay3")
    g.add_argument("--a-max", type=float, default=9.99)
    g.add_argument("--rollout-steps", type=int, default=1500)
    g.add_argument("--maxiter", type=int, default=60)
    g.add_argument("--popsize", type=int, default=20)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--workers", type=int, default=4)
    g.add_argument("--output-json", type=Path, required=True)
    s = sub.add_parser("search")
    s.add_argument("--lower", default="[-80, -120, 50, 0, 2.0]")
    s.add_argument("--upper", default="[0, 0, 1500, 150, 10.0]")
    s.add_argument("--x0", default=None)
    s.add_argument("--hold-s", type=float, default=3.0)
    s.add_argument("--frictionloss-scale", type=float, default=1.0)
    s.add_argument("--scenario-set", choices=sorted(SCENARIO_SETS), default="full")
    s.add_argument("--config", type=Path, default=TUNED_V2)
    s.add_argument("--maxiter", type=int, default=25)
    s.add_argument("--popsize", type=int, default=8)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--output-json", type=Path, required=True)
    e = sub.add_parser("envelope")
    e.add_argument("--label", default="K")
    e.add_argument("--K", type=str, required=True)
    e.add_argument("--a-max", type=float, required=True)
    e.add_argument("--v-max", type=float, default=1.0)
    e.add_argument("--config", type=Path, default=TUNED_V2)
    e.add_argument("--delays", type=int, nargs="+", default=[3])
    e.add_argument("--latencies", type=float, nargs="+", default=[2.0],
                   help="encoder latency ms; negative = truth sensing")
    e.add_argument("--phi-deg", type=float, nargs="+", default=[-10, -5, 0, 5, 10])
    e.add_argument("--thetadot", type=float, nargs="+", default=[-1.0, 0.0, 1.0])
    e.add_argument("--cart-vel", type=float, nargs="+", default=[0.0])
    e.add_argument("--hold-s", type=float, default=4.0)
    e.add_argument("--no-k-zero", action="store_true")
    e.add_argument("--workers", type=int, default=4)
    e.add_argument("--output-json", type=Path, required=True)
    e.add_argument("--frictionloss-scale", type=float, default=1.0)
    f = sub.add_parser("e2e")
    f.add_argument("--bundle", type=Path, required=True)
    f.add_argument("--config", type=Path, default=TUNED_V2)
    f.add_argument("--delay", type=int, default=3)
    f.add_argument("--latency-ms", type=float, default=2.0)
    f.add_argument("--seeds", type=int, default=50)
    f.add_argument("--duration-s", type=float, default=30.0)
    f.add_argument("--hold-s", type=float, default=4.0)
    f.add_argument("--zero-k", action="store_true", help="K=0 counterfactual")
    f.add_argument("--frictionloss-scale", type=float, default=1.0,
                   help="arm-joint frictionloss scale (0.01 ~ friction fully compensated, a proxy "
                        "for the real arm's UR friction_comp, which the sim does not model)")
    f.add_argument("--workers", type=int, default=4)
    f.add_argument("--output-json", type=Path, required=True)
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    return {"diagnose": cmd_diagnose, "identify": cmd_identify, "design": cmd_design,
            "search": cmd_search, "envelope": cmd_envelope,
            "e2e": cmd_e2e}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
