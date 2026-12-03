#!/usr/bin/env python3
"""Derive an empirical noise model for CartesianMoveMonitor's TCP speed/accel
estimate from a stationary state capture (tools/ur5e_capture_state_noise.py).

The robot was stationary and commanding nothing for the whole capture, so
every consecutive-sample step_m/speed_mps/accel_mps2 computed here is, by
construction, exactly what the guard sees with zero real motion -- the
guard's own false-positive noise floor, from thousands of real samples
instead of the ~1-5 real samples available per live hardware trial.

Reuses hardware/safety.py's exact formulas (not a reimplementation) so this
is guaranteed consistent with what CartesianMoveMonitor.check() actually
computes: step_m = ||pos_i - pos_{i-1}||, speed_mps = step_m / dt_s,
accel_mps2 = |speed_i - speed_{i-1}| / dt_s. dt_s here is the REAL measured
elapsed time between consecutive samples (capture rows carry their own
t_s timestamps) -- the ideal case the max(dt_s, measured) fix in
CartesianMoveMonitor approximates when real timing isn't directly known.

Example:
  python tools/analyze_state_noise_capture.py \
    outputs/hardware_state_noise/capture_20260728_154018.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from _bootstrap import ensure_repo_root

ensure_repo_root()


def load_rows(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def compute_guard_quantities(rows: list[dict], *, gap: int = 1, alpha: float = 1.0) -> dict:
    """step_m/speed_mps/accel_mps2 for every consecutive pair, using each
    pair's own real measured dt (t_s[i] - t_s[i-1]) -- ground truth, no
    caller-supplied nominal dt_s involved at all.

    ``gap``/``alpha`` mirror ``hardware/safety.py``'s
    ``CartesianMoveLimits.accel_gap_cycles``/``speed_lowpass_alpha`` exactly
    (corrected-clock gap-window + EMA smoothing feeding the accel estimate;
    defaults gap=1/alpha=1.0 reproduce the original single-cycle,
    unfiltered accel_mps2 computation). This is a parallel, vectorized
    reimplementation of that same math (not a direct call into
    CartesianMoveMonitor, which drives its timing off wall-clock time, not
    a capture file's recorded timestamps) -- cross-checked against the live
    class in tests/hardware/test_analyze_state_noise_capture.py.
    """
    if gap < 1:
        raise ValueError("gap must be >= 1")
    if not (0.0 < alpha <= 1.0):
        raise ValueError("alpha must be in (0.0, 1.0]")

    t = row_times(rows)
    pos = np.array([r["tcp_pose"][:3] for r in rows], dtype=np.float64)

    dt = np.diff(t)
    if np.any(dt <= 0.0):
        raise ValueError("non-positive dt between consecutive samples -- capture rows out of order or duplicated")

    step_m = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    speed_mps = step_m / dt

    if gap == 1:
        gap_step_m = step_m
        gap_dt = dt
    else:
        gap_step_m = np.linalg.norm(pos[gap:] - pos[:-gap], axis=1)
        # corrected-clock span across `gap` real cycles, from cumulative dt.
        cum_t = np.concatenate([[0.0], np.cumsum(dt)])
        gap_dt = cum_t[gap:] - cum_t[:-gap]
    raw_gap_speed_mps = gap_step_m / gap_dt

    if alpha >= 1.0:
        gap_speed_mps = raw_gap_speed_mps
    else:
        gap_speed_mps = np.empty_like(raw_gap_speed_mps)
        gap_speed_mps[0] = raw_gap_speed_mps[0]
        for i in range(1, len(raw_gap_speed_mps)):
            gap_speed_mps[i] = alpha * raw_gap_speed_mps[i] + (1.0 - alpha) * gap_speed_mps[i - 1]

    # accel_i = |gap_speed_i - gap_speed_{i-1}| / (single-cycle real_dt at
    # the point gap_speed_i was formed) -- dt aligned to gap_speed's own
    # index: gap_speed[k] corresponds to sample index (gap + k) in the
    # original series, so its single-cycle dt is dt[gap + k - 1].
    accel_dt = dt[gap:]
    accel_mps2 = np.abs(np.diff(gap_speed_mps)) / accel_dt[: len(gap_speed_mps) - 1]

    return {
        "n_samples": len(rows),
        "n_dt": len(dt),
        "n_accel": len(accel_mps2),
        "dt_ms": dt * 1e3,
        "step_m": step_m,
        "speed_mps": speed_mps,
        "gap_speed_mps": gap_speed_mps,
        "accel_mps2": accel_mps2,
    }


def percentiles(x: np.ndarray, ps=(50, 90, 95, 99, 99.9, 99.99, 100)) -> dict:
    return {f"p{p}": float(np.percentile(x, p)) for p in ps}


def recommend_threshold(accel_mps2: np.ndarray, target_percentile: float) -> float:
    """The accel value the false-positive noise floor exceeds only
    (100 - target_percentile)% of the time, in this real capture."""
    return float(np.percentile(accel_mps2, target_percentile))


# ---------------------------------------------------------------------------
# Model-based estimator (tcp_rate_source: model), added 2026-12-03.
# ---------------------------------------------------------------------------
RATE_REASON_PREFIXES = ("|qd| >", "TCP speed", "TCP acceleration", "tcp_rate_source=model")


def row_times(rows: list[dict]) -> np.ndarray:
    """Per-row time: ``t_s`` (state-noise captures) or ``time_s`` (transport traces)."""
    key = "t_s" if "t_s" in rows[0] else "time_s"
    return np.array([r[key] for r in rows], dtype=np.float64)


def load_model_dynamics():
    """Local kinematic model (MuJoCo-backed; same J as ``local_pinocchio`` to ~1e-10)."""
    from hardware.local_dynamics import LocalMujocoDynamics

    return LocalMujocoDynamics()


def _rotvec_to_matrix(rotvec) -> np.ndarray:
    from controller_core.kinematics_utils import quat_to_rotmat, rotvec_to_quat_wxyz

    return quat_to_rotmat(rotvec_to_quat_wxyz(np.asarray(rotvec, dtype=np.float64)))


def _matrix_to_rotvec(rot) -> np.ndarray:
    from controller_core.kinematics_utils import rotmat_to_quat

    w, x, y, z = rotmat_to_quat(rot)
    if w < 0.0:
        w, x, y, z = -w, -x, -y, -z
    s = float(np.linalg.norm([x, y, z]))
    if s < 1e-12:
        return np.zeros(3)
    angle = 2.0 * np.arctan2(s, w)
    return np.array([x, y, z]) / s * angle


def model_kinematics(rows: list[dict], dyn) -> dict:
    """FK position and 6x6 Jacobian (rows: linear, angular) of the model's site at every row's q."""
    pos, jac = [], []
    for r in rows:
        p, _quat, J = dyn.fk_and_jacobian(np.asarray(r["q"], dtype=np.float64))
        pos.append(p)
        jac.append(J)
    return {"site_pos": np.array(pos), "jacobians": np.array(jac)}


def model_point_velocities(rows: list[dict], kin: dict, *, point_offset_tool=None) -> tuple[np.ndarray, np.ndarray]:
    """v_i = J_i[:3] qd_i + w_i x (R_tcp_i @ offset): the linear velocity of the point ``tcp_pose`` describes,
    with the tool-frame offset fixed from row 0 (as ``CartesianMoveMonitor.set_start`` does) unless given."""
    poses = np.array([r["tcp_pose"] for r in rows], dtype=np.float64)
    qd = np.array([r["qd"] for r in rows], dtype=np.float64)
    if point_offset_tool is None:
        point_offset_tool = _rotvec_to_matrix(poses[0, 3:]).T @ (poses[0, :3] - kin["site_pos"][0])
    point_offset_tool = np.asarray(point_offset_tool, dtype=np.float64)
    twist = np.einsum("nij,nj->ni", kin["jacobians"], qd)
    r_world = np.array([_rotvec_to_matrix(p[3:]) @ point_offset_tool for p in poses])
    return twist[:, :3] + np.cross(twist[:, 3:], r_world), point_offset_tool


def compute_model_guard_quantities(
    rows: list[dict],
    *,
    velocities: np.ndarray,
    gap: int = 1,
    alpha: float = 1.0,
    speed_alpha: float = 1.0,
) -> dict:
    """Vectorized mirror of ``CartesianMoveMonitor._check_model_rates``: speed = ||v|| (EMA ``speed_alpha``),
    accel = ||v_f[i] - v_f[i-gap]|| / (t[i] - t[i-gap]) with v_f the vector EMA'd by ``alpha``.
    Uses each row's own timestamp."""
    if gap < 1:
        raise ValueError("gap must be >= 1")
    t = row_times(rows)
    v = np.asarray(velocities, dtype=np.float64)
    speed = np.linalg.norm(v, axis=1)
    if speed_alpha < 1.0:
        for i in range(1, len(speed)):
            speed[i] = speed_alpha * speed[i] + (1.0 - speed_alpha) * speed[i - 1]
    v_f = v.copy()
    if alpha < 1.0:
        for i in range(1, len(v_f)):
            v_f[i] = alpha * v[i] + (1.0 - alpha) * v_f[i - 1]
    accel = np.linalg.norm(v_f[gap:] - v_f[:-gap], axis=1) / (t[gap:] - t[:-gap])
    return {"speed_mps": speed, "accel_mps2": accel, "velocity": v}


def replay_monitor(rows: list[dict], limits, *, kin: dict | None = None) -> dict:
    """Run the production ``CartesianMoveMonitor`` over recorded rows (row 0 = ``set_start``), with the
    monitor's wall clock replaced by the rows' own timestamps. Returns every rate-guard trip."""
    import types
    from unittest import mock

    from hardware.safety import CartesianMoveMonitor

    t = row_times(rows)
    model = limits.tcp_rate_source == "model"
    clock = {"ns": 0}
    fake_time = types.SimpleNamespace(monotonic_ns=lambda: clock["ns"])
    with mock.patch("hardware.safety.time", fake_time):
        mon = CartesianMoveMonitor(limits, jacobian_available=kin is not None)
        pose0 = np.asarray(rows[0]["tcp_pose"], dtype=np.float64)
        kwargs = {"model_reference_position": kin["site_pos"][0]} if model else {}
        mon.set_start(pose0, move_axis_index=0, **kwargs)
        trips = []
        for i in range(1, len(rows)):
            dt = float(t[i] - t[i - 1])
            clock["ns"] += int(round(dt * 1e9))
            r = rows[i]
            d = mon.check(
                q=r["q"], qd=r["qd"], tcp_pose=r["tcp_pose"], target_tcp_pose=pose0,
                orientation_error_rad=0.0, axis_target_moving=True, dt_s=max(dt, 1e-6),
                jacobian=kin["jacobians"][i] if (model and kin is not None) else None,
            )
            rate = [x for x in d.reasons if x.startswith(RATE_REASON_PREFIXES)]
            if rate:
                trips.append((i, float(t[i] - t[0]), rate))
    return {
        "n_cycles": len(rows) - 1,
        "n_trip_cycles": len(trips),
        "first_trip_t_s": trips[0][1] if trips else None,
        "first_trip_reason": "; ".join(trips[0][2]) if trips else None,
        "trips": trips,
    }


def qd_quantization_stats(rows: list[dict]) -> dict:
    """How RTDE reports qd: exact zeros at rest, float32 representability, smallest non-denormal magnitude."""
    qd = np.array([r["qd"] for r in rows], dtype=np.float64)
    nz = np.abs(qd[np.abs(qd) > 1e-30])
    return {
        "n_values": int(qd.size),
        "frac_exact_zero": float(np.mean(qd == 0.0)),
        "frac_tiny_denormal_lt_1e-30": float(np.mean((qd != 0.0) & (np.abs(qd) <= 1e-30))),
        "frac_float32_exact": float(np.mean(np.float32(qd).astype(np.float64) == qd)),
        "min_abs_nonzero_radps": float(nz.min()) if nz.size else None,
        "max_abs_radps": float(np.abs(qd).max()),
    }


def inject_runaway(
    rows: list[dict],
    dyn,
    *,
    joint: int,
    onset_s: float,
    tau_s: float,
    qd0_radps: float = 1.0e-3,
    qd_cap_radps: float = 6.0,
) -> tuple[list[dict], dict]:
    """Add an exponential joint-velocity runaway qd_j(t) = qd0*exp((t-onset)/tau) (capped) to a still capture.

    q gets the integral of that velocity; tcp_pose moves by FK(q_new) - FK(q_recorded) (position and
    rotation), so the recorded RTDE position/orientation noise is kept; qd gets the injected velocity
    with no lag (measured lag of RTDE qd vs dq/dt on the real 0.30 rad/s wrist_1 oscillation: 0 cycles).
    Returns the new rows and the noise-free truth (TCP-point speed and accel from the model)."""
    t = row_times(rows)
    rel = t - t[0] - onset_s
    grow = np.where(rel > 0.0, rel, 0.0)
    t_cap = tau_s * np.log(qd_cap_radps / qd0_radps)
    qd_inj = np.where(rel > 0.0, qd0_radps * np.exp(np.minimum(grow, t_cap) / tau_s), 0.0)
    dq_inj = np.where(
        rel > 0.0,
        qd0_radps * tau_s * (np.exp(np.minimum(grow, t_cap) / tau_s) - 1.0) + qd_cap_radps * np.maximum(grow - t_cap, 0.0),
        0.0,
    )
    q_rec = np.array([r["q"] for r in rows], dtype=np.float64)
    pose0 = np.asarray(rows[0]["tcp_pose"], dtype=np.float64)
    p0, quat0, _ = dyn.fk_and_jacobian(q_rec[0])
    from controller_core.kinematics_utils import quat_to_rotmat

    off_site = quat_to_rotmat(quat0).T @ (pose0[:3] - p0)
    new_rows, v_true = [], []
    for i, r in enumerate(rows):
        if rel[i] <= 0.0:
            new_rows.append(dict(r))
            v_true.append(np.zeros(3))
            continue
        q_new = q_rec[i].copy()
        q_new[joint] += dq_inj[i]
        pr, qr, _ = dyn.fk_and_jacobian(q_rec[i])
        pn, qn, Jn = dyn.fk_and_jacobian(q_new)
        Rr, Rn = quat_to_rotmat(qr), quat_to_rotmat(qn)
        pose = np.asarray(r["tcp_pose"], dtype=np.float64)
        tcp_rec = pr + Rr @ off_site
        tcp_new = pn + Rn @ off_site
        R_tcp_new = Rn @ Rr.T @ _rotvec_to_matrix(pose[3:])
        new_pose = np.concatenate([pose[:3] + (tcp_new - tcp_rec), _matrix_to_rotvec(R_tcp_new)])
        qd_new = np.asarray(r["qd"], dtype=np.float64).copy()
        qd_new[joint] += qd_inj[i]
        row = dict(r)
        row.update(q=q_new.tolist(), qd=qd_new.tolist(), tcp_pose=new_pose.tolist())
        new_rows.append(row)
        qd_only = np.zeros(6)
        qd_only[joint] = qd_inj[i]
        tw = Jn @ qd_only
        v_true.append(tw[:3] + np.cross(tw[3:], Rn @ off_site))
    v_true = np.array(v_true)
    a_true = np.gradient(v_true, t, axis=0)
    return new_rows, {
        "t_rel_s": rel,
        "qd_inj_radps": qd_inj,
        "speed_true_mps": np.linalg.norm(v_true, axis=1),
        "accel_true_mps2": np.linalg.norm(a_true, axis=1),
    }


def _first_crossing(t_rel: np.ndarray, values: np.ndarray, threshold: float):
    idx = np.nonzero(values > threshold)[0]
    return float(t_rel[idx[0]]) if idx.size else None


def runaway_latency(new_rows: list[dict], truth: dict, limits, *, kin: dict | None) -> dict:
    """Replay the injected rows; report when each rate guard first trips (s after onset) and when the
    noise-free truth first crossed the same threshold."""
    rep = replay_monitor(new_rows, limits, kin=kin)
    t_rel = truth["t_rel_s"]
    first: dict[str, float | None] = {"qd": None, "speed": None, "accel": None}
    for i, _t, reasons in rep["trips"]:
        for reason in reasons:
            kind = "qd" if reason.startswith("|qd|") else ("speed" if reason.startswith("TCP speed") else "accel")
            if first[kind] is None:
                first[kind] = float(t_rel[i])
    false_before_onset = [tr for tr in rep["trips"] if t_rel[tr[0]] <= 0.0]
    return {
        "trip_after_onset_s": first,
        "truth_crossing_after_onset_s": {
            "qd": _first_crossing(t_rel, truth["qd_inj_radps"], limits.qd_max_radps),
            "speed": _first_crossing(t_rel, truth["speed_true_mps"], limits.max_tcp_speed_mps),
            "accel": _first_crossing(t_rel, truth["accel_true_mps2"], limits.max_tcp_accel_mps2),
        },
        "false_trips_before_onset": len(false_before_onset),
    }


FILTER_SETTINGS = {
    # name: (estimator, accel gap, accel EMA alpha, speed EMA alpha)
    "fd_raw": ("finite_difference", 1, 1.0, 1.0),
    "fd_tuned_v2": ("finite_difference", 5, 0.2, 1.0),
    "model_raw": ("model", 1, 1.0, 1.0),
    "model_gap2": ("model", 2, 1.0, 1.0),
    "model_gap5": ("model", 5, 1.0, 1.0),
}
CANDIDATE_SPEED_MPS = (0.01, 0.02, 0.05, 0.1, 0.15, 0.3, 0.75, 1.3, 1.5)
CANDIDATE_ACCEL_MPS2 = (0.5, 1.0, 2.0, 2.5, 5.0, 10.0, 15.0, 18.0, 20.0)


def _estimator_series(rows, setting, kin):
    est, gap, alpha, speed_alpha = FILTER_SETTINGS[setting]
    if est == "finite_difference":
        q = compute_guard_quantities(rows, gap=gap, alpha=alpha)
        return q["speed_mps"], q["accel_mps2"]
    v, _ = model_point_velocities(rows, kin)
    q = compute_model_guard_quantities(rows, velocities=v, gap=gap, alpha=alpha, speed_alpha=speed_alpha)
    return q["speed_mps"], q["accel_mps2"]


def _stage_limits(config_path: Path, stage: str):
    from hardware.pendulum_osc_transport import load_pendulum_osc_config

    return load_pendulum_osc_config(config_path).envelope_for(stage).move_limits


def backtest(
    datasets: dict[str, list[dict]],
    *,
    stage_configs: dict[str, Path],
    stages: list[str],
    runaway_joints=(3, 1),
    runaway_taus_s=(0.01, 0.05, 0.2),
    still_name: str | None = None,
) -> dict:
    """Noise floor / move peaks per estimator, exceedance counts at candidate thresholds, production-monitor
    replays at each stage's limits from each config, and synthetic-runaway detection latency."""
    dyn = load_model_dynamics()
    kins = {name: model_kinematics(rows, dyn) for name, rows in datasets.items()}
    report: dict = {"datasets": {}, "replay": {}, "runaway": []}
    for name, rows in datasets.items():
        t = row_times(rows)
        entry = {
            "n_rows": len(rows),
            "duration_s": float(t[-1] - t[0]),
            "dt_ms": percentiles(np.diff(t) * 1e3, ps=(0, 50, 100)),
            "qd": qd_quantization_stats(rows),
            "estimators": {},
        }
        for setting in FILTER_SETTINGS:
            speed, accel = _estimator_series(rows, setting, kins[name])
            entry["estimators"][setting] = {
                "speed_mps": percentiles(speed, ps=(50, 99, 99.9, 100)),
                "accel_mps2": percentiles(accel, ps=(50, 99, 99.9, 100)),
                "speed_cycles_over": {str(c): int(np.sum(speed > c)) for c in CANDIDATE_SPEED_MPS},
                "accel_cycles_over": {str(c): int(np.sum(accel > c)) for c in CANDIDATE_ACCEL_MPS2},
            }
        report["datasets"][name] = entry
        for cfg_name, cfg_path in stage_configs.items():
            for stage in stages:
                limits = _stage_limits(cfg_path, stage)
                rep = replay_monitor(rows, limits, kin=kins[name])
                rep.pop("trips")
                report["replay"][f"{name}|{cfg_name}|{stage}"] = rep
    if still_name is not None:
        still = datasets[still_name]
        for joint in runaway_joints:
            for tau in runaway_taus_s:
                new_rows, truth = inject_runaway(still, dyn, joint=joint, onset_s=2.0, tau_s=tau)
                kin_new = model_kinematics(new_rows, dyn)
                for cfg_name, cfg_path in stage_configs.items():
                    for stage in stages:
                        limits = _stage_limits(cfg_path, stage)
                        lat = runaway_latency(new_rows, truth, limits, kin=kin_new)
                        report["runaway"].append({"joint": joint, "tau_s": tau, "config": cfg_name, "stage": stage, **lat})
    return report


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("capture_path", type=Path)
    p.add_argument(
        "--backtest-report",
        type=Path,
        default=None,
        help="Run the finite-difference vs model (tcp_rate_source) backtest and write it to this JSON path.",
    )
    p.add_argument("--move-trace", type=Path, action="append", default=[], help="Real transport trace.jsonl (repeatable).")
    p.add_argument(
        "--stage-config",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Pendulum config whose stage envelopes are replayed through CartesianMoveMonitor (repeatable).",
    )
    p.add_argument("--stages", nargs="+", default=["r2_damp", "r3_catch", "r3_flip_hold"])
    p.add_argument("--no-runaway", action="store_true", help="Skip the synthetic-runaway latency injection.")
    p.add_argument(
        "--target-percentile",
        type=float,
        default=99.9,
        help="Recommend a threshold that the real noise floor exceeds only (100-this)%% of the time.",
    )
    p.add_argument(
        "--accel-gap-cycles",
        type=int,
        default=1,
        help="Mirrors CartesianMoveLimits.accel_gap_cycles (default 1 = original behavior).",
    )
    p.add_argument(
        "--speed-lowpass-alpha",
        type=float,
        default=1.0,
        help="Mirrors CartesianMoveLimits.speed_lowpass_alpha (default 1.0 = no filtering).",
    )
    args = p.parse_args()

    if args.backtest_report is not None:
        datasets = {args.capture_path.parent.name + "/" + args.capture_path.name: load_rows(args.capture_path)}
        still_name = next(iter(datasets))
        for path in args.move_trace:
            datasets[path.parent.name] = load_rows(path)
        stage_configs = {}
        for item in args.stage_config:
            name, _, path = item.partition("=")
            stage_configs[name] = Path(path)
        report = backtest(
            datasets,
            stage_configs=stage_configs,
            stages=list(args.stages),
            still_name=None if args.no_runaway else still_name,
            runaway_joints=(3, 1),
        )
        args.backtest_report.parent.mkdir(parents=True, exist_ok=True)
        args.backtest_report.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
        print(f"[backtest] wrote {args.backtest_report}")
        return 0

    rows = load_rows(args.capture_path)
    if len(rows) < 3:
        print(f"[error] only {len(rows)} rows -- need at least 3 for a speed+accel estimate")
        return 1

    q = compute_guard_quantities(rows, gap=int(args.accel_gap_cycles), alpha=float(args.speed_lowpass_alpha))
    print(
        f"[loaded] {q['n_samples']} samples, {q['n_dt']} dt intervals, {q['n_accel']} accel estimates "
        f"(accel_gap_cycles={args.accel_gap_cycles}, speed_lowpass_alpha={args.speed_lowpass_alpha})"
    )

    dt_ms = q["dt_ms"]
    print("\n[real inter-sample dt, ms] (should cluster near the nominal control period)")
    for k, v in percentiles(dt_ms).items():
        print(f"  {k}: {v:.4f} ms")
    print(f"  mean: {float(np.mean(dt_ms)):.4f} ms, std: {float(np.std(dt_ms)):.4f} ms")

    speed = q["speed_mps"]
    print("\n[TCP speed_mps -- CartesianMoveMonitor's own estimate, robot stationary]")
    for k, v in percentiles(speed).items():
        print(f"  {k}: {v:.6f} m/s")

    accel = q["accel_mps2"]
    print("\n[TCP accel_mps2 -- CartesianMoveMonitor's own estimate, robot stationary]")
    for k, v in percentiles(accel).items():
        print(f"  {k}: {v:.6f} m/s^2")
    print(f"  mean: {float(np.mean(accel)):.6f} m/s^2, std: {float(np.std(accel)):.6f} m/s^2")

    rec = recommend_threshold(accel, args.target_percentile)
    print(
        f"\n[recommendation] max_tcp_accel_mps2 >= {rec:.4f} would keep this real, "
        f"purely-noise-driven false-positive rate at or below "
        f"{100.0 - args.target_percentile:.3f}% per control cycle (empirical, "
        f"{q['n_accel']} real samples, current pose/dynamics-source only -- "
        f"re-run this capture at other poses/control rates before trusting it elsewhere)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
