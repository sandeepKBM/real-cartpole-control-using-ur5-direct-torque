#!/usr/bin/env python3
"""Fit a machine-readable sensor / timing / actuation / vibration noise model from REAL UR5e logs.

Offline only: reads saved ``trace.jsonl`` / ``summary.json`` / still-capture ``*.jsonl`` files and
writes ``noise_model_measured.json`` plus ``analysis_details.json`` (every number the report quotes).
It never opens a robot connection.

Data used (read-only):
  * still captures (robot stationary, nothing commanded): ``outputs/real_pendulum/state_noise_goal1_still.jsonl``
    (Goal 1 pose, wrist_2 = -90 deg) and ``outputs/hardware_state_noise/capture_20260728_*.jsonl``
    (height_alpha 0.5, pan -45 deg, wrist_2 = 0.1 rad). Rows: host ``t_s``, ``robot_timestamp_s``, q, qd, tcp_pose.
  * Goal 1 real transports ``outputs/real_pendulum/xport_*`` (tq_p05 = base OSC gains, tunedv1_p05 = the
    ~35-40 Hz oscillation, vel_p02(_nr) = speedL velocity mode at 125 Hz).
  * every real transport under ``outputs/hardware_transport_remote/hardware_transport`` (direct_torque at
    500 Hz, position/servoL at 125 Hz, servo_move), 2026-07-28 .. 2026-08-02.

Sections (see ``run_all``): rest noise, timing, qd channel behaviour, guard quantities (+ replay of the
production ``CartesianMoveMonitor`` at every stage of the Goal 1 modelrate config), the tuned_v1
oscillation, a linearised delay+PD loop model of the real controller, friction / hold behaviour.

The pure functions at the top are deterministic numpy and are unit-tested in
``tests/unit/test_fit_real_noise_model.py``.

Example (keep BLAS single-threaded on shared hosts):
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python tools/analysis/fit_real_noise_model.py --out outputs/real_noise_model_2026-12-03
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]
DT_500 = 0.002

# =====================================================================================================
# Pure functions (unit-tested)
# =====================================================================================================


def pct(x, ps=(50, 90, 99, 99.9, 100)) -> dict:
    """Percentile dict ``{"p50": ..}`` (``p100`` = max) plus ``n``; empty input -> ``{"n": 0}``."""
    x = np.asarray(x, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"n": 0}
    out = {f"p{p:g}": float(np.percentile(x, p)) for p in ps}
    out["n"] = int(x.size)
    return out


def quantization_step(x, *, floor: float = 0.5e-6, rel_tol: float = 0.15) -> float | None:
    """Smallest COMMON nonzero sample-to-sample increment of a quantised signal.

    Increments below ``floor`` (float32 representation ulps of the transport) are ignored. Among the rest
    the smallest value that occurs at least 2 % of the time (within ``rel_tol``) is returned - the
    effective least-significant step. ``None`` if the signal never changes by more than ``floor``.
    """
    d = np.abs(np.diff(np.asarray(x, dtype=np.float64)))
    d = d[d > floor]
    if d.size == 0:
        return None
    d = np.sort(d)
    for v in d:
        if np.mean(np.abs(d - v) <= rel_tol * v) >= 0.02:
            sel = d[np.abs(d - v) <= rel_tol * v]
            return float(np.median(sel))
    return float(d[0])


def psd_colour_and_tones(x, fs: float, *, nperseg: int = 1024, tone_ratio: float = 8.0, fmin: float = 1.0):
    """Welch PSD of ``x``; returns the log-log slope over [fmin, fs/4] (0 = white, -2 = random walk), the
    one-sided white-equivalent std, and narrow-band tones whose PSD exceeds ``tone_ratio`` x a 31-bin
    running-median floor."""
    from scipy import signal

    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    nperseg = int(min(nperseg, len(x)))
    f, p = signal.welch(x, fs, nperseg=nperseg)
    m = (f >= fmin) & (f <= fs / 4.0) & (p > 0)
    slope = float(np.polyfit(np.log10(f[m]), np.log10(p[m]), 1)[0]) if m.sum() >= 4 else None
    floor = signal.medfilt(p, 31 if len(p) > 31 else (len(p) // 2) * 2 - 1)
    ratio = p / np.maximum(floor, 1e-300)
    peaks, _ = signal.find_peaks(ratio, height=tone_ratio)
    peaks = [k for k in peaks if f[k] >= fmin]
    tones = [{"freq_hz": float(f[k]), "ratio_over_floor": float(ratio[k])} for k in peaks]
    return {"psd_slope": slope, "tones": tones, "std": float(np.std(x)), "f": f, "p": p}


def stale_mask(q) -> np.ndarray:
    """Row i (i >= 1) is a repeated sample if ALL joint positions equal row i-1 exactly. At rest every
    joint's q changes on 85-94 % of real samples, so a 6-joint exact repeat by chance is ~1e-6."""
    q = np.asarray(q, dtype=np.float64)
    m = np.zeros(len(q), dtype=bool)
    if len(q) > 1:
        m[1:] = np.all(np.diff(q, axis=0) == 0.0, axis=1)
    return m


def run_lengths(mask) -> np.ndarray:
    """Lengths of consecutive True runs."""
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0:
        return np.zeros(0, dtype=int)
    padded = np.concatenate([[False], mask, [False]]).astype(int)
    d = np.diff(padded)
    starts, ends = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    return ends - starts


def robot_step_categories(robot_t, nominal: float = DT_500) -> dict:
    """Classify robot-timestamp increments between consecutive host reads: repeat (0), normal (1 tick),
    skip (>= 2 ticks)."""
    d = np.diff(np.asarray(robot_t, dtype=np.float64))
    ticks = np.round(d / nominal).astype(int)
    n = max(len(ticks), 1)
    return {
        "n": int(len(ticks)),
        "p_repeat": float(np.mean(ticks == 0)) if len(ticks) else None,
        "p_normal": float(np.mean(ticks == 1)) if len(ticks) else None,
        "p_skip": float(np.mean(ticks >= 2)) if len(ticks) else None,
        "max_ticks": int(ticks.max()) if len(ticks) else None,
        "counts": {str(int(k)): int(v) for k, v in zip(*np.unique(ticks, return_counts=True))},
        "_n_norm": n,
    }


def qd_hf_rms_series(qd, *, avg_cycles: int = 13, window_cycles: int = 50) -> np.ndarray:
    """Vectorised mirror of ``CartesianMoveMonitor._check_qd_oscillation``: per joint, the middle sample of
    the last ``avg_cycles`` qd minus their mean, RMS over the last ``window_cycles`` of those, max over
    joints. Element k corresponds to row ``avg_cycles + window_cycles - 2 + k`` (first fully-formed value)."""
    qd = np.asarray(qd, dtype=np.float64)
    if qd.ndim == 1:
        qd = qd[:, None]
    n = len(qd)
    if n < avg_cycles + window_cycles - 1:
        return np.zeros(0)
    c = np.cumsum(np.vstack([np.zeros((1, qd.shape[1])), qd]), axis=0)
    mean = (c[avg_cycles:] - c[:-avg_cycles]) / avg_cycles  # mean of rows [i, i+avg)
    mid = qd[avg_cycles // 2: avg_cycles // 2 + len(mean)]
    hp2 = (mid - mean) ** 2
    c2 = np.cumsum(np.vstack([np.zeros((1, qd.shape[1])), hp2]), axis=0)
    rms = np.sqrt(np.maximum((c2[window_cycles:] - c2[:-window_cycles]) / window_cycles, 0.0))
    return rms.max(axis=1)


def envelope_growth(x, fs: float, band, *, t_window=None) -> dict:
    """Causal band-pass ``x`` and fit env ~ exp(sigma t) to the half-cycle peaks of |band-passed x| inside
    ``t_window`` (default: from the first peak above 5 % of the max to the end). Returns the dominant
    frequency (zero crossings in the window), sigma [1/s] and damping ratio zeta = -sigma/omega.

    Causal filter + peak picking on purpose: a growing oscillation that ends at its maximum (a guard trip)
    biases filtfilt (end transient) and FFT-Hilbert (circular wrap) envelopes low; a forward filter only
    delays the envelope, which does not change its exponential rate."""
    from scipy import signal

    x = np.asarray(x, dtype=np.float64)
    b, a = signal.butter(4, band, btype="band", fs=fs)
    y = signal.lfilter(b, a, x - x[:5].mean())
    ay = np.abs(y)
    pk, _ = signal.find_peaks(ay, distance=max(int(fs / (2.0 * band[1])), 1))
    t = np.arange(len(x)) / fs
    env = np.interp(t, t[pk], ay[pk]) if len(pk) >= 2 else ay
    if t_window is None:
        big = pk[ay[pk] > 0.05 * ay.max()] if len(pk) else pk
        t0 = t[big[0]] if len(big) else 0.0
        t_window = (t0, t[-1])
    sel = pk[(t[pk] >= t_window[0]) & (t[pk] <= t_window[1]) & (ay[pk] > 0)] if len(pk) else pk
    sigma = float(np.polyfit(t[sel], np.log(ay[sel]), 1)[0]) if len(sel) > 5 else None
    win = (t >= t_window[0]) & (t <= t_window[1])
    yy = y[win]
    zc = np.nonzero(np.diff(np.sign(yy)) != 0)[0]
    freq = float(fs / np.mean(np.diff(zc)) / 2.0) if len(zc) > 3 else None
    zeta = None if (sigma is None or freq is None) else float(-sigma / (2 * np.pi * freq))
    return {"freq_hz": freq, "sigma_per_s": sigma, "zeta": zeta, "env_max": float(ay.max()),
            "env": env, "bandpassed": y}


def transfer_at(x, y, fs: float, f0: float, *, nperseg: int = 128) -> dict:
    """Cross-spectral estimate H = S_xy / S_xx at the bin nearest ``f0`` (x input, y output): gain, phase
    (deg), pure-delay equivalent of the phase lag (ms) and coherence."""
    from scipy import signal

    nperseg = int(min(nperseg, len(x)))
    f, pxy = signal.csd(x, y, fs, nperseg=nperseg)
    _, pxx = signal.welch(x, fs, nperseg=nperseg)
    _, pyy = signal.welch(y, fs, nperseg=nperseg)
    k = int(np.argmin(np.abs(f - f0)))
    h = pxy[k] / pxx[k]
    ph = float(np.angle(h))
    return {"freq_hz": float(f[k]), "gain": float(abs(h)), "phase_deg": float(np.degrees(ph)),
            "delay_ms_if_pure_delay": float(-ph / (2 * np.pi * f[k]) * 1e3),
            "coherence": float(abs(pxy[k]) ** 2 / (pxx[k] * pyy[k] + 1e-300))}


def discrete_delay_loop_modes(M, K, D, *, delay_steps: int, dt: float = DT_500, gain=1.0) -> dict:
    """Closed-loop modes of a rigid arm under a linear joint-space law with a pure transport delay.

    Plant: M qdd = g * tau_applied (g scalar or per-joint plant gain), zero-order hold over ``dt``.
    Law (linearised controller): tau_k = -K q_k - D qd_k, applied ``delay_steps`` cycles later
    (0 = computed from the state at k and held over [k, k+1], as the MuJoCo adapter does with no FIFO).
    Returns every eigen-mode as (freq_hz, sigma_per_s, |lambda|) sorted by growth, plus the dominant
    joint shares of the least-stable oscillatory mode."""
    M = np.asarray(M, dtype=np.float64)
    n = M.shape[0]
    G = np.diag(np.broadcast_to(np.asarray(gain, dtype=np.float64), (n,)))
    Minv_g = np.linalg.solve(M, G)
    d = int(delay_steps)
    nx = 2 * n + d * n
    A = np.zeros((nx, nx))
    Kc = np.hstack([-np.asarray(K), -np.asarray(D)])  # tau = Kc @ [q; qd]
    # torque applied during [k, k+1]
    if d == 0:
        tau_rows = Kc  # in terms of [q; qd]
        Bq = 0.5 * dt * dt * Minv_g
        Bv = dt * Minv_g
        A[:n, :n] = np.eye(n)
        A[:n, n:2 * n] = dt * np.eye(n)
        A[n:2 * n, n:2 * n] = np.eye(n)
        A[:n, :2 * n] += Bq @ tau_rows
        A[n:2 * n, :2 * n] += Bv @ tau_rows
    else:
        # buffer slots b_1..b_d hold tau_{k-1}..tau_{k-d}; applied torque = b_d (oldest)
        Bq = 0.5 * dt * dt * Minv_g
        Bv = dt * Minv_g
        A[:n, :n] = np.eye(n)
        A[:n, n:2 * n] = dt * np.eye(n)
        A[n:2 * n, n:2 * n] = np.eye(n)
        oldest = slice(2 * n + (d - 1) * n, 2 * n + d * n)
        A[:n, oldest] += Bq
        A[n:2 * n, oldest] += Bv
        # new b_1 = tau_k = Kc x_k
        A[2 * n:3 * n, :2 * n] = Kc
        for s in range(1, d):
            A[2 * n + s * n:2 * n + (s + 1) * n, 2 * n + (s - 1) * n:2 * n + s * n] = np.eye(n)
    lam, vec = np.linalg.eig(A)
    modes = []
    for i, l in enumerate(lam):
        if abs(l) < 1e-12:
            continue
        s = np.log(l.astype(complex)) / dt
        modes.append({"freq_hz": float(abs(s.imag) / (2 * np.pi)), "sigma_per_s": float(s.real),
                      "abs_lambda": float(abs(l)), "_i": i})
    modes.sort(key=lambda m: -m["sigma_per_s"])
    osc = [m for m in modes if m["freq_hz"] > 1.0]
    lead = osc[0] if osc else None
    shares = None
    if lead is not None:
        v = vec[n:2 * n, lead["_i"]]  # velocity components
        w = np.abs(v) / max(np.abs(v).sum(), 1e-300)
        shares = {JOINTS[j] if n == 6 else str(j): float(w[j]) for j in range(n)}
    for m in modes:
        m.pop("_i", None)
    real = [m for m in modes if m["freq_hz"] <= 1.0]
    return {"stable": bool(all(m["abs_lambda"] < 1.0 + 1e-9 for m in modes)),
            "oscillatory_stable": bool(lead is None or lead["sigma_per_s"] < 0.0),
            "least_stable_oscillatory": lead, "joint_velocity_shares": shares,
            "least_stable_slow_mode": real[0] if real else None,
            "max_sigma_per_s": modes[0]["sigma_per_s"] if modes else None}


def fit_coulomb_viscous(qd, tau, *, qd_min: float = 0.01, offset: bool = True) -> dict | None:
    """Least squares tau = Fc*sign(qd) + b*qd (+ c0) over samples with |qd| > qd_min."""
    qd = np.asarray(qd, dtype=np.float64)
    tau = np.asarray(tau, dtype=np.float64)
    m = np.abs(qd) > qd_min
    if m.sum() < 20 or np.all(qd[m] > 0) or np.all(qd[m] < 0):
        return None
    cols = [np.sign(qd[m]), qd[m]] + ([np.ones(m.sum())] if offset else [])
    X = np.column_stack(cols)
    sol, *_ = np.linalg.lstsq(X, tau[m], rcond=None)
    pred = X @ sol
    ss = float(np.sum((tau[m] - tau[m].mean()) ** 2))
    r2 = 1.0 - float(np.sum((tau[m] - pred) ** 2)) / ss if ss > 0 else None
    return {"coulomb_nm": float(sol[0]), "viscous_nm_s_per_rad": float(sol[1]),
            "offset_nm": float(sol[2]) if offset else 0.0, "r2": r2, "n": int(m.sum())}


def mismatch_series(pos, v, t, window: int = 20) -> np.ndarray:
    """Vectorised mirror of the model/measured consistency guard: ||(p_i - p_{i-w+1}) - sum_{k in (i-w+1, i]} v_k dt_k||
    (rectangle rule with each row's own dt)."""
    pos = np.asarray(pos, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    dt = np.concatenate([[t[1] - t[0] if len(t) > 1 else DT_500], np.diff(t)])
    integ = np.cumsum(v * dt[:, None], axis=0)
    w = window - 1
    if len(pos) <= w:
        return np.zeros(0)
    return np.linalg.norm((pos[w:] - pos[:-w]) - (integ[w:] - integ[:-w]), axis=1)


# =====================================================================================================
# Loading
# =====================================================================================================


def load_rows(path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def arr(rows, key, n=None) -> np.ndarray:
    out = []
    for r in rows:
        v = r.get(key)
        if v is None:
            v = [np.nan] * (n or 6)
        out.append(v)
    return np.asarray(out, dtype=np.float64)


def times(rows) -> np.ndarray:
    k = "t_s" if "t_s" in rows[0] else "time_s"
    return np.asarray([r[k] for r in rows], dtype=np.float64)


STILLS = {
    "goal1_still_w2neg90": "outputs/real_pendulum/state_noise_goal1_still.jsonl",
    "still_0728_154018_alpha05_pan-45": "outputs/hardware_state_noise/capture_20260728_154018.jsonl",
    "still_0728_161326_alpha05_pan-45": "outputs/hardware_state_noise/capture_20260728_161326.jsonl",
}
GOAL1_XPORT = {
    "xport_tq_p05": "outputs/real_pendulum/xport_tq_p05",
    "xport_tunedv1_p05": "outputs/real_pendulum/xport_tunedv1_p05",
    "xport_vel_p02": "outputs/real_pendulum/xport_vel_p02",
    "xport_vel_p02_nr": "outputs/real_pendulum/xport_vel_p02_nr",
}
REMOTE_DIR = "outputs/hardware_transport_remote/hardware_transport"
GOAL1_MODELRATE_CFG = "config/ur5e_real_pendulum_goal1_osc_tuned_v2_modelrate.yaml"
CFG_BY_NAME = {
    "base_goal1_osc": "config/ur5e_real_pendulum_goal1_osc.yaml",
    "tuned_v1": "config/ur5e_real_pendulum_goal1_osc_tuned_v1.yaml",
    "tuned_v2": "config/ur5e_real_pendulum_goal1_osc_tuned_v2.yaml",
}


def remote_runs(repo: Path) -> list[dict]:
    runs = []
    for d in sorted(glob.glob(str(repo / REMOTE_DIR / "*"))):
        tr = Path(d) / "trace.jsonl"
        if not tr.exists():
            continue
        sm = Path(d) / "summary.json"
        s = json.loads(sm.read_text()) if sm.exists() else {}
        runs.append({"name": Path(d).name, "trace": tr, "summary": s, "mode": Path(d).name.split("_2026")[0]})
    return runs


def _rel(p) -> str:
    try:
        return str(Path(p).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


# =====================================================================================================
# Sections
# =====================================================================================================


def section_rest_noise(repo: Path, dyn) -> dict:
    out = {}
    for name, rel in STILLS.items():
        rows = load_rows(repo / rel)
        t = times(rows)
        q = arr(rows, "q")
        qd = arr(rows, "qd")
        pose = arr(rows, "tcp_pose")
        rt = np.asarray([r["robot_timestamp_s"] for r in rows], dtype=np.float64)
        stale = stale_mask(q)
        rl = run_lengths(stale)
        x = q - q.mean(0)
        per_joint = []
        for j in range(6):
            pc = psd_colour_and_tones(x[:, j], 500.0)
            per_joint.append({
                "joint": JOINTS[j],
                "std_rad": float(np.std(q[:, j])),
                "ptp_rad": float(np.ptp(q[:, j])),
                "quantization_step_rad": quantization_step(q[:, j]),
                "frac_samples_changed": float(np.mean(np.diff(q[:, j]) != 0)),
                "lag1_autocorr": float(np.corrcoef(x[:-1, j], x[1:, j])[0, 1]),
                "psd_slope": pc["psd_slope"],
                "tones": pc["tones"],
            })
        # TCP pose vs FK(q): is RTDE tcp noise just J*q-noise?
        fk = np.array([dyn.fk_and_jacobian(qq)[0] for qq in q])
        off0 = pose[0, :3] - fk[0]
        resid = pose[:, :3] - fk - off0
        jac = np.array(dyn.fk_and_jacobian(q[0])[2])
        pred_pos_std = np.sqrt(np.diag(jac[:3] @ np.diag(np.var(q, 0)) @ jac[:3].T))
        hdt = np.diff(t) * 1e3
        # robot clock vs host clock: rate ratio and jitter of the residual (robot stamps are 1 ms resolution)
        coef = np.polyfit(t - t[0], rt - rt[0], 1)
        clk_resid = (rt - rt[0]) - np.polyval(coef, t - t[0])
        out[name] = {
            "robot_vs_host_clock": {"rate_ratio": float(coef[0]), "resid_std_ms": float(np.std(clk_resid) * 1e3),
                                    "resid_ptp_ms": float(np.ptp(clk_resid) * 1e3),
                                    "robot_minus_host_period_ppm": float((coef[0] - 1.0) * 1e6)},
            "source": rel,
            "n_rows": len(rows),
            "duration_s": float(t[-1] - t[0]),
            "q0": q[0].tolist(),
            "q_per_joint": per_joint,
            "q_cross_corr_max_offdiag": float(np.max(np.abs(np.corrcoef(x.T) - np.eye(6)))),
            "qd_frac_exact_zero": float(np.mean(qd == 0.0)),
            "qd_max_abs": float(np.abs(qd).max()),
            "tcp_pos_std_m": np.std(pose[:, :3], 0).tolist(),
            "tcp_rot_std_rad": np.std(pose[:, 3:], 0).tolist(),
            "tcp_pos_std_predicted_from_q_noise_m": pred_pos_std.tolist(),
            "tcp_minus_fk_resid_std_m": np.std(resid, 0).tolist(),
            "host_period_ms": pct(hdt, ps=(0, 1, 50, 99, 99.9, 100)),
            "robot_steps": {k: v for k, v in robot_step_categories(rt).items() if not k.startswith("_")},
            "stale_rows_all_q_identical": {"p": float(stale[1:].mean()), "n": int(stale.sum()),
                                           "max_run": int(rl.max()) if rl.size else 0},
            "robot_ts_repeat_but_q_changed_frac": float(np.mean(~stale[1:][np.diff(rt) == 0])) if np.any(np.diff(rt) == 0) else None,
        }
    return out


def section_timing(runs: list[dict]) -> dict:
    lat_all, work_all, per_run = [], [], []
    stale_p, stale_runs = [], []
    for r in runs:
        if r["mode"] != "direct_torque":
            continue
        rows = load_rows(r["trace"])
        if len(rows) < 50 or "lateness_ms" not in rows[0]:
            continue
        lat = np.asarray([x.get("lateness_ms", np.nan) for x in rows], dtype=np.float64)
        work = np.asarray([x.get("cycle_work_ms", np.nan) for x in rows], dtype=np.float64)
        q = arr(rows, "q")
        st = stale_mask(q)
        lat_all.append(lat)
        work_all.append(work)
        stale_p.append(st[1:].mean())
        stale_runs.extend(run_lengths(st).tolist())
        per_run.append({"run": r["name"], "n": len(rows), "lateness_max_ms": float(np.nanmax(lat)),
                        "p_late_gt_1ms": float(np.mean(lat > 1.0)), "stale_p": float(st[1:].mean())})
    lat = np.concatenate(lat_all)
    work = np.concatenate(work_all)
    # period_i = 2 ms + lateness_i - lateness_{i-1} (fixed deadline grid, sleep-based loop)
    periods = np.concatenate([DT_500 * 1e3 + np.diff(x) for x in lat_all])
    term = {}
    for r in runs:
        tr = (r["summary"].get("termination_reason") or "")
        key = ("deadline_overrun" if tr.startswith("deadline") else "stale_state" if tr.startswith("stale")
               else "duration_complete" if tr == "duration_complete" else "other")
        term.setdefault(r["mode"], {}).setdefault(key, 0)
        term[r["mode"]][key] += 1
    # servo_move traces carry robot timestamps + host stamps (125 Hz servoL loop)
    servo = []
    for r in runs:
        if r["mode"] != "servo_move":
            continue
        rows = load_rows(r["trace"])
        rt = np.asarray([x["robot_timestamp_s"] for x in rows], dtype=np.float64)
        hs = np.asarray([x["host_stamp_ns"] for x in rows], dtype=np.float64)
        servo.append({"run": r["name"], "n": len(rows), "robot_steps_at_8ms": {k: v for k, v in robot_step_categories(rt, 0.008).items() if not k.startswith("_")},
                      "host_period_ms": pct(np.diff(hs) / 1e6, ps=(0, 50, 99, 100))})
    return {
        "direct_torque_500hz": {
            "n_runs": len(per_run), "n_cycles": int(lat.size),
            "lateness_ms": pct(lat, ps=(50, 90, 99, 99.9, 99.99, 100)),
            "p_lateness_gt": {str(th): float(np.mean(lat > th)) for th in (0.5, 1.0, 2.0, 3.0, 5.0)},
            "derived_period_ms": pct(periods, ps=(0.01, 0.1, 1, 50, 99, 99.9, 99.99, 100)),
            "cycle_work_ms": pct(work, ps=(50, 99, 99.9, 100)),
            "stale_rows_all_q_identical": {"p_pooled": float(np.mean(stale_p)) if stale_p else None,
                                           "p_per_run": pct(stale_p, ps=(50, 90, 100)),
                                           "run_length_counts": {str(int(k)): int(v) for k, v in zip(*np.unique(stale_runs, return_counts=True))} if stale_runs else {}},
            "worst_runs_by_lateness": sorted(per_run, key=lambda x: -x["lateness_max_ms"])[:8],
        },
        "termination_counts_by_mode": term,
        "servo_move_125hz": servo,
    }


DEADBAND_BINS = ((0.0, 0.0005), (0.0005, 0.001), (0.001, 0.002), (0.002, 0.004), (0.004, 0.008), (0.008, 0.016), (0.016, 1e9))


def section_qd_channel(runs: list[dict], extra: dict) -> dict:
    """qd vs a smoothed derivative of q (lag, gain), qd deadband, and qd high-frequency content on clean runs."""
    from scipy.signal import savgol_filter

    lags = {j: [] for j in range(6)}
    gains = {j: [] for j in range(6)}
    dead = {j: [] for j in range(6)}
    dead_bins = {j: {f"{lo:g}-{hi:g}": [0, 0] for lo, hi in DEADBAND_BINS} for j in range(6)}
    hf_clean, hf_per_run = [], []
    hf_joint = {j: [] for j in range(6)}
    sets = [(r["name"], r["trace"], r["summary"]) for r in runs if r["mode"] == "direct_torque"]
    sets += [(k, Path(v) / "trace.jsonl", json.loads((Path(v) / "summary.json").read_text())) for k, v in extra.items()]
    for name, tr, s in sets:
        rows = load_rows(tr)
        if len(rows) < 200:
            continue
        hz = float(s.get("frequency_hz") or 500.0)
        dt = 1.0 / hz
        q = arr(rows, "q")
        qd = arr(rows, "qd")
        sg = savgol_filter(q, 21, 2, deriv=1, delta=dt, axis=0)
        for j in range(6):
            m = np.abs(sg[:, j]) > 0.005
            if m.sum() > 100:
                cs = []
                for L in range(-3, 6):
                    a = sg[max(0, -L):len(sg) - max(0, L), j]
                    b = qd[max(0, L):len(qd) - max(0, -L), j]
                    cs.append(np.corrcoef(a, b)[0, 1] if np.std(a) > 0 and np.std(b) > 0 else -1)
                L = int(np.argmax(cs)) - 3
                if cs[L + 3] > 0.98:
                    lags[j].append(L)
                    gains[j].append(float(np.dot(sg[m, j], qd[m, j]) / np.dot(sg[m, j], sg[m, j])))
            slow = (np.abs(sg[:, j]) > 0.0005) & (np.abs(sg[:, j]) < 0.002)
            if slow.sum() > 20:
                dead[j].append(float(np.mean(np.abs(qd[slow, j]) < 1e-20)))
            for lo, hi in DEADBAND_BINS:
                mb = (np.abs(sg[:, j]) >= lo) & (np.abs(sg[:, j]) < hi)
                dead_bins[j][f"{lo:g}-{hi:g}"][0] += int(np.sum(np.abs(qd[mb, j]) < 1e-20))
                dead_bins[j][f"{lo:g}-{hi:g}"][1] += int(mb.sum())
        clean = (s.get("termination_reason") == "duration_complete") and hz == 500.0 and not name.startswith("xport_tunedv1")
        if hz == 500.0:
            hf = qd_hf_rms_series(qd)
            if hf.size:
                hf_per_run.append({"run": name, "clean": bool(clean), "max": float(hf.max()), "p99": float(np.percentile(hf, 99)),
                                   "config": s.get("config_path"), "termination": (s.get("termination_reason") or "")[:60]})
                if clean:
                    hf_clean.append(hf)
                    for j in range(6):
                        hf_joint[j].append(qd_hf_rms_series(qd[:, j]).max())
    return {
        "qd_vs_savgol_dq_dt": {JOINTS[j]: {"lag_cycles": pct(lags[j], ps=(0, 50, 100)), "gain": pct(gains[j], ps=(0, 50, 100))} for j in range(6)},
        "qd_exact_zero_frac_by_true_speed_bin_radps": {JOINTS[j]: {k: (v[0] / v[1] if v[1] else None, v[1]) for k, v in dead_bins[j].items()} for j in range(6)},
        "qd_exact_zero_frac_when_true_speed_0p5_to_2_mradps": {JOINTS[j]: pct(dead[j], ps=(0, 50, 100)) for j in range(6)},
        "hf_rms_clean_runs_pooled": pct(np.concatenate(hf_clean) if hf_clean else [], ps=(50, 99, 99.9, 100)),
        "hf_rms_clean_runs_per_joint_max": {JOINTS[j]: pct(hf_joint[j], ps=(50, 90, 100)) for j in range(6)},
        "hf_rms_per_run": sorted(hf_per_run, key=lambda x: -x["max"]),
    }


def _kin(rows, dyn) -> dict:
    pos, jac = [], []
    for r in rows:
        p, _q, J = dyn.fk_and_jacobian(np.asarray(r["q"], dtype=np.float64))
        pos.append(p)
        jac.append(J)
    return {"site_pos": np.array(pos), "jacobians": np.array(jac)}


def guard_series(rows, kin, *, avg=13, win=50, consistency_window=20) -> dict:
    """All guard quantities the Goal 1 modelrate config uses, as per-cycle series."""
    from tools.analyze_state_noise_capture import compute_guard_quantities, compute_model_guard_quantities, model_point_velocities

    t = times(rows)
    v, _ = model_point_velocities(rows, kin)
    out = {"model_speed_mps": compute_model_guard_quantities(rows, velocities=v)["speed_mps"]}
    for gap in (1, 2, 5):
        out[f"model_accel_gap{gap}_mps2"] = compute_model_guard_quantities(rows, velocities=v, gap=gap)["accel_mps2"]
    fd = compute_guard_quantities(rows) if np.all(np.diff(t) > 0) else None
    if fd is not None:
        out["fd_speed_mps"] = fd["speed_mps"]
        out["fd_accel_gap1_mps2"] = fd["accel_mps2"]
        out["fd_step_m"] = fd["step_m"]
        fd5 = compute_guard_quantities(rows, gap=5, alpha=0.2)
        out["fd_accel_gap5_ema0p2_mps2"] = fd5["accel_mps2"]
    qd = arr(rows, "qd")
    out["max_abs_qd_radps"] = np.abs(qd).max(axis=1)
    out["qd_hf_rms_radps"] = qd_hf_rms_series(qd, avg_cycles=avg, window_cycles=win)
    pose = arr(rows, "tcp_pose")
    out["model_measured_mismatch_m"] = mismatch_series(pose[:, :3], v, t, consistency_window)
    return out


def section_guards(repo: Path, dyn, runs: list[dict]) -> dict:
    from hardware.pendulum_osc_transport import load_pendulum_osc_config
    from tools.analyze_state_noise_capture import replay_monitor

    cfg = load_pendulum_osc_config(repo / GOAL1_MODELRATE_CFG)
    stages = ["r1_shadow", "r2_damp", "r3_catch", "r3_flip_hold"]
    limits = {st: cfg.envelope_for(st).move_limits for st in stages}
    thresholds = {st: {k: getattr(limits[st], k) for k in (
        "qd_max_radps", "max_tcp_speed_mps", "max_tcp_accel_mps2", "accel_gap_cycles", "speed_lowpass_alpha",
        "accel_max_consecutive_violations", "accel_hard_multiple", "speed_max_consecutive_violations",
        "max_qd_hf_rms_radps", "qd_hf_avg_cycles", "qd_hf_window_cycles", "max_model_measured_mismatch_m",
        "model_consistency_window_cycles", "max_waypoint_jump_m", "tcp_rate_source", "guard_profile")} for st in stages}
    datasets = {}
    for k, rel in STILLS.items():
        datasets[k] = (load_rows(repo / rel), 500.0, "still")
    for k, rel in GOAL1_XPORT.items():
        s = json.loads((repo / rel / "summary.json").read_text())
        datasets[k] = (load_rows(repo / rel / "trace.jsonl"), float(s.get("frequency_hz") or 500.0),
                       "oscillating" if "tunedv1" in k else "move")
    # tuned_v1 split: clean prefix (before oscillation onset ~0.5 s) vs whole
    rows_v1 = datasets["xport_tunedv1_p05"][0]
    datasets["xport_tunedv1_p05_first0p45s"] = ([r for r in rows_v1 if r["time_s"] <= 0.45], 500.0, "move")
    res = {"thresholds": thresholds, "datasets": {}, "replay": {}}
    for name, (rows, hz, kind) in datasets.items():
        kin = _kin(rows, dyn)
        ser = guard_series(rows, kin)
        res["datasets"][name] = {"kind": kind, "rate_hz": hz, "n_rows": len(rows),
                                 **{k: pct(v, ps=(50, 99, 99.9, 100)) for k, v in ser.items()}}
        for st in stages:
            if len(rows) < 3:
                continue
            rep = replay_monitor(rows, limits[st], kin=kin)
            rep.pop("trips")  # vibration / consistency trips are not rate reasons: see _vibration_trip_times
            res["replay"][f"{name}|{st}"] = rep
        res["datasets"][name]["vibration_trip_first_t_s"] = _vibration_trip_times(rows, kin, limits, stages)
    # pooled clean real direct_torque moves (other poses, other configs): noise floor during motion
    pooled = {}
    for r in runs:
        if r["mode"] != "direct_torque" or r["summary"].get("termination_reason") != "duration_complete":
            continue
        rows = load_rows(r["trace"])
        kin = _kin(rows, dyn)
        ser = guard_series(rows, kin)
        for k, v in ser.items():
            pooled.setdefault(k, []).append(np.asarray(v))
    res["pooled_clean_direct_torque_runs"] = {k: pct(np.concatenate(v), ps=(50, 99, 99.9, 100)) for k, v in pooled.items()}
    res["pooled_clean_direct_torque_runs"]["n_runs"] = len(pooled.get("model_speed_mps", []))
    return res


def _vibration_trip_times(rows, kin, limits, stages) -> dict:
    """Replay the production monitor and return the first vibration ("joint velocity oscillation") and
    first model-consistency trip per stage (replay_monitor only reports rate-guard reasons)."""
    import types
    from unittest import mock

    from hardware.safety import CartesianMoveMonitor

    t = times(rows)
    out = {}
    for st in stages:
        lim = limits[st]
        clock = {"ns": 0}
        fake = types.SimpleNamespace(monotonic_ns=lambda: clock["ns"])
        first = {"vibration": None, "model_mismatch": None, "qd": None, "speed": None, "accel": None}
        with mock.patch("hardware.safety.time", fake):
            mon = CartesianMoveMonitor(lim, jacobian_available=True)
            pose0 = np.asarray(rows[0]["tcp_pose"], dtype=np.float64)
            mon.set_start(pose0, move_axis_index=0, model_reference_position=kin["site_pos"][0])
            for i in range(1, len(rows)):
                dt = float(t[i] - t[i - 1])
                clock["ns"] += int(round(dt * 1e9))
                r = rows[i]
                d = mon.check(q=r["q"], qd=r["qd"], tcp_pose=r["tcp_pose"], target_tcp_pose=pose0,
                              orientation_error_rad=0.0, axis_target_moving=True, dt_s=max(dt, 1e-6),
                              jacobian=kin["jacobians"][i])
                for reason in d.reasons:
                    key = ("vibration" if reason.startswith("joint velocity oscillation") else
                           "model_mismatch" if reason.startswith("model/measured") else
                           "qd" if reason.startswith("|qd|") else
                           "speed" if reason.startswith("TCP speed") else
                           "accel" if reason.startswith("TCP acceleration") else None)
                    if key and first[key] is None:
                        first[key] = float(t[i] - t[0])
        out[st] = first
    return out


def section_oscillation(repo: Path, dyn, runs: list[dict]) -> dict:
    from scipy import signal

    rows = load_rows(repo / GOAL1_XPORT["xport_tunedv1_p05"] / "trace.jsonl")
    fs = 500.0
    qd = arr(rows, "qd")
    tau = arr(rows, "tau_applied")
    qp = arr(rows, "qdd_pred")
    qdd = np.gradient(qd, 1 / fs, axis=0)
    per_joint = {}
    for j in range(6):
        eg = envelope_growth(qd[:, j], fs, (25, 50), t_window=(0.5, 0.95))
        f, p = signal.welch(qd[245:, j] - qd[245:, j].mean(), fs, nperseg=128)
        k = int(np.argmax(p[2:]) + 2)
        entry = {"growth_fit_0p5_to_0p95s": {kk: eg[kk] for kk in ("freq_hz", "sigma_per_s", "zeta", "env_max")},
                 "psd_peak_hz_last_0p5s": float(f[k]),
                 "env_per_100ms": [float(eg["env"][i:i + 50].mean()) for i in range(0, len(qd), 50)]}
        if eg["env_max"] > 0.005:
            f0 = eg["freq_hz"] or 35.0
            entry["qddpred_to_qdd_at_f0"] = transfer_at(qp[245:, j], qdd[245:, j], fs, f0)
            entry["qd_to_tau_at_f0"] = transfer_at(qd[245:, j], tau[245:, j], fs, f0)
        per_joint[JOINTS[j]] = entry
    # TCP twist in the oscillation band (J qd)
    kin = _kin(rows, dyn)
    tw = np.einsum("nij,nj->ni", kin["jacobians"], qd)
    b, a = signal.butter(4, (25, 50), btype="band", fs=fs)
    twb = signal.filtfilt(b, a, tw, axis=0)
    env = np.abs(signal.hilbert(twb, axis=0))
    twist_amp = {lab: float(env[-60:, i].max()) for i, lab in enumerate(["vx_mps", "vy_mps", "vz_mps", "wx_radps", "wy_radps", "wz_radps"])}
    # tcp accel amplitude (vector) in band
    acc = np.gradient(twb[:, :3], 1 / fs, axis=0)
    twist_amp["linear_accel_peak_mps2"] = float(np.linalg.norm(acc, axis=1)[-60:].max())
    # Is there a 25-50 Hz peak in qd in other real traces (structural-mode test)?
    band_ratio = []
    for r in runs:
        if r["mode"] != "direct_torque":
            continue
        rr = load_rows(r["trace"])
        if len(rr) < 1000:
            continue
        q_d = arr(rr, "qd")
        for j in range(6):
            x = q_d[:, j] - q_d[:, j].mean()
            if np.std(x) < 1e-4:
                continue
            f, p = signal.welch(x, fs, nperseg=256)
            inb = (f >= 25) & (f <= 50)
            nb = ((f >= 10) & (f < 25)) | ((f > 50) & (f <= 80))
            band_ratio.append({"run": r["name"], "joint": JOINTS[j], "ratio_band_over_neighbours": float(p[inb].mean() / max(p[nb].mean(), 1e-300)),
                               "peak_hz_in_10_80": float(f[(f >= 10) & (f <= 80)][np.argmax(p[(f >= 10) & (f <= 80)])])})
    vals = np.array([x["ratio_band_over_neighbours"] for x in band_ratio]) if band_ratio else np.zeros(0)
    tq = load_rows(repo / GOAL1_XPORT["xport_tq_p05"] / "trace.jsonl")
    qd_tq = arr(tq, "qd")
    tq_band = {}
    for j in range(6):
        x = qd_tq[:, j] - qd_tq[:, j].mean()
        if np.std(x) < 1e-5:
            continue
        f, p = signal.welch(x, fs, nperseg=256)
        inb = (f >= 25) & (f <= 50)
        nb = ((f >= 10) & (f < 25)) | ((f > 50) & (f <= 80))
        tq_band[JOINTS[j]] = float(p[inb].mean() / max(p[nb].mean(), 1e-300))
    return {
        "trace": GOAL1_XPORT["xport_tunedv1_p05"], "config": "config/ur5e_real_pendulum_goal1_osc_tuned_v1.yaml",
        "duration_s": float(times(rows)[-1]), "termination": json.loads((repo / GOAL1_XPORT["xport_tunedv1_p05"] / "summary.json").read_text())["termination_reason"],
        "per_joint": per_joint, "tcp_band_amplitude_last_120ms": twist_amp,
        "other_real_direct_torque_qd_25_50Hz_band_ratio": {**pct(vals, ps=(50, 90, 99, 100)),
                                                          "top": sorted(band_ratio, key=lambda x: -x["ratio_band_over_neighbours"])[:6]},
        "xport_tq_p05_25_50Hz_band_ratio": tq_band,
    }


def linearize_controller(config_path: Path, q0: np.ndarray, dyn, *, eps_q: float = 1e-6, eps_qd: float = 1e-5) -> dict:
    """Finite-difference K = -dtau/dq, D = -dtau/dqd of the REAL loop's controller
    (XAxisCartesianImpedanceController from the config, state built as the real direct_torque loop does:
    no gravity term, J and M from the local MuJoCo model) at rest at q0."""
    from hardware.direct_torque_transport import _load_impedance_bundle
    from controller_core.x_axis_cartesian_impedance import XAxisCartesianImpedanceController

    imp_cfg, _safety, _hz = _load_impedance_bundle(Path(config_path))
    ctrl0 = XAxisCartesianImpedanceController(imp_cfg)

    def state(q, qd):
        pos, quat, J = dyn.fk_and_jacobian(q)
        _J2, M = dyn.jacobian_and_mass_matrix(q)
        tw = J @ qd
        return {"time": 0.0, "q": q.copy(), "qd": qd.copy(), "ee_pos": np.asarray(pos), "ee_quat": np.asarray(quat),
                "ee_lin_vel": tw[:3], "ee_ang_vel": tw[3:], "jacobian": J, "mass_matrix": M,
                "target_x": float(x0[0]), "target_x_vel": 0.0, "target_x_accel": None, "transport_axis_index": 0, "dt_s": DT_500}

    x0 = np.asarray(dyn.fk_and_jacobian(q0)[0])
    s0 = state(q0, np.zeros(6))
    ctrl0.reset_from_state(s0)

    def tau_at(q, qd):
        c = copy.deepcopy(ctrl0)
        return np.asarray(c.compute(state(q, qd)).tau, dtype=np.float64)

    t0 = tau_at(q0, np.zeros(6))
    K = np.zeros((6, 6))
    D = np.zeros((6, 6))
    for k in range(6):
        e = np.zeros(6)
        e[k] = 1.0
        K[:, k] = -(tau_at(q0 + eps_q * e, np.zeros(6)) - tau_at(q0 - eps_q * e, np.zeros(6))) / (2 * eps_q)
        D[:, k] = -(tau_at(q0, eps_qd * e) - tau_at(q0, -eps_qd * e)) / (2 * eps_qd)
    _J, M = dyn.jacobian_and_mass_matrix(q0)
    return {"K": K, "D": D, "M": np.asarray(M), "tau0": t0}


def section_loop_model(repo: Path, dyn, osc: dict) -> dict:
    rows = load_rows(repo / GOAL1_XPORT["xport_tunedv1_p05"] / "trace.jsonl")
    q0 = np.asarray(rows[0]["q"], dtype=np.float64)
    out = {"q0": q0.tolist(), "configs": {}}
    measured_gain = osc["per_joint"]["wrist_1"].get("qddpred_to_qdd_at_f0", {}).get("gain")
    gains = {"g1.0": 1.0, "g0.5": 0.5}
    if measured_gain:
        gains[f"g_meas_wrist1_{measured_gain:.2f}"] = float(measured_gain)
    for name, rel in CFG_BY_NAME.items():
        lin = linearize_controller(repo / rel, q0, dyn)
        entry = {"diag_D_nm_s_per_rad": np.diag(lin["D"]).tolist(), "diag_K_nm_per_rad": np.diag(lin["K"]).tolist(),
                 "diag_M_kgm2": np.diag(lin["M"]).tolist(),
                 "diag_D_over_M_per_s": (np.diag(lin["D"]) / np.diag(lin["M"])).tolist(), "modes": {}}
        for gname, g in gains.items():
            for d in range(0, 7):
                r = discrete_delay_loop_modes(lin["M"], lin["K"], lin["D"], delay_steps=d, gain=g)
                entry["modes"][f"{gname}|d{d}"] = r
        out["configs"][name] = entry
    return out


def section_friction_hold(repo: Path, dyn, runs: list[dict]) -> dict:
    """Residual joint friction after UR firmware compensation (directTorque(friction_comp=True)).

    residual = M(q) (qdd_pred - qdd_meas) = tau_applied - c(q, qd) - M qdd_meas (gravity is added by
    PolyScope, so model gravity error also lands here). Transports move each joint mostly one way, so the
    Coulomb term is only identifiable when runs of the same config at the same start pose are POOLED across
    +/- moves: rows are grouped by (config, start q rounded to 0.05 rad) and fitted with one offset per group."""
    from scipy.signal import savgol_filter

    groups: dict = {}
    stiction = {j: [] for j in range(6)}
    holds = []
    sets = [(r["name"], r["trace"], r["summary"]) for r in runs if r["mode"] == "direct_torque"]
    sets.append(("xport_tq_p05", repo / GOAL1_XPORT["xport_tq_p05"] / "trace.jsonl",
                 json.loads((repo / GOAL1_XPORT["xport_tq_p05"] / "summary.json").read_text())))
    for name, tr, s in sets:
        rows = load_rows(tr)
        if len(rows) < 500 or "qdd_pred" not in rows[0]:
            continue
        q = arr(rows, "q")
        qd = arr(rows, "qd")
        tau = arr(rows, "tau_applied")
        qp = arr(rows, "qdd_pred")
        ok = np.all(np.isfinite(qp), axis=1) & ~stale_mask(q)
        qdd = savgol_filter(qd, 21, 2, deriv=1, delta=DT_500, axis=0)
        Ms = np.array([dyn.jacobian_and_mass_matrix(qq)[1] for qq in q[::5]])
        Ms = np.repeat(Ms, 5, axis=0)[: len(q)]
        resid = np.einsum("nij,nj->ni", Ms, np.where(ok[:, None], qp - qdd, 0.0))
        key = (Path(str(s.get("config_path") or "?")).name, tuple(np.round(q[0] / 0.05).astype(int).tolist()))
        g = groups.setdefault(key, {"runs": [], "qd": [], "r": []})
        g["runs"].append(name)
        g["qd"].append(qd[ok])
        g["r"].append(resid[ok])
        if s.get("termination_reason") != "duration_complete":
            continue
        for j in range(6):
            still = ok & (np.abs(qd[:, j]) < 1e-20)
            if still.sum() > 200:
                # torque the joint held without moving (offset-removed): lower bound on breakaway friction
                stiction[j].append(float(np.percentile(np.abs(tau[still, j] - np.median(tau[still, j])), 99)))
        md = float(s.get("move_duration_s") or 0)
        t = times(rows)
        h = t > md + 0.5
        if h.sum() > 200:
            pos = arr(rows, "tcp_pose")[:, :3]
            tx = np.asarray([r.get("target_x", np.nan) for r in rows], dtype=np.float64)
            slope = np.polyfit(t[h], pos[h], 1)[0]
            tgt = s.get("target_x_delta_m")
            ach = s.get("achieved_x_delta_m")
            holds.append({"run": name, "config": s.get("config_path"), "target_dx_m": tgt,
                          "achieved_frac": (float(ach) / float(tgt)) if (tgt and ach is not None) else None,
                          "hold_final_x_err_m": float(tx[-1] - pos[-1, 0]),
                          "hold_creep_mps": slope.tolist(), "hold_mean_abs_tau_nm": np.abs(tau[h]).mean(0).tolist()})
    fits = {j: [] for j in range(6)}
    for key, g in groups.items():
        qd_all = np.concatenate(g["qd"])
        r_all = np.concatenate(g["r"])
        for j in range(6):
            fit = fit_coulomb_viscous(qd_all[:, j], r_all[:, j], qd_min=0.01)
            if fit is not None:
                fit.update(config=key[0], n_runs=len(g["runs"]))
                fits[j].append(fit)
    agg = {}
    for j in range(6):
        fj = [f for f in fits[j] if f["r2"] is not None and f["r2"] > 0.3 and f["n"] > 200]
        agg[JOINTS[j]] = {"n_groups_fit_r2_gt_0p3": len(fj), "n_groups_fit": len(fits[j]),
                          "coulomb_nm": pct([f["coulomb_nm"] for f in fj], ps=(0, 50, 100)),
                          "viscous_nm_s_per_rad": pct([f["viscous_nm_s_per_rad"] for f in fj], ps=(0, 50, 100)),
                          "r2": pct([f["r2"] for f in fj], ps=(0, 50, 100)),
                          "fits": fj,
                          "held_without_moving_p99_abs_tau_nm": pct(stiction[j], ps=(10, 50, 90, 100))}
    fr = [h["achieved_frac"] for h in holds if h["achieved_frac"] is not None]
    return {"residual_friction": agg, "hold": {"n_runs": len(holds), "achieved_frac": pct(fr, ps=(0, 10, 50, 90, 100)),
                                               "final_x_err_m": pct([abs(h["hold_final_x_err_m"]) for h in holds], ps=(50, 90, 100)),
                                               "creep_x_mps": pct([abs(h["hold_creep_mps"][0]) for h in holds], ps=(50, 90, 100)),
                                               "runs": holds}}


# =====================================================================================================
# Model assembly
# =====================================================================================================


def build_noise_model(det: dict) -> dict:
    rest = det["rest_noise"]
    stills = list(rest.values())
    q_std = np.array([[pj["std_rad"] for pj in s["q_per_joint"]] for s in stills])
    q_lsb = [np.median([s["q_per_joint"][j]["quantization_step_rad"] or np.nan for s in stills]) for j in range(6)]
    tim = det["timing"]["direct_torque_500hz"]
    rs = [s["robot_steps"] for s in stills]
    osc = det["oscillation"]
    lm = det["loop_model"]
    fh = det["friction_hold"]
    qdc = det["qd_channel"]
    srcs_still = [s["source"] for s in stills]

    def joint_dict(vals):
        return {JOINTS[j]: float(vals[j]) for j in range(6)}

    w1 = osc["per_joint"]["wrist_1"].get("qddpred_to_qdd_at_f0", {})
    w2 = osc["per_joint"]["wrist_2"].get("qddpred_to_qdd_at_f0", {})
    model = {
        "schema": "real_noise_model/v1",
        "created": "2026-12-04",
        "how_to_use": ("Per quantity: 'realistic' = typical real level, 'worst' = worst observed in our logs. "
                       "Tags: MEASURED (direct from logs), MODEL (derived through a stated model), ASSUMED (no data). "
                       "Units are SI (rad, rad/s, m, s, Nm) unless the key says otherwise."),
        "joint_order": JOINTS,
        "joint_position_noise": {
            "tag": "MEASURED",
            "distribution": "normal, white (flat PSD 1-125 Hz, lag-1 autocorr |r|<0.04), independent across joints (|corr|<0.04), no tones",
            "std_rad": {"realistic": joint_dict(q_std.mean(0)), "worst": joint_dict(q_std.max(0))},
            "quantization_step_rad": joint_dict(q_lsb),
            "apply_to": "q reported to the controller each cycle (not to the plant). Not reflected in qd (see joint_velocity).",
            "source": srcs_still, "n": int(sum(s["n_rows"] for s in stills)),
        },
        "joint_velocity": {
            "tag": "MEASURED",
            "at_rest": "exactly 0.0 on 100% of samples at all three still poses (RTDE actual_qd is NOT d(q)/dt of the noisy q)",
            "deadband": ("qd is reported as 0 / denormal (<1e-20) for a joint whose true speed is below ~1-2 mrad/s; "
                         "see qd_exact_zero_frac_when_true_speed_0p5_to_2_mradps in analysis_details.json"),
            "lag_cycles_vs_smoothed_dq_dt": {JOINTS[j]: qdc["qd_vs_savgol_dq_dt"][JOINTS[j]]["lag_cycles"].get("p50") for j in range(6)},
            "gain_vs_smoothed_dq_dt": {JOINTS[j]: qdc["qd_vs_savgol_dq_dt"][JOINTS[j]]["gain"].get("p50") for j in range(6)},
            "hf_rms_radps_on_clean_real_moves": qdc["hf_rms_clean_runs_pooled"],
            "sim_recipe": ("qd_reported = 0 if |qd_true| < deadband_radps else qd_true + N(0, hf_std); "
                           "deadband_radps ~ 0.0015 (MODEL), hf_std ~ 1e-4 rad/s (MODEL, from the clean-move hf-RMS p50)"),
            "deadband_radps": {"realistic": 0.0015, "worst": 0.004, "tag": "MODEL",
                               "basis": "speed at which >=50 % of reports are exactly 0: ~1-2 mrad/s (pan, wrists), ~0.5 mrad/s (lift); <10 % zero above 4-8 mrad/s"},
            "white_std_radps": {"realistic": 1.0e-4, "worst": float(qdc["hf_rms_clean_runs_pooled"].get("p99.9", 1e-3)), "tag": "MODEL"},
            "source": "outputs/hardware_transport_remote/hardware_transport/direct_torque_*/trace.jsonl + outputs/real_pendulum/xport_*",
        },
        "tcp_pose_noise": {
            "tag": "MEASURED",
            "pos_std_m": {"realistic": float(np.mean([np.mean(s["tcp_pos_std_m"]) for s in stills])),
                          "worst_axis": float(np.max([np.max(s["tcp_pos_std_m"]) for s in stills]))},
            "rot_std_rad": {"realistic": float(np.mean([np.mean(s["tcp_rot_std_rad"]) for s in stills])),
                            "worst_axis": float(np.max([np.max(s["tcp_rot_std_rad"]) for s in stills]))},
            "note": "tcp_pose noise is consistent with FK of the q noise (see analysis_details rest_noise.*.tcp_minus_fk_resid_std_m): generate it from noisy q, not independently.",
            "source": srcs_still,
        },
        "control_period": {
            "tag": "MEASURED", "nominal_s": DT_500, "loop": "host sleep-based fixed deadline grid, not synchronised to the robot clock",
            "distribution": "empirical percentiles (ms) of 2 ms + lateness_i - lateness_{i-1}",
            "percentiles_ms": tim["derived_period_ms"], "lateness_ms": tim["lateness_ms"],
            "p_lateness_gt_ms": tim["p_lateness_gt"],
            "source": "outputs/hardware_transport_remote/hardware_transport/direct_torque_*/trace.jsonl (lateness_ms)",
            "n": tim["n_cycles"],
        },
        "state_read": {
            "tag": "MEASURED",
            "p_repeated_sample_per_cycle": {"realistic": float(np.mean([s["stale_rows_all_q_identical"]["p"] for s in stills])),
                                             "worst": float(max(tim["stale_rows_all_q_identical"]["p_per_run"].get("p100", 0),
                                                                max(s["stale_rows_all_q_identical"]["p"] for s in stills)))},
            "p_skipped_robot_sample_per_cycle": {"realistic": float(np.mean([r["p_skip"] for r in rs])), "worst": float(max(r["p_skip"] for r in rs))},
            "max_consecutive_repeats": int(max([s["stale_rows_all_q_identical"]["max_run"] for s in stills] +
                                               [int(k) for k in tim["stale_rows_all_q_identical"]["run_length_counts"]] or [0])),
            "robot_timestamp_repeat_is_not_stale": "when robot_timestamp repeats, q still changed on most of those reads (see analysis_details); detect staleness from the data, not the timestamp",
            "startup_stale_trips": det["timing"]["termination_counts_by_mode"],
            "source": srcs_still + ["direct_torque traces (all-6-q-identical rows)"],
        },
        "actuation": {
            "delay": {
                "tag": "MEASURED (one self-excited event) + MODEL (mapping to sim steps)",
                "forward_path_lag_ms_at_oscillation": {"wrist_1": w1.get("delay_ms_if_pure_delay"), "wrist_2": w2.get("delay_ms_if_pure_delay")},
                "sim_actuation_delay_steps": {"realistic": 3, "worst": 4,
                                              "note": "MODEL: measured wrist forward-path lag 7.6-8.5 ms (31-35 Hz bins) = d*2 ms + ~1 ms zero-order hold; d=3 -> ~7 ms, d=4 -> ~9 ms. Loop model reproduces 30-36 Hz growth for tuned_v1 at d=3-4."},
                "distribution": "NOT IDENTIFIABLE from the logs (closed loop, no external excitation above ~5 Hz); only the tuned_v1 oscillation gives a usable estimate",
                "source": GOAL1_XPORT["xport_tunedv1_p05"],
            },
            "torque_to_accel_gain_vs_model": {
                "tag": "MEASURED (one event, 31-35 Hz)",
                "wrist_1": w1.get("gain"), "wrist_2": w2.get("gain"),
                "note": "measured |qdd| / |M^-1 tau| of the local model (no pendulum payload in the model). <1 means the real wrist accelerates less than the model predicts (payload inertia / torque gain).",
                "sim_recipe": "multiply applied wrist torque by U(0.45, 1.0) or add the pendulum payload inertia to the wrist bodies; shoulder/elbow not identified",
            },
            "torque_ripple": {"tag": "NOT AVAILABLE", "note": "no actual_current / actual_joint_torques logged"},
        },
        "oscillatory_mode": {
            "tag": "MEASURED + MODEL",
            "observed": {"config": osc["config"], "freq_hz": osc["per_joint"]["wrist_1"]["growth_fit_0p5_to_0p95s"]["freq_hz"],
                         "sigma_per_s": osc["per_joint"]["wrist_1"]["growth_fit_0p5_to_0p95s"]["sigma_per_s"],
                         "zeta": osc["per_joint"]["wrist_1"]["growth_fit_0p5_to_0p95s"]["zeta"],
                         "joints": "wrist_1, wrist_2 dominant; shoulder_lift, elbow coupled",
                         "tcp_band_amplitude": osc["tcp_band_amplitude_last_120ms"]},
            "kind": "control-loop instability (delay x joint/rotational damping), not a structural resonance; see report",
            "sim_recipe": "reproduce with actuation_delay_steps>=3; no extra structural mode needs to be injected",
        },
        "friction_residual_after_firmware_comp": {
            "tag": "MEASURED (residual = M(q)(qdd_pred - qdd_meas), local model, includes model error)",
            "per_joint": fh["residual_friction"],
            "hold": {k: v for k, v in fh["hold"].items() if k != "runs"},
            "note": "real runs use directTorque(friction_comp=True): this is what remains after UR firmware compensation",
        },
        "pendulum_encoder": {"tag": "NOT AVAILABLE",
                             "note": "no saved AMT22 sample logs in the repo or downloads (bench numbers only in docs/hardware/PENDULUM_ENCODER.md: 1.000 ms mean period, p99 1.001, max 1.002 ms, 0/9910 lost; 14-bit)"},
        "loop_model_summary": {k: {kk: vv for kk, vv in v.items() if kk != "modes"} for k, v in lm["configs"].items()},
    }
    return model


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items() if not (isinstance(v, np.ndarray) and v.size > 64)}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, Path):
        return _rel(o)
    return o


def run_all(repo: Path, out_dir: Path) -> dict:
    from hardware.local_dynamics import LocalMujocoDynamics

    dyn = LocalMujocoDynamics()
    runs = remote_runs(repo)
    det = {"inputs": {"stills": STILLS, "goal1_transports": GOAL1_XPORT, "remote_dir": REMOTE_DIR,
                      "n_remote_runs_by_mode": {m: sum(1 for r in runs if r["mode"] == m) for m in sorted({r["mode"] for r in runs})}}}
    print("[rest]", flush=True)
    det["rest_noise"] = section_rest_noise(repo, dyn)
    print("[timing]", flush=True)
    det["timing"] = section_timing(runs)
    print("[qd]", flush=True)
    det["qd_channel"] = section_qd_channel(runs, {k: repo / v for k, v in GOAL1_XPORT.items()})
    print("[oscillation]", flush=True)
    det["oscillation"] = section_oscillation(repo, dyn, runs)
    print("[loop model]", flush=True)
    det["loop_model"] = section_loop_model(repo, dyn, det["oscillation"])
    print("[friction/hold]", flush=True)
    det["friction_hold"] = section_friction_hold(repo, dyn, runs)
    print("[guards]", flush=True)
    det["guards"] = section_guards(repo, dyn, runs)
    model = build_noise_model(det)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "analysis_details.json").write_text(json.dumps(_jsonable(det), indent=1), encoding="utf-8")
    (out_dir / "noise_model_measured.json").write_text(json.dumps(_jsonable(model), indent=1), encoding="utf-8")
    return det


def rebuild_model_from_details(out_dir: Path) -> None:
    """Re-assemble noise_model_measured.json from an existing analysis_details.json (no data reload)."""
    det = json.loads((out_dir / "analysis_details.json").read_text(encoding="utf-8"))
    (out_dir / "noise_model_measured.json").write_text(json.dumps(_jsonable(build_noise_model(det)), indent=1), encoding="utf-8")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=REPO_ROOT / "outputs" / "real_noise_model_2026-12-03")
    p.add_argument("--rebuild-model-only", action="store_true",
                   help="only re-assemble noise_model_measured.json from <out>/analysis_details.json")
    a = p.parse_args()
    os.chdir(REPO_ROOT)
    if a.rebuild_model_only:
        rebuild_model_from_details(a.out)
        print(f"[done] rebuilt {a.out}/noise_model_measured.json")
        return 0
    run_all(REPO_ROOT, a.out)
    print(f"[done] wrote {a.out}/noise_model_measured.json and analysis_details.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
