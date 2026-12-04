"""Synthetic-data tests for the deterministic pieces of tools/analysis/fit_real_noise_model.py.

No robot, no MuJoCo: every input here is generated with a known answer."""

from __future__ import annotations

import numpy as np
import pytest

from tools.analysis.fit_real_noise_model import (
    discrete_delay_loop_modes,
    envelope_growth,
    fit_coulomb_viscous,
    mismatch_series,
    pct,
    psd_colour_and_tones,
    qd_hf_rms_series,
    quantization_step,
    robot_step_categories,
    run_lengths,
    stale_mask,
    transfer_at,
)


def test_pct_reports_max_and_n_and_handles_empty():
    out = pct(np.arange(101.0), ps=(50, 100))
    assert out == {"p50": 50.0, "p100": 100.0, "n": 101}
    assert pct([]) == {"n": 0}


def test_quantization_step_recovers_lsb_despite_noise_multiples():
    rng = np.random.default_rng(0)
    lsb = 3.6e-6
    x = np.round(rng.normal(0.0, 15e-6, 5000) / lsb) * lsb + 2.0
    # float32-like representation jitter far below the floor must not be picked up
    x = x + rng.normal(0.0, 1e-9, x.size)
    step = quantization_step(x)
    assert step == pytest.approx(lsb, rel=0.05)


def test_quantization_step_none_for_constant_signal():
    assert quantization_step(np.ones(100)) is None


def test_psd_white_noise_is_flat_and_a_tone_is_found():
    rng = np.random.default_rng(1)
    fs = 500.0
    n = 20000
    white = rng.normal(0, 1.0, n)
    r = psd_colour_and_tones(white, fs)
    assert abs(r["psd_slope"]) < 0.15
    assert r["tones"] == []
    t = np.arange(n) / fs
    r2 = psd_colour_and_tones(white + 0.5 * np.sin(2 * np.pi * 37.0 * t), fs)
    assert any(abs(tn["freq_hz"] - 37.0) < 1.0 for tn in r2["tones"])
    # random walk is red (slope ~ -2)
    r3 = psd_colour_and_tones(np.cumsum(white), fs)
    assert r3["psd_slope"] < -1.5


def test_stale_mask_and_run_lengths():
    q = np.array([[0, 0], [1, 0], [1, 0], [1, 0], [2, 1], [2, 2], [2, 2]], dtype=float)
    m = stale_mask(q)
    assert m.tolist() == [False, False, True, True, False, False, True]
    assert sorted(run_lengths(m).tolist()) == [1, 2]
    assert run_lengths(np.zeros(0, dtype=bool)).size == 0


def test_robot_step_categories():
    rt = np.array([0.0, 0.002, 0.004, 0.004, 0.008, 0.010])
    c = robot_step_categories(rt)
    assert c["counts"] == {"0": 1, "1": 3, "2": 1}
    assert c["p_repeat"] == pytest.approx(0.2)
    assert c["p_skip"] == pytest.approx(0.2)


def _hf_reference(qd, avg=13, win=50):
    """Literal loop mirroring CartesianMoveMonitor._check_qd_oscillation."""
    from collections import deque

    hist = deque(maxlen=avg)
    hf = deque(maxlen=win)
    out = []
    for row in qd:
        hist.append(np.asarray(row, dtype=float))
        if len(hist) < avg:
            continue
        mean = sum(hist) / avg
        hf.append((hist[avg // 2] - mean) ** 2)
        if len(hf) < win:
            continue
        out.append(float(np.sqrt(sum(hf) / win).max()))
    return np.array(out)


def test_qd_hf_rms_matches_literal_monitor_loop():
    rng = np.random.default_rng(2)
    qd = rng.normal(0, 0.01, (400, 6)) + np.linspace(0, 1, 400)[:, None]
    np.testing.assert_allclose(qd_hf_rms_series(qd), _hf_reference(qd), rtol=1e-9, atol=1e-12)


def test_qd_hf_rms_matches_production_monitor():
    """Cross-check against the real CartesianMoveMonitor (numpy-only code path, no RTDE)."""
    safety = pytest.importorskip("hardware.safety")
    rng = np.random.default_rng(3)
    t = np.arange(300) * 0.002
    qd = np.zeros((300, 6))
    qd[:, 3] = 0.05 * np.sin(2 * np.pi * 35.0 * t) + rng.normal(0, 1e-3, 300)
    lim = safety.CartesianMoveLimits(max_qd_hf_rms_radps=10.0, tcp_rate_source="finite_difference")
    mon = safety.CartesianMoveMonitor(lim, jacobian_available=False)
    pose0 = np.array([0.4, 0.0, 0.3, 0.0, 0.0, 0.0])
    mon.set_start(pose0, move_axis_index=0)
    got = []
    for i in range(300):
        d = mon.check(q=np.zeros(6), qd=qd[i], tcp_pose=pose0, target_tcp_pose=pose0,
                      orientation_error_rad=0.0, axis_target_moving=True, dt_s=0.002)
        if "qd_hf_rms_radps" in d.details:
            got.append(d.details["qd_hf_rms_radps"])
    np.testing.assert_allclose(np.array(got), qd_hf_rms_series(qd), rtol=1e-9, atol=1e-12)


def test_qd_hf_rms_stale_read_artifact_scales_with_accel():
    """A repeated (stale) qd sample during constant acceleration a adds ~ sqrt(p(1-p)) * a * dt of RMS."""
    rng = np.random.default_rng(4)
    a, dt, p = 25.0, 0.002, 0.25
    qd = a * dt * np.arange(3000)
    stale = rng.random(3000) < p
    rep = qd.copy()
    for i in range(1, len(rep)):
        if stale[i]:
            rep[i] = rep[i - 1]
    hf = qd_hf_rms_series(rep[:, None])
    assert np.median(hf) == pytest.approx(np.sqrt(p * (1 - p)) * a * dt, rel=0.3)
    assert qd_hf_rms_series(qd[:, None]).max() < 1e-9  # a pure ramp is not "oscillation"


def test_envelope_growth_recovers_frequency_and_sigma():
    fs = 500.0
    t = np.arange(0, 1.0, 1 / fs)
    x = 1e-3 * np.exp(12.0 * t) * np.sin(2 * np.pi * 35.0 * t)
    r = envelope_growth(x, fs, (25, 50), t_window=(0.3, 0.85))
    assert r["freq_hz"] == pytest.approx(35.0, rel=0.03)
    assert r["sigma_per_s"] == pytest.approx(12.0, rel=0.1)
    assert r["zeta"] == pytest.approx(-12.0 / (2 * np.pi * 35.0), rel=0.1)


def test_transfer_at_recovers_pure_delay_and_gain():
    rng = np.random.default_rng(5)
    fs = 500.0
    x = rng.normal(0, 1, 20000)
    d = 4
    y = 0.5 * np.concatenate([np.zeros(d), x[:-d]])
    r = transfer_at(x, y, fs, 35.0, nperseg=256)
    assert r["gain"] == pytest.approx(0.5, rel=0.05)
    assert r["delay_ms_if_pure_delay"] == pytest.approx(d / fs * 1e3, abs=0.3)
    assert r["coherence"] > 0.95


def test_delay_loop_damping_instability_frequency():
    """1-DOF inertia J under pure damping D with an n-step delay: stable without delay; unstable once
    the phase from the delay reaches 90 deg at the gain-crossover, oscillating near 1/(4 T_total)."""
    J, dt = np.array([[0.1]]), 0.002
    D = np.array([[40.0]])  # D/J = 400 /s
    K = np.zeros((1, 1))
    r0 = discrete_delay_loop_modes(J, K, D, delay_steps=0, dt=dt)
    assert r0["stable"]
    r3 = discrete_delay_loop_modes(J, K, D, delay_steps=3, dt=dt)
    assert not r3["oscillatory_stable"]
    f = r3["least_stable_oscillatory"]["freq_hz"]
    # total lag ~ 3 steps + half a step of zero-order hold = 7 ms -> 1/(4*7ms) ~ 36 Hz (larger when D/J
    # is not >> omega, since the loop then needs less phase); just bracket it.
    assert 30.0 < f < 60.0
    # halving the plant gain restores stability at this delay
    rhalf = discrete_delay_loop_modes(J, K, D, delay_steps=3, dt=dt, gain=0.25)
    assert rhalf["oscillatory_stable"]


def test_fit_coulomb_viscous_recovers_parameters():
    rng = np.random.default_rng(6)
    qd = rng.uniform(-0.3, 0.3, 4000)
    tau = 6.4 * np.sign(qd) + 2.0 * qd + 0.3 + rng.normal(0, 0.2, qd.size)
    f = fit_coulomb_viscous(qd, tau, qd_min=0.01)
    assert f["coulomb_nm"] == pytest.approx(6.4, abs=0.05)
    assert f["viscous_nm_s_per_rad"] == pytest.approx(2.0, abs=0.2)
    assert f["offset_nm"] == pytest.approx(0.3, abs=0.05)
    # one-sided motion: Coulomb and offset are not separable -> refuse
    assert fit_coulomb_viscous(np.abs(qd) + 0.02, tau) is None


def test_mismatch_series_zero_for_consistent_motion():
    t = np.arange(200) * 0.002
    v = np.column_stack([0.1 * np.ones(200), np.zeros(200), np.zeros(200)])
    pos = np.cumsum(v * 0.002, axis=0)
    mm = mismatch_series(pos, v, t, window=20)
    assert mm.max() < 1e-12
    pos_bad = pos.copy()
    pos_bad[100:, 0] += 0.005
    assert mismatch_series(pos_bad, v, t, window=20).max() == pytest.approx(0.005, rel=1e-6)
