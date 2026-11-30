"""Synthetic round-trip tests for controller_core.cartpole.pendulum_sysid."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from controller_core.cartpole.pendulum_sysid import (
    RAD_PER_COUNT, decide_sign, fit_free_swing, segment_releases, zero_counts_from_fit,
)

W0 = 10.8334
W2 = W0 ** 2
B_I = 0.42
MU_I = 4.2
EPS = 0.02
PHI0_DEG = 37.0  # arbitrary encoder zero offset of the hanging equilibrium
PHI0 = np.deg2rad(PHI0_DEG)


def _truth_rhs(_t, y):
    return (y[1], -W2 * np.sin(y[0] - PHI0) - B_I * y[1] - MU_I * np.tanh(y[1] / EPS))


def ringdown(amp, t_end, rng, hold_s=0.0, rest_s=2.0):
    """1 kHz quantized samples: hold at amplitude, release, ring down, then rest.
    Returns t(s), counts(float)."""
    dt = 1e-3
    t_sw = np.arange(0.0, t_end, dt)
    sol = solve_ivp(_truth_rhs, (0, t_end), [PHI0 + amp, 0.0], t_eval=t_sw,
                    method="DOP853", rtol=1e-10, atol=1e-12, max_step=1e-3)
    phi = sol.y[0]
    # stiction: after the rod's last turning point it stays put -> freeze when |v| tiny and slow
    v = sol.y[1]
    small = np.nonzero(np.abs(v) < 0.02)[0]
    small = small[np.abs(phi[small] - PHI0) < np.arcsin(MU_I / W2) * 1.0]
    if len(small):
        phi[small[0]:] = phi[small[0]]
    hold = np.full(int(hold_s / dt), phi[0])
    rest = np.full(int(rest_s / dt), phi[-1])
    full = np.concatenate([hold, phi, rest])
    t = np.arange(len(full)) * dt
    counts = np.round(full / RAD_PER_COUNT) + rng.integers(-0, 1, len(full))
    return t, counts


def build_log(amps, rng, hold=0.8):
    ts, cs, off = [], [], 0.0
    c_off = 0.0
    for a in amps:
        t, c = ringdown(a, 9.0, rng, hold_s=hold)
        ts.append(t + off + 0.0)
        cs.append(c)
        off += t[-1] + 0.001
    t = np.concatenate(ts)
    c = np.concatenate(cs)
    jitter = rng.normal(0, 0.0, len(t))
    return t + jitter, c


def test_roundtrip_three_amplitudes():
    rng = np.random.default_rng(1)
    t, c = build_log([0.2, 0.6, 1.5], rng)
    segs = segment_releases(t, c)
    assert len(segs) == 3
    fit = fit_free_swing(segs)
    assert fit.success
    assert fit.omega0_radps == pytest.approx(W0, rel=0.005)
    assert fit.b_over_I == pytest.approx(B_I, rel=0.15)
    assert fit.mu_over_I == pytest.approx(MU_I, rel=0.15)
    assert abs(np.rad2deg(fit.phi0_rad) - PHI0_DEG) < 0.2
    assert not fit.b_mu_degenerate
    assert fit.amplitude_span > 3
    for w in fit.segment_omega_radps:
        assert w == pytest.approx(W0, rel=0.02)
    assert zero_counts_from_fit(fit) == int(round(PHI0 / RAD_PER_COUNT)) or \
        abs(zero_counts_from_fit(fit) - PHI0 / RAD_PER_COUNT) < 0.2 * np.pi / 180 / RAD_PER_COUNT


def test_roundtrip_with_timestamp_jitter_and_quantization_noise():
    rng = np.random.default_rng(2)
    t, c = build_log([0.25, 0.7, 1.4], rng)
    t = t + rng.normal(0, 5e-5, len(t))  # 50 us timestamp jitter (sorted order preserved)
    t = np.maximum.accumulate(t + np.arange(len(t)) * 1e-9)
    fit = fit_free_swing(segment_releases(t, c))
    assert fit.omega0_radps == pytest.approx(W0, rel=0.005)
    assert abs(np.rad2deg(fit.phi0_rad) - PHI0_DEG) < 0.2


def test_single_amplitude_flags_degenerate():
    rng = np.random.default_rng(3)
    t, c = build_log([0.8], rng)
    segs = segment_releases(t, c)
    assert len(segs) == 1
    fit = fit_free_swing(segs)
    assert fit.b_mu_degenerate
    assert fit.omega0_radps == pytest.approx(W0, rel=0.005)


def test_segmentation_with_hand_held_periods_between():
    """Hand moves the rod around (non-free) before each release; rests in between."""
    rng = np.random.default_rng(4)
    dt = 1e-3
    parts_t, parts_c = [], []
    t0 = 0.0
    for amp in (0.3, 1.2):
        t, c = ringdown(amp, 9.0, rng, hold_s=0.5)
        # non-free hand motion first: 1.5 s overshooting to a LARGER excursion, then settling at amp
        th = np.arange(0, 1.5, dt)
        hand = PHI0 + np.interp(th, [0, 0.5, 1.0, 1.5], [0, amp * 1.7, amp * 0.3, amp])
        hand_c = np.round(hand / RAD_PER_COUNT)
        parts_c += [hand_c, c]
        parts_t += [th + t0, t + t0 + 1.5]
        t0 += 1.5 + t[-1] + dt
    t = np.concatenate(parts_t)
    c = np.concatenate(parts_c)
    segs = segment_releases(t, c)
    assert len(segs) == 2
    # segment must start at the release amplitude, not at the hand's bigger excursions
    assert segs[0].amplitude(PHI0) == pytest.approx(0.3, abs=0.02)
    assert segs[1].amplitude(PHI0) == pytest.approx(1.2, abs=0.03)
    fit = fit_free_swing(segs)
    assert fit.omega0_radps == pytest.approx(W0, rel=0.01)


@pytest.mark.parametrize("d_tipx,push_dir,expected", [
    (+0.1, +1, +1), (+0.1, -1, -1), (-0.1, +1, -1), (-0.1, -1, +1)])
def test_decide_sign_both_ways(d_tipx, push_dir, expected):
    c = 5000 + push_dir * np.r_[np.zeros(20), np.linspace(0, 900, 50), np.linspace(900, 300, 50)]
    assert decide_sign(c, d_tipx) == expected


def test_decide_sign_rejects_tiny_push():
    with pytest.raises(ValueError):
        decide_sign(np.full(100, 7.0) + np.arange(100) * 0.1, 0.1)
