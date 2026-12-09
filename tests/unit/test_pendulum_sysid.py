"""Synthetic round-trip tests for controller_core.cartpole.pendulum_sysid."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from controller_core.cartpole.pendulum_sysid import (
    RAD_PER_COUNT, decide_sign, decide_sign_push, fit_free_swing, segment_releases, zero_counts_from_fit,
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


def _sign_log(segments, base=5000.0, dt=1e-3):
    """segments: list of (duration_s, from_counts, to_counts) linear pieces; 1 kHz."""
    parts = [np.linspace(a, b, max(2, int(d / dt)), endpoint=False) for d, a, b in segments]
    c = base + np.concatenate(parts)
    return np.arange(len(c)) * dt, c


def _held_push(direction):
    # 1 s rest, 1 s slow push to 900, 1.5 s hold (small wobble), release
    d = direction
    return _sign_log([(1.0, 0, 0), (1.0, 0, 900 * d), (1.5, 900 * d, 880 * d), (1.0, 880 * d, 0)])


@pytest.mark.parametrize("d_tipx,push_dir,expected", [
    (+0.1, +1, +1), (+0.1, -1, -1), (-0.1, +1, -1), (-0.1, -1, +1)])
def test_decide_sign_both_ways(d_tipx, push_dir, expected):
    t, c = _held_push(push_dir)
    r = decide_sign_push(t, c, d_tipx)
    assert r["sign"] == expected == decide_sign(c, d_tipx, t_s=t)
    assert r["direction"] == "base_+X" and "base" in r["note"]
    assert r["held_s"] >= 0.5 and abs(r["counts"]) > 150 and 1.0 <= r["t_start_s"] < 2.2


@pytest.mark.parametrize("push_dir", [+1, -1])
def test_decide_sign_first_held_push_beats_bigger_later_swing(push_dir):
    d = push_dir
    # held push to 400, release, then a bigger, fast opposite swing to -2500 and back
    t, c = _sign_log([(1.0, 0, 0), (0.5, 0, 400 * d), (1.5, 400 * d, 390 * d), (0.3, 390 * d, 0),
                      (0.4, 0, -2500 * d), (0.4, -2500 * d, 0), (1.0, 0, 0)])
    assert decide_sign(c, +0.1, t_s=t) == push_dir  # old rule: largest excursion -> -push_dir


def test_decide_sign_refuses_opposite_excursion_before_hold():
    t, c = _sign_log([(1.0, 0, 0), (0.3, 0, -600), (0.3, -600, 0), (0.5, 0, 900), (1.5, 900, 890)])
    with pytest.raises(ValueError, match="ambiguous"):
        decide_sign_push(t, c, 0.1)


def test_decide_sign_refuses_held_on_both_sides():
    t, c = _sign_log([(1.0, 0, 0), (0.5, 0, 900), (1.0, 900, 900), (0.5, 900, -900), (1.0, -900, -900)])
    with pytest.raises(ValueError, match="BOTH"):
        decide_sign_push(t, c, 0.1)


def test_decide_sign_refuses_no_push_and_unheld_swing():
    t, c = _sign_log([(2.0, 0, 100)])
    with pytest.raises(ValueError, match="no push"):
        decide_sign_push(t, c, 0.1)
    # fast swing through 900 and back, never held
    t, c = _sign_log([(1.0, 0, 0), (0.3, 0, 900), (0.3, 900, 0), (1.0, 0, 0)])
    with pytest.raises(ValueError, match="HELD"):
        decide_sign_push(t, c, 0.1)
    with pytest.raises(ValueError):
        decide_sign(c, 0.1, t_s=t)


def test_decide_sign_refuses_when_not_at_rest_at_start():
    t, c = _sign_log([(0.5, 0, 200), (0.5, 200, 200), (1.5, 200, 1100), (1.5, 1100, 1090)])
    with pytest.raises(ValueError, match="not at rest"):
        decide_sign_push(t, c, 0.1)


def test_calibration_sign_push_roundtrips_json(tmp_path):
    from controller_core.cartpole.real_contracts import PendulumCalibration
    import math
    cal = PendulumCalibration(zero_counts=1, sign=1, hanging_angle_sim=0.0, inverted_angle_sim=math.pi,
                              asset="a", arm_q=[0.0] * 6, source="s",
                              sign_push={"direction": "base_+X", "note": "n", "t_start_s": 1.0,
                                         "held_s": 1.5, "counts": 900.0})
    cal.to_json(tmp_path / "c.json")
    assert PendulumCalibration.from_json(tmp_path / "c.json").sign_push["direction"] == "base_+X"
