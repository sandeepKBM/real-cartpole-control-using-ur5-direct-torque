import math

import numpy as np
import pytest

from controller_core.cartpole.real_contracts import (
    RAD_PER_COUNT,
    PendulumCalibration,
)
from controller_core.cartpole.velocity_estimators import CausalLSSlope


def _cal(sign=1):
    return PendulumCalibration(
        zero_counts=1000, sign=sign, hanging_angle_sim=2.9939,
        inverted_angle_sim=2.9939 - math.pi, asset="pendulum_attachment_realrod.xml",
        arm_q=[-2.3688, -2.1801, -1.8838, -0.7962, -1.5707963, 0.0206], source="test",
    )


def test_calibration_maps_counts_and_roundtrips(tmp_path):
    cal = _cal(sign=-1)
    assert cal.theta_sim(1000) == pytest.approx(2.9939)
    assert cal.theta_sim(1100) == pytest.approx(2.9939 - 100 * RAD_PER_COUNT)
    assert cal.thetadot_sim(10.0) == pytest.approx(-10.0 * RAD_PER_COUNT)
    p = tmp_path / "cal.json"
    cal.to_json(p)
    assert PendulumCalibration.from_json(p) == cal


def test_calibration_rejects_bad_sign_and_bad_inverted():
    with pytest.raises(ValueError):
        _cal(sign=0)
    with pytest.raises(ValueError):
        PendulumCalibration(zero_counts=0, sign=1, hanging_angle_sim=0.0, inverted_angle_sim=1.0,
                            asset="a", arm_q=[0] * 6, source="t")


@pytest.mark.parametrize("order", [1, 2])
def test_ls_slope_exact_on_ramp_with_jitter_and_drop(order):
    est = CausalLSSlope(n=8, order=order)
    rng = np.random.default_rng(0)
    t = np.cumsum(1e-3 + rng.uniform(-1e-4, 1e-4, 40))
    t = np.delete(t, 20)  # dropped line
    out = [est.update(ti, 500.0 * ti + 7) for ti in t]
    assert out[6] is None and out[-1] == pytest.approx(500.0, rel=1e-9)


def test_ls_quadratic_removes_centre_lag_linear_does_not():
    a = 2000.0  # counts/s^2
    t = np.arange(0, 0.02, 1e-3)
    lin, quad = CausalLSSlope(8, 1), CausalLSSlope(8, 2)
    for ti in t:
        r1 = lin.update(ti, 0.5 * a * ti * ti)
        r2 = quad.update(ti, 0.5 * a * ti * ti)
    true = a * t[-1]
    assert r2 == pytest.approx(true, rel=1e-9)
    assert r1 == pytest.approx(a * (t[-1] - 3.5e-3), rel=1e-9)  # window-centre value


def test_ls_noise_on_quantized_sine_far_below_raw_fd():
    omega, amp = 10.8334, 0.3
    t = np.arange(0, 2.0, 1e-3)
    counts = np.round(amp * np.sin(omega * t) / RAD_PER_COUNT)
    est = CausalLSSlope(8, 1)
    errs, fd = [], []
    for i, ti in enumerate(t):
        r = est.update(ti, counts[i])
        if r is not None:
            true_c = amp * omega * np.cos(omega * (ti - 3.5e-3)) / RAD_PER_COUNT
            errs.append((r - true_c) * RAD_PER_COUNT)
        if i:
            fd.append((counts[i] - counts[i - 1]) / 1e-3 * RAD_PER_COUNT - amp * omega * np.cos(omega * (ti - 5e-4)))
    assert np.std(errs) < 0.05 and np.std(fd) > 3 * np.std(errs)


def test_repeated_timestamp_is_ignored():
    est = CausalLSSlope(4, 1)
    for i in range(4):
        est.update(i * 1e-3, i * 2.0)
    r = est.update(3e-3, 6.0)  # same sample (same t AND same counts) handed twice: no-op
    assert r == pytest.approx(2000.0)


def test_non_advancing_timestamp_for_new_sample_resets_and_returns_none():
    """Arduino reset / stuck clock: a NEW sample (different counts) at a non-advancing t must not
    return the stale rate (that froze thetadot); it resets the window and returns None."""
    est = CausalLSSlope(4, 1)
    for i in range(4):
        est.update(i * 1e-3, i * 2.0)
    assert est.update(3e-3, 999.0) is None  # same t, new counts
    assert est.rate() is None and len(est._t) == 0
    for i in range(4):  # recovers once time advances again
        r = est.update(10e-3 + i * 1e-3, i * 4.0)
    assert r == pytest.approx(4000.0)
    assert est.update(2e-3, 17.0) is None  # time going backwards: reset again
