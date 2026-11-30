"""PendulumDelayPredictor: identity at zero delay, agreement with an independent
high-accuracy integration, and the cart-coupling sign."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from controller_core.cartpole.state_predictor import PendulumDelayPredictor  # noqa: E402

I_P, MGR, C_CART, B = 0.00023746980581744643, 0.027870131648938572, -0.0019932239018574604, 1e-4
HANG = 2.993912520992083


def make(**kw):
    d = dict(hanging_angle=HANG, i_pivot=I_P, mgr=MGR, c_cart=C_CART, b_visc=B)
    d.update(kw)
    return PendulumDelayPredictor(**d)


def reference(theta, thd, tau, a_of_t, t_start):
    """Independent integration: scipy DOP853 at tight tolerance on the same ODE."""
    sp = pytest.importorskip("scipy.integrate")

    def f(t, y):
        phi = y[0] - HANG
        return [y[1], (-MGR * math.sin(phi) + C_CART * a_of_t(t) * math.cos(phi) - B * y[1]) / I_P]

    # split at accel breakpoints (2 ms ticks) so the discontinuities are integrated exactly
    edges = sorted({t_start, t_start + tau,
                    *[t_start + k * 0.002 for k in range(1, int(tau / 0.002) + 2)
                      if t_start + k * 0.002 < t_start + tau]})
    y = [theta, thd]
    for a, b in zip(edges[:-1], edges[1:]):
        y = sp.solve_ivp(f, (a, b), y, method="DOP853", rtol=1e-12, atol=1e-13).y[:, -1]
    return float(y[0]), float(y[1])


def test_zero_delay_is_identity():
    p = make()
    p.record_accel(0.0, 3.0)
    assert p.predict(0.5, 1.234, -0.567, 0.0) == (1.234, -0.567)


def test_matches_high_resolution_integration_with_accel_history():
    p = make()
    ticks = [(0.000, 4.0), (0.002, -2.5), (0.004, 6.0), (0.006, 1.0)]
    for t, a in ticks:
        p.record_accel(t, a)
    t_now, tau = 0.008, 0.006
    a_of_t = lambda t: [a for tk, a in ticks if tk <= t + 1e-12][-1]
    for th0, thd0 in [(HANG + 0.4, 2.0), (HANG + 2.5, -8.0), (HANG - math.pi + 0.1, 5.0)]:
        got = p.predict(t_now, th0, thd0, tau)
        ref = reference(th0, thd0, tau, a_of_t, t_now - tau)
        assert abs(got[0] - ref[0]) < 1e-7
        assert abs(got[1] - ref[1]) < 1e-5


def test_substep_independence():
    a = make(max_substep_s=5e-4)
    b = make(max_substep_s=5e-5)
    for p in (a, b):
        p.record_accel(0.0, 5.0)
    ga = a.predict(0.006, HANG + 1.0, 3.0, 0.006)
    gb = b.predict(0.006, HANG + 1.0, 3.0, 0.006)
    assert abs(ga[0] - gb[0]) < 1e-9 and abs(ga[1] - gb[1]) < 1e-7


def test_cart_coupling_sign_and_magnitude_at_hanging_rest():
    # hanging, at rest: thetaddot = c_cart*a/I (cos(0)=1, gravity and damping vanish)
    p = make()
    p.record_accel(0.0, 5.0)
    th, thd = p.predict(0.004, HANG, 0.0, 0.004)
    expect_thd = C_CART * 5.0 / I_P * 0.004
    assert thd == pytest.approx(expect_thd, rel=1e-2)  # gravity/damping act at O(1%) over 4 ms
    assert thd < 0.0 and C_CART < 0.0   # positive accel pushes theta DOWN at hanging
    # inverted (cos = -1): the sign flips
    p2 = make()
    p2.record_accel(0.0, 5.0)
    _, thd_inv = p2.predict(0.001, HANG + math.pi, 0.0, 0.001)
    assert thd_inv > 0.0


def test_energy_law_sign_pumps_with_negative_coupling():
    # Edot = thetadot*c_cart*a*cos(phi); law a = -k*thetadot*cos(phi) => Edot >= 0.
    for phi in np.linspace(-3, 3, 13):
        for thd in (-4.0, 1.0, 6.0):
            a = -277.0 * thd * math.cos(phi)
            assert thd * C_CART * a * math.cos(phi) >= -1e-18


def test_history_before_start_is_zero_and_trim():
    p = make(history_s=0.01)
    for k in range(100):
        p.record_accel(k * 0.002, 1.0)
    assert len(p._hist) < 12
    assert make().accel_at(0.5) == 0.0
