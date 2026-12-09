"""Pure-numpy tests for the Goal 1 line-frame transform (controller_core/cartpole/line_transform.py)."""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import pytest

from controller_core.cartpole.goal1_cascade import Goal1Cascade
from controller_core.cartpole.line_transform import (
    LineFrameLaw,
    LineTransform,
    line_transform_from_couplings,
)
from controller_core.cartpole.real_contracts import CascadeOutput

# Goal 1, realrod asset (measured; tools/diagnostics/pendulum_swingup_energy_shaping.measure_pivot_coupling)
C_X = -0.0019932239018574604
C_L = 0.0028404153379964878
SWING = {"k_e": 139.5389878947167, "a_max": 6.132421167690628, "k_pos": 30.35593055977381,
         "k_vel": 5.765201706223762, "kick_amplitude_m": 0.18569138884319783,
         "kick_duration_s": 0.7233147794920919}
K = [-60.58246899372091, -149.81374806513048, 1446.1142882698643, 125.25770449871058]
MGR = 0.027870131648938572
I_P = 0.00023746980581744643
OMEGA = math.sqrt(MGR / I_P)
E_TOP = 2.0 * MGR
HANG = 3.0
INV = HANG - math.pi
DT = 0.002


def make_cascade() -> Goal1Cascade:
    return Goal1Cascade(hanging_angle=HANG, inverted_angle=INV, omega=OMEGA, i_pivot=I_P, mgr=MGR, e_top=E_TOP,
                        swingup=SWING, K=K, lqr_a_max=6.23, v_max=1.0, s_switch=1.2, phi_switch_max_rad=0.25,
                        dt=DT, mode="flip_hold")


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def test_k_is_the_ratio_of_the_couplings_with_goal1_sign_and_magnitude():
    tr = line_transform_from_couplings(C_X, C_L, heading_rad=-2.3688)
    assert tr.k == C_X / C_L
    assert -0.72 < tr.k < -0.68
    assert tr.record()["c_x"] == C_X and tr.record()["c_l"] == C_L and tr.record()["k"] == tr.k
    assert tr.record()["heading_rad"] == -2.3688
    assert "k = c_X/c_L" in tr.describe()


@pytest.mark.parametrize("c_x,c_l", [(C_X, 1e-6), (C_X, 0.0), (C_X, float("nan")), (float("inf"), C_L),
                                     (1e-7, C_L), (C_X, C_X * 1e-3), (C_X * 1e-3 + 2e-4, C_X * 1e-3)])
def test_refuses_degenerate_couplings(c_x, c_l):
    with pytest.raises(ValueError):
        line_transform_from_couplings(c_x, c_l)


def test_round_trip_inputs_and_outputs():
    tr = LineTransform(k=-0.7, c_x=C_X, c_l=C_L)

    @dataclass
    class Fake:
        seen: dict = None

        def reset(self, x0):
            self.x0 = x0

        def step(self, *, t, theta, thetadot, x_cart, v_cart):
            self.seen = {"x": x_cart, "v": v_cart}
            return CascadeOutput(phase="lqr", target_x=self.x0 + 0.1, target_x_vel=0.2, target_x_accel=0.5, s=0.0,
                                 phi_up=0.0, phi_sw=0.0, energy_j=0.0, switched=False)

    fake = Fake()
    law = LineFrameLaw(fake, tr)
    law.reset(0.3)
    out = law.step(t=0.0, theta=0.0, thetadot=0.0, x_cart=0.3 + 0.07, v_cart=-0.14)
    assert fake.x0 == 0.3
    assert fake.seen["x"] == pytest.approx(0.3 + 0.07 / -0.7)
    assert fake.seen["v"] == pytest.approx(-0.14 / -0.7)
    assert out.target_x == pytest.approx(0.3 + -0.7 * 0.1)
    assert out.target_x_vel == pytest.approx(-0.7 * 0.2)
    assert out.target_x_accel == pytest.approx(-0.7 * 0.5)
    # inverse maps compose to identity
    x_l, v_l = 0.41, -0.3
    xl, vl = law.to_law(x_l, v_l)
    back = law.to_line_target(xl, vl, 0.0)
    assert back[0] == pytest.approx(x_l) and back[1] == pytest.approx(v_l)
    # pendulum fields untouched
    assert (out.phase, out.s, out.switched) == ("lqr", 0.0, False)


def test_wrapper_forwards_attributes_and_sets_to_the_wrapped_law_and_deepcopies():
    c = make_cascade()
    law = LineFrameLaw(c, line_transform_from_couplings(C_X, C_L))
    assert law.omega == c.omega and law.phase == c.phase
    law.v_max = 0.5            # what the sim's switch hook does
    assert c.v_max == 0.5
    d = copy.deepcopy(law)
    d.reset(0.0)
    assert d.law is not c and d.transform.k == law.transform.k


def _simulate(c_pend: float, make_law, *, theta0: float, thd0: float, steps: int, nonlinear: bool):
    """Pendulum + ideal double-integrator cart; the law sees the physical cart state."""
    law = make_law()
    x0 = 0.3
    law.reset(x0)
    x, v = x0, 0.0
    th, thd = theta0, thd0
    phis, xs, us = [], [], []
    for i in range(steps):
        out = law.step(t=i * DT, theta=th, thetadot=thd, x_cart=x, v_cart=v)
        a = out.target_x_accel
        phi_sw = wrap(th - HANG)
        if nonlinear:
            thdd = -OMEGA ** 2 * math.sin(phi_sw) + (c_pend / I_P) * a * math.cos(phi_sw)
        else:   # linearised about the inverted equilibrium
            thdd = OMEGA ** 2 * wrap(th - INV) - (c_pend / I_P) * a
        thd += thdd * DT
        th += thd * DT
        v += a * DT
        x += v * DT
        phis.append(wrap(th - INV)); xs.append(x); us.append(a)
    return np.array(phis), np.array(xs), np.array(us)


@pytest.mark.parametrize("nonlinear,theta0,thd0,steps", [
    (False, INV + 0.12, -0.5, 1500),     # LQR gate: closed loop on the linearised plant
    (True, HANG + 0.02, 0.0, 2000),      # swing-up: kick + energy law on the nonlinear plant
])
def test_closed_loop_equivalence_base_x_vs_line_plus_transform(nonlinear, theta0, thd0, steps):
    tr = line_transform_from_couplings(C_X, C_L, heading_rad=-2.3688)
    base = _simulate(C_X, make_cascade, theta0=theta0, thd0=thd0, steps=steps, nonlinear=nonlinear)
    line = _simulate(C_L, lambda: LineFrameLaw(make_cascade(), tr), theta0=theta0, thd0=thd0, steps=steps,
                     nonlinear=nonlinear)
    # identical pendulum trajectories (angle and implied drive), and the line cart is the base cart scaled by k
    np.testing.assert_allclose(line[0], base[0], rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(C_L * line[2], C_X * base[2], rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(line[1] - 0.3, tr.k * (base[1] - 0.3), rtol=1e-8, atol=1e-9)
    assert np.max(np.abs(base[2])) > 0.1          # the law actually drove the cart


def test_without_the_transform_the_same_plant_does_not_reproduce_the_base_trajectory():
    """Guard against a vacuous equivalence test: feeding the unmapped law to the line plant differs."""
    base = _simulate(C_X, make_cascade, theta0=HANG + 0.02, thd0=0.0, steps=1500, nonlinear=True)
    raw = _simulate(C_L, make_cascade, theta0=HANG + 0.02, thd0=0.0, steps=1500, nonlinear=True)
    assert np.max(np.abs(raw[0] - base[0])) > 0.1
