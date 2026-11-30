"""Pure-numpy tests for Goal1Cascade (no MuJoCo)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from controller_core.cartpole.goal1_cascade import Goal1Cascade  # noqa: E402

SWING = {"k_e": 277.74847428550635, "a_max": 7.143658540857182, "k_pos": 15.796749462795152,
         "k_vel": 8.179516700671257, "kick_amplitude_m": 0.1456982428474961,
         "kick_duration_s": 0.5951500761596191}
K = [-28.16284809807168, -100.16678005882562, 937.3280395379477, 53.96090342281156]
G = 9.81
MGR = 0.02
I_P = MGR / (10.8334 ** 2)
OMEGA = math.sqrt(MGR / I_P)
HANG, INV = -1.0, -1.0 + math.pi
DT = 1 / 500


def make(mode="flip_hold", damp=None, **kw):
    c = Goal1Cascade(hanging_angle=HANG, inverted_angle=INV, omega=OMEGA, i_pivot=I_P, mgr=MGR,
                     e_top=2 * MGR, swingup=SWING, K=K, lqr_a_max=10.0, v_max=1.0, mode=mode,
                     damp=damp, **kw)
    c.reset(0.3)
    return c


def step(c, t, phi_up, thd, x=0.3, v=0.0):
    return c.step(t=t, theta=INV + phi_up, thetadot=thd, x_cart=x, v_cart=v)


def test_kick_profile_matches_cosine():
    c = make()
    t = 0.2
    o = step(c, t, -math.pi, 0.0)  # hanging-ish: phi_up = -pi, s = -omega*pi, no switch
    w = 2 * math.pi / SWING["kick_duration_s"]
    A = SWING["kick_amplitude_m"]
    assert o.phase == "swingup"
    assert o.target_x == pytest.approx(0.3 + 0.5 * A * (1 - math.cos(w * t)))
    assert o.target_x_vel == pytest.approx(0.5 * A * w * math.sin(w * t))
    assert o.target_x_accel == pytest.approx(0.5 * A * w * w * math.cos(w * t))


def test_energy_law_clipped_and_integrated_after_kick():
    c = make()
    t = SWING["kick_duration_s"] + 0.1
    o = step(c, t, -math.pi + 0.3, 5.0)  # large thetadot -> saturates
    assert abs(o.target_x_accel) == pytest.approx(SWING["a_max"])
    assert o.target_x_vel == pytest.approx(o.target_x_accel * DT)
    assert o.target_x == pytest.approx(0.3 + o.target_x_vel * DT)


def test_switch_same_step_and_one_way():
    c = make()
    c.step(t=3.0, theta=HANG + 0.1, thetadot=0.0, x_cart=0.3, v_cart=0.0)
    thd = -OMEGA * 0.1  # s = 0
    o = step(c, 3.002, 0.1, thd)
    assert o.switched and o.phase == "lqr"
    s_vec = np.array([0.0, 0.0, 0.1, thd])
    u_expected = float(np.clip(-np.array(K) @ s_vec, -10, 10))
    assert o.target_x_accel == pytest.approx(u_expected)  # LQR already used on the switch step
    o2 = step(c, 3.004, 1.0, 3.0)  # far outside band afterwards: stays lqr
    assert o2.phase == "lqr" and not o2.switched


def test_switch_requires_both_conditions():
    c = make()
    assert step(c, 3.0, 0.1, +5.0).phase == "swingup"       # |s| too large
    assert step(c, 3.002, 0.5, -OMEGA * 0.5).phase == "swingup"  # |phi| > 0.45
    assert step(c, 3.004, 0.3, -OMEGA * 0.3).phase == "lqr"


def test_targets_carried_over_not_rezeroed():
    c = make()
    for k in range(400):  # run swing-up past the kick
        o = step(c, k * DT, -math.pi + 0.5, 1.0)
    assert o.phase == "swingup" and abs(o.target_x_vel) > 1e-4
    vel_before, x_before = o.target_x_vel, o.target_x
    o = step(c, 400 * DT, 0.05, -OMEGA * 0.05)
    assert o.switched
    assert abs(o.target_x_vel - vel_before) <= 10.0 * DT + 1e-12
    assert abs(o.target_x - x_before) <= 1.0 * DT + 1e-3


def test_lqr_velocity_clip():
    c = make()
    step(c, 3.0, 0.0, 0.0)
    for k in range(2000):
        o = c.step(t=3.0 + k * DT, theta=INV, thetadot=0.0, x_cart=-5.0, v_cart=0.0)
    assert abs(o.target_x_vel) <= 1.0 + 1e-12


def test_catch_only_waits_then_catches():
    c = make("catch_only")
    for k in range(50):
        o = step(c, k * DT, 0.8, 0.0)
        assert o.phase == "wait_catch"
        assert o.target_x == 0.3 and o.target_x_vel == 0.0 and o.target_x_accel == 0.0
    o = step(c, 1.0, 0.15, -OMEGA * 0.15)
    assert o.switched and o.phase == "lqr"


def _simulate_damp(k_damp, steps=6000, phi0=0.5):
    """Small-angle pendulum I*thdd = -mgr*sin(phi) - M r a cos(phi), driven by cart accel."""
    damp = {"k_damp": k_damp, "a_max": 0.15, "k_pos": 30.0, "k_vel": 12.0}
    c = make("damp", damp=damp)
    mr = MGR / G
    phi, thd = phi0, 0.0
    e0 = 0.5 * I_P * thd ** 2 + MGR * (1 - math.cos(phi))
    xs, e_hist = [], []
    for k in range(steps):
        o = c.step(t=k * DT, theta=HANG + phi, thetadot=thd, x_cart=c.target_x, v_cart=c.target_x_vel)
        a = o.target_x_accel
        thdd = (-MGR * math.sin(phi) - mr * a * math.cos(phi)) / I_P
        thd += thdd * DT
        phi += thd * DT
        xs.append(o.target_x - 0.3)
        e_hist.append(0.5 * I_P * thd ** 2 + MGR * (1 - math.cos(phi)))
    return e0, np.array(e_hist), np.array(xs), c


def test_damp_reduces_energy_vs_free_swing_and_stays_bounded():
    k_damp = 0.03
    e0, e_d, xs, c = _simulate_damp(k_damp)
    _, e_free, _, _ = _simulate_damp(0.0)
    assert e_d[-1] < 0.5 * e_free[-1]
    assert e_d[-1] < 0.5 * e0
    assert np.max(np.abs(xs)) < 0.1
    assert c.phase == "damp"  # never switches


def test_damp_sign_never_adds_energy_instantaneously():
    c = make("damp", damp={"k_damp": 50.0, "a_max": 1e6, "k_pos": 0.0, "k_vel": 0.0})
    for phi, thd in [(0.3, 2.0), (-0.4, 1.5), (0.2, -3.0), (1.0, 0.7)]:
        o = c.step(t=0.0, theta=HANG + phi, thetadot=thd, x_cart=0.3, v_cart=0.0)
        edot = -(MGR / G) * o.target_x_accel * thd * math.cos(phi)
        assert edot <= 1e-15


def test_damp_clipping():
    c = make("damp", damp={"k_damp": 1e6, "a_max": 0.15, "k_pos": 0.0, "k_vel": 0.0})
    o = c.step(t=0.0, theta=HANG + 0.1, thetadot=3.0, x_cart=0.3, v_cart=0.0)
    assert o.target_x_accel == pytest.approx(0.15)


def test_bad_mode_and_missing_damp():
    with pytest.raises(ValueError):
        make("nope")
    with pytest.raises(ValueError):
        make("damp", damp=None)


def test_energy_output_zero_hanging_etop_inverted():
    c = make()
    assert step(c, 0.0, -math.pi, 0.0).energy_j == pytest.approx(0.0, abs=1e-12)
    assert step(c, 0.002, 0.0, 0.0).energy_j == pytest.approx(2 * MGR)
