"""Goal1Cascade + encoder-latency predictor (pure numpy, no MuJoCo).

* absent / ``None`` / ``enabled: false`` -> bit-identical to the predictor-free law;
* enabled -> identical to the sim harness's composition (predict BEFORE the step with
  the history of previous ticks' commands, record_accel(t, u) AFTER it);
* measured_age clamp, block validation (missing / non-finite / out-of-range refuse).
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from controller_core.cartpole.goal1_cascade import (  # noqa: E402
    Goal1Cascade, delay_predictor_config_from_block,
)
from controller_core.cartpole.state_predictor import PendulumDelayPredictor  # noqa: E402

SWING = {"k_e": 277.74847428550635, "a_max": 7.143658540857182, "k_pos": 15.796749462795152,
         "k_vel": 8.179516700671257, "kick_amplitude_m": 0.1456982428474961,
         "kick_duration_s": 0.5951500761596191}
K = [-28.16284809807168, -100.16678005882562, 937.3280395379477, 53.96090342281156]
DAMP = {"k_damp": 1.0, "a_max": 0.15, "k_pos": 30.0, "k_vel": 12.0}
HANG, INV = 2.993912520992083, -0.14768013259771007
I_P, MGR = 0.00023746980581744643, 0.027870131648938572
OMEGA = math.sqrt(MGR / I_P)
DT = 1 / 500

CONSTS = {"i_pivot": I_P, "mgr": MGR, "c_cart": -0.0019932239018574604, "b_visc": 1e-4,
          "coulomb": 1e-3, "hanging_angle": HANG}
FIXED = dict(CONSTS, enabled=True, latency_mode="fixed", assumed_latency_s=0.003)
MEASURED = dict(CONSTS, enabled=True, latency_mode="measured_age", max_latency_s=0.005,
                age_offset_s=0.0, provenance="annotation keys are ignored")


def make(mode="flip_hold", predictor="__absent__"):
    kw = {} if predictor == "__absent__" else {"predictor": predictor}
    c = Goal1Cascade(hanging_angle=HANG, inverted_angle=INV, omega=OMEGA, i_pivot=I_P, mgr=MGR,
                     e_top=2 * MGR, swingup=SWING, K=K, lqr_a_max=10.0, v_max=1.0,
                     phi_switch_max_rad=0.25, mode=mode, damp=DAMP if mode == "damp" else None, **kw)
    c.reset(0.3)
    return c


def inputs(n=1500, seed=0):
    """A pendulum-like encoder stream that passes through hanging, swing-up and inverted."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) * DT
    theta = HANG + 3.3 * np.sin(1.7 * t) * np.minimum(1.0, t / 1.5) + rng.normal(0, 1e-3, n)
    thetadot = np.gradient(theta, DT) + rng.normal(0, 0.05, n)
    x = 0.3 + 0.05 * np.sin(3.0 * t)
    v = 0.15 * np.cos(3.0 * t)
    ages = rng.uniform(-0.001, 0.008, n)  # includes out-of-clamp values on both sides
    return t, theta, thetadot, x, v, ages


def outs(c, data, *, age=False):
    t, th, td, x, v, ages = data
    res = []
    for k in range(len(t)):
        kw = {"encoder_age_s": float(ages[k])} if age else {}
        o = c.step(t=float(t[k]), theta=float(th[k]), thetadot=float(td[k]), x_cart=float(x[k]),
                   v_cart=float(v[k]), **kw)
        res.append((o.phase, o.target_x, o.target_x_vel, o.target_x_accel, o.s, o.phi_up, o.phi_sw,
                    o.energy_j, o.switched))
    return res


@pytest.mark.parametrize("mode", ["flip_hold", "catch_only", "damp"])
@pytest.mark.parametrize("disabled", [None, {"enabled": False}, dict(FIXED, enabled=False),
                                      {"enabled": False, "c_cart": float("nan")}])
def test_disabled_or_absent_is_bit_identical(mode, disabled):
    data = inputs()
    ref = outs(make(mode), data)
    c = make(mode, disabled)
    assert not c.predictor_enabled and c.predictor_latency_mode is None
    assert outs(c, data) == ref
    assert c.last_prediction is None
    # encoder_age_s is ignored when the predictor is off
    assert outs(make(mode, disabled), data, age=True) == ref


def test_enabled_fixed_matches_harness_composition():
    """Harness order: theta_seen -> pred.predict(t, ., ., tau) -> cascade.step ->
    pred.record_accel(t, out.target_x_accel). Reproduce it with a predictor-free cascade."""
    data = inputs()
    t, th, td, x, v, _ = data
    ref_c = make("flip_hold")
    ref_p = PendulumDelayPredictor(**CONSTS)
    tau = FIXED["assumed_latency_s"]
    ref = []
    for k in range(len(t)):
        a, b = ref_p.predict(float(t[k]), float(th[k]), float(td[k]), tau)
        o = ref_c.step(t=float(t[k]), theta=a, thetadot=b, x_cart=float(x[k]), v_cart=float(v[k]))
        ref_p.record_accel(float(t[k]), o.target_x_accel)
        ref.append((o.phase, o.target_x, o.target_x_vel, o.target_x_accel, o.s, o.phi_up, o.phi_sw,
                    o.energy_j, o.switched))
    got = outs(make("flip_hold", FIXED), data)
    assert got == ref
    assert any(r[0] == "lqr" for r in ref) and any(r[0] == "swingup" for r in ref)
    # and the prediction is not a no-op
    assert got != outs(make("flip_hold"), data)


def test_measured_age_uses_clamped_per_sample_age():
    data = inputs()
    t, th, td, x, v, ages = data
    c = make("flip_hold", MEASURED)
    ref_c = make("flip_hold")
    ref_p = PendulumDelayPredictor(**CONSTS)
    for k in range(len(t)):
        tau = min(max(float(ages[k]), 0.0), 0.005)
        a, b = ref_p.predict(float(t[k]), float(th[k]), float(td[k]), tau)
        r = ref_c.step(t=float(t[k]), theta=a, thetadot=b, x_cart=float(x[k]), v_cart=float(v[k]))
        ref_p.record_accel(float(t[k]), r.target_x_accel)
        o = c.step(t=float(t[k]), theta=float(th[k]), thetadot=float(td[k]), x_cart=float(x[k]),
                   v_cart=float(v[k]), encoder_age_s=float(ages[k]))
        assert o.target_x_accel == r.target_x_accel and o.phase == r.phase
        lp = c.last_prediction
        assert lp[0] == float(th[k]) and lp[1] == float(td[k])
        assert (lp[2], lp[3]) == (a, b) and lp[4] == tau
        # measured views use the measured (not predicted) state
        assert lp[5] == pytest.approx(math.remainder(float(th[k]) - INV, 2 * math.pi), abs=1e-12)
    assert c.predictor_latency_s(-0.5) == 0.0 and c.predictor_latency_s(0.5) == 0.005
    assert make("flip_hold", dict(MEASURED, age_offset_s=0.002)).predictor_latency_s(0.001) == pytest.approx(0.003)


def test_measured_age_requires_a_finite_age():
    c = make("flip_hold", MEASURED)
    with pytest.raises(ValueError, match="encoder_age_s"):
        c.step(t=0.0, theta=HANG, thetadot=0.0, x_cart=0.3, v_cart=0.0)
    with pytest.raises(ValueError, match="finite"):
        c.step(t=0.0, theta=HANG, thetadot=0.0, x_cart=0.3, v_cart=0.0, encoder_age_s=float("nan"))


def test_reset_clears_the_accel_history():
    data = inputs(n=200)
    c = make("flip_hold", FIXED)
    first = outs(c, data)
    c.reset(0.3)
    assert outs(c, data) == first


@pytest.mark.parametrize("bad", [
    {k: v for k, v in FIXED.items() if k != "c_cart"},
    dict(FIXED, c_cart=float("nan")),
    dict(FIXED, mgr=float("inf")),
    dict(FIXED, i_pivot=0.0),
    dict(FIXED, b_visc=-1.0),
    dict(FIXED, hanging_angle=None),
    dict(FIXED, c_cart="0.1"),
    dict(FIXED, latency_mode="auto"),
    {k: v for k, v in FIXED.items() if k != "assumed_latency_s"},
    dict(FIXED, assumed_latency_s=-0.001),
    dict(FIXED, assumed_latency_s=0.2),  # >= history_s
    {k: v for k, v in MEASURED.items() if k != "max_latency_s"},
    dict(MEASURED, max_latency_s=0.0),
    dict(MEASURED, age_offset_s=float("nan")),
    dict(FIXED, enabled="true"),
])
def test_invalid_block_refused(bad):
    with pytest.raises(ValueError):
        delay_predictor_config_from_block(bad)
    with pytest.raises(ValueError):
        make("flip_hold", bad)


def test_hanging_angle_mismatch_refused():
    with pytest.raises(ValueError, match="hanging_angle"):
        make("flip_hold", dict(FIXED, hanging_angle=HANG + 0.01))


def test_per_cycle_cost_is_small():
    """Report-only bound (machine is shared): median added cost of the prediction per tick."""
    data = inputs(n=2000)
    t, th, td, x, v, ages = data

    def run(c, age):
        dts = []
        for k in range(len(t)):
            kw = {"encoder_age_s": float(ages[k])} if age else {}
            t0 = time.perf_counter_ns()
            c.step(t=float(t[k]), theta=float(th[k]), thetadot=float(td[k]), x_cart=float(x[k]),
                   v_cart=float(v[k]), **kw)
            dts.append(time.perf_counter_ns() - t0)
        return np.median(dts) * 1e-3

    base = run(make("flip_hold"), False)
    pred = run(make("flip_hold", MEASURED), True)
    print(f"\nGoal1Cascade.step median: {base:.1f} us without predictor, {pred:.1f} us with "
          f"(measured_age, tau<=5 ms) -> +{pred - base:.1f} us")
    assert pred - base < 1000.0  # 1 ms: half the 2 ms period; generous for a loaded shared host
