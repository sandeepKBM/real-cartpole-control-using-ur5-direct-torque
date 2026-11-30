"""Goal1Cascade (pure numpy) reproduces run_flip_catch_hold (MuJoCo-coupled reference)
at the production hold length, bit-for-bit, and the encoder emulator behaves."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

pytest.importorskip("mujoco")

from tools.diagnostics.pendulum_flip_catch_hold import run_flip_catch_hold  # noqa: E402
from tools.diagnostics.pendulum_goal1_cascade_sim import (  # noqa: E402
    EncoderEmulator, LQR_A_MAX, LQR_K, STOCK_CONFIG, SWINGUP, make_rig,
    run_goal1_cascade_sim, REALISTIC_ENCODER,
)
from controller_core.cartpole.real_contracts import RAD_PER_COUNT  # noqa: E402


# 14-bit, 1 kHz, jitter/dropout on, but zero latency and a quadratic LS fit. The full
# 'realistic' profile (2 ms latency) is NOT asserted here: it is a measured campaign
# result (see outputs/goal1_cascade_sim_2026-11-30), not an invariant.
ENC_NOLAT = dict(REALISTIC_ENCODER, latency_ms=0.0, jitter_ms=0.0, ls_n=8, ls_order=2)


@pytest.fixture(scope="module")
def rig():
    return make_rig()


@pytest.mark.slow
def test_bit_parity_with_reference(rig):
    kw = dict(hanging_angle=rig["hanging_angle"], inverted_angle=rig["inverted_angle"],
              constants=rig["constants"])
    ref = run_flip_catch_hold(
        rig["model"], swingup=SWINGUP, K=np.asarray(LQR_K), lqr_a_max=LQR_A_MAX,
        config_path=STOCK_CONFIG, controller_kind="impedance", duration_s=14.0, hold_s=4.0,
        phi_switch_max_rad=0.25, **kw)
    new = run_goal1_cascade_sim(rig["model"], arm_q=rig["arm_q"], duration_s=14.0, hold_s=4.0,
                                phi_switch_max_rad=0.25, encoder=None, **kw)
    assert ref["flip_and_hold"] and new["flip_and_hold"]
    for k in ("t_s", "phi_from_inverted_rad", "thetadot_radps", "unstable_mode_s"):
        assert abs(new["switch"][k] - ref["switch"][k]) <= 1e-9, k
    assert abs(new["final_abs_phi_rad"] - ref["final_abs_phi_rad"]) <= 1e-9
    assert abs(new["envelope"]["max_abs_x_dev_m"] - ref["max_abs_x_dev_m"]) <= 1e-9
    assert new["steps_completed"] == ref["steps_completed"]


def test_encoder_emulator_quantisation_and_rate():
    theta0, w = 0.3, 2.0
    emu = EncoderEmulator({"dropout": 0.0, "jitter_ms": 0.0, "latency_ms": 2.0},
                          hanging_angle=0.0, inverted_angle=np.pi, seed=1,
                          theta0=theta0, thetadot0=w)
    t = 0.0
    th, td = theta0, w
    for k in range(1, 200):
        t = k * 0.002
        th = theta0 + w * t
        seen_th, seen_td = emu.tick(t, th, w)
    assert abs(seen_th - th) < 8 * RAD_PER_COUNT + w * 0.0035  # latency + quantisation
    assert abs(seen_td - w) < 0.1
    assert emu.n_delivered > 150


def test_encoder_zero_error_offsets_theta():
    emu = EncoderEmulator({"dropout": 0.0, "jitter_ms": 0.0, "latency_ms": 0.0,
                           "zero_error_deg": 2.0}, hanging_angle=0.0, inverted_angle=np.pi,
                          seed=0, theta0=0.5, thetadot0=0.0)
    for k in range(1, 30):
        seen, _ = emu.tick(k * 0.002, 0.5, 0.0)
    assert seen - 0.5 == pytest.approx(-np.radians(2.0), abs=2 * RAD_PER_COUNT)


@pytest.mark.slow
def test_zero_latency_quantised_encoder_flip_hold(rig):
    out = run_goal1_cascade_sim(rig["model"], hanging_angle=rig["hanging_angle"],
                                inverted_angle=rig["inverted_angle"], constants=rig["constants"],
                                arm_q=rig["arm_q"], encoder=ENC_NOLAT, seed=3,
                                phi_switch_max_rad=0.25)
    assert not out["guard_fired"], out["guard_reason"]
    assert out["flip_and_hold"], out["final_abs_phi_deg"]
    assert out["encoder"]["n_delivered"] > 5000
