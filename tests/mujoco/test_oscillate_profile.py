"""``oscillate`` trajectory profile: closed-form math (``x_profile_target`` / ``x_profile_accel``), the
planned-peak helpers, and a MuJoCo sim smoke through tools/ur5e_mujoco_torque_experiments.py at the
Goal 1 pose with the line-frame config. Offline only."""

from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from simulation.ur5e_mujoco_torque import (  # noqa: E402
    check_oscillate_plan_against_limits,
    oscillate_plan,
    validate_oscillate_params,
    x_profile_accel,
    x_profile_target,
)

A, T, N = 0.05, 1.0, 3
DUR = 4.0


def _xv(t, x0=0.7, a=A, per=T, n=N):
    return x_profile_target(
        "oscillate", x0, 0.0, t, DUR, osc_amplitude_m=a, osc_period_s=per, osc_cycles=n
    )


def _acc(t, a=A, per=T, n=N):
    return x_profile_accel("oscillate", 0.0, t, DUR, osc_amplitude_m=a, osc_period_s=per, osc_cycles=n)


@pytest.mark.mujoco
def test_zero_velocity_and_acceleration_at_start_and_end_and_returns_to_x0():
    x0 = 0.7
    for t in (0.0, N * T, N * T + 0.3, DUR):
        x, v = _xv(t, x0)
        assert x == pytest.approx(x0, abs=1e-12)
        assert v == pytest.approx(0.0, abs=1e-12)
        assert _acc(t) == pytest.approx(0.0, abs=1e-12)
    # just inside the ends everything is already tiny (no step): C1 envelope, a(0)=0 as well
    for t in (1e-4, N * T - 1e-4):
        x, v = _xv(t, x0)
        assert abs(x - x0) < 1e-6 and abs(v) < 1e-2 and abs(_acc(t)) < 1e-1


@pytest.mark.mujoco
def test_velocity_and_acceleration_are_derivatives_of_position():
    h = 1e-6
    for t in np.linspace(0.013, N * T - 0.013, 61):
        xp, _ = _xv(t + h)
        xm, _ = _xv(t - h)
        _, vp = _xv(t + h)
        _, vm = _xv(t - h)
        assert _xv(t)[1] == pytest.approx((xp - xm) / (2 * h), abs=1e-6)
        assert _acc(t) == pytest.approx((vp - vm) / (2 * h), abs=1e-5)


@pytest.mark.mujoco
def test_continuity_no_jump_across_ramp_and_plateau_boundaries():
    for tb in (T, (N - 1) * T, N * T):
        for f in (lambda t: _xv(t)[0], lambda t: _xv(t)[1], _acc):
            assert f(tb - 1e-9) == pytest.approx(f(tb + 1e-9), abs=1e-5)


@pytest.mark.mujoco
def test_peaks_match_analytic_plateau_values_and_plan_is_consistent():
    om = 2 * np.pi / T
    plan = oscillate_plan(A, T, N)
    # N=3: one full-amplitude period in the middle -> plateau peaks are reached exactly
    assert plan["peak_abs_x_m"] == pytest.approx(A, rel=1e-3)
    assert plan["peak_abs_v_mps"] == pytest.approx(A * om, rel=1e-3)
    assert plan["peak_abs_a_mps2"] >= A * om * om * (1 - 1e-3)  # envelope can only add at the ramps' edge
    assert plan["peak_abs_a_mps2"] == pytest.approx(2.0710, rel=1e-3)  # incl. envelope, A=0.05 T=1 N=3
    ts = np.linspace(0, N * T, 6001)
    assert max(abs(_xv(t)[1]) for t in ts) == pytest.approx(plan["peak_abs_v_mps"], rel=2e-3)
    assert max(abs(_acc(t)) for t in ts) == pytest.approx(plan["peak_abs_a_mps2"], rel=2e-3)
    # symmetric both sides of x0
    xs = [_xv(t, 0.0)[0] for t in ts]
    assert max(xs) == pytest.approx(-min(xs), rel=1e-2)


@pytest.mark.mujoco
@pytest.mark.parametrize(
    "a,t,n,dur,match",
    [
        (0.0, 1.0, 3, 4.0, "amplitude"),
        (-0.1, 1.0, 3, 4.0, "amplitude"),
        (0.31, 1.0, 3, 4.0, "amplitude"),
        (0.05, 0.39, 3, 4.0, "period"),
        (0.05, 1.0, 1, 4.0, "cycles"),
        (0.05, 1.0, 11, 20.0, "cycles"),
        (0.05, 1.0, 2.5, 4.0, "integer"),
        (0.05, 1.0, 3, 3.49, "duration"),
        (None, 1.0, 3, 4.0, "requires"),
    ],
)
def test_validate_refuses_bad_parameters(a, t, n, dur, match):
    with pytest.raises(ValueError, match=match):
        validate_oscillate_params(a, t, n, dur)


@pytest.mark.mujoco
def test_validate_accepts_boundary_values():
    assert validate_oscillate_params(0.30, 0.4, 2, 1.3) == (0.30, 0.4, 2)
    assert validate_oscillate_params(0.05, 1.0, 10, 10.5) == (0.05, 1.0, 10)


@pytest.mark.mujoco
def test_limit_checks_speed_over_1p5_accel_and_cylinder():
    plan = oscillate_plan(A, T, N)  # peak v 0.314, peak a 2.07
    ok = dict(max_tcp_speed_mps=1.0, max_tcp_accel_mps2=5.0)
    check_oscillate_plan_against_limits(plan, **ok)
    with pytest.raises(ValueError, match="peak speed"):
        check_oscillate_plan_against_limits(plan, max_tcp_speed_mps=0.4, max_tcp_accel_mps2=5.0)  # 0.4/1.5=0.267
    check_oscillate_plan_against_limits(plan, max_tcp_speed_mps=0.48, max_tcp_accel_mps2=5.0)  # 0.32 >= 0.314
    with pytest.raises(ValueError, match="peak accel"):
        check_oscillate_plan_against_limits(plan, max_tcp_speed_mps=1.0, max_tcp_accel_mps2=2.0)
    with pytest.raises(ValueError, match="cylinder"):
        check_oscillate_plan_against_limits(plan, cylinder_half_length_m=0.09, **ok)
    check_oscillate_plan_against_limits(plan, cylinder_half_length_m=0.10, **ok)


@pytest.mark.mujoco
def test_other_profiles_unchanged_by_new_kwargs():
    x, v = x_profile_target("min_jerk_move_hold", 0.1, 0.05, 0.5, 3.0, move_duration_s=1.0)
    x2, v2 = x_profile_target(
        "min_jerk_move_hold", 0.1, 0.05, 0.5, 3.0, move_duration_s=1.0,
        osc_amplitude_m=None, osc_period_s=None, osc_cycles=None,
    )
    assert (x, v) == (x2, v2)


@pytest.mark.mujoco
@pytest.mark.slow
def test_sim_smoke_goal1_linefrm_completes_without_guard_trip(tmp_path):
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    cmd = [
        sys.executable, str(REPO_ROOT / "tools" / "ur5e_mujoco_torque_experiments.py"),
        "--mode", "controller-rollout", "--controller-kind", "impedance",
        "--config", str(REPO_ROOT / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v3n_linefrm.yaml"),
        "--start-q-rad", "-2.3688", "-2.1801", "-1.8838", "-0.7962", "-1.5707963267948966", "0.0206",
        "--trajectory-profile", "oscillate", "--osc-amplitude-m", "0.05", "--osc-period-s", "1.0",
        "--osc-cycles", "3", "--duration", "4", "--output-dir", str(tmp_path), "--no-plot",
    ]
    res = subprocess.run(cmd, env=env, cwd=REPO_ROOT, capture_output=True, text=True, timeout=900)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    s = json.loads(Path(sorted(glob.glob(str(tmp_path / "*" / "summary.json")))[-1]).read_text())
    assert s["termination_reason"] == "duration_complete" and s["success"]
    assert s["trajectory_profile"] == "oscillate" and s["target_x_delta"] == 0.0
    assert s["osc_commanded_peak_abs_v_mps"] == pytest.approx(A * 2 * np.pi, rel=1e-3)
    # the arm really moved (a held pose would leave these at ~0) and on BOTH sides of the start
    assert s["osc_achieved_peak_plus_m"] > 0.01 and s["osc_achieved_peak_minus_m"] > 0.01
    assert s["max_abs_qd_radps"] > 0.05
    assert abs(s["achieved_x_delta_m"]) < 0.02  # back near the start at the end


@pytest.mark.mujoco
def test_sim_refuses_bad_osc_args_without_running(tmp_path):
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    base = [
        sys.executable, str(REPO_ROOT / "tools" / "ur5e_mujoco_torque_experiments.py"),
        "--mode", "controller-rollout", "--controller-kind", "impedance",
        "--config", str(REPO_ROOT / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v3n_linefrm.yaml"),
        "--trajectory-profile", "oscillate", "--output-dir", str(tmp_path), "--no-plot",
    ]
    res = subprocess.run(
        base + ["--osc-amplitude-m", "0.05", "--osc-period-s", "1.0", "--osc-cycles", "3", "--duration", "3.2"],
        env=env, cwd=REPO_ROOT, capture_output=True, text=True, timeout=300,
    )
    assert res.returncode == 2 and "oscillate_refused" in res.stdout
