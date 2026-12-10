"""``table`` trajectory profile: strict file validation, the spline target (vs scipy), the planned-peak / limit
checks, default-off behaviour of ``x_profile_target``/``x_profile_accel``, and a MuJoCo sim smoke through
tools/ur5e_mujoco_torque_experiments.py at the Goal 1 pose with the line-frame config. Offline only."""

from __future__ import annotations

import copy
import glob
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from simulation.line_table import (  # noqa: E402
    build_line_table,
    check_table_plan_against_limits,
    load_line_table,
    table_plan,
    validate_table_duration,
    write_line_table,
)
from simulation.ur5e_mujoco_torque import x_profile_accel, x_profile_target  # noqa: E402

DUR = 2.0
AMP = 0.05


def _mj(t):
    f = lambda u: 10 * u**3 - 15 * u**4 + 6 * u**5  # noqa: E731
    h = DUR / 2
    return AMP * (f(np.clip(t / h, 0, 1)) - f(np.clip((t - h) / h, 0, 1)))


def _good(dt=0.01):
    t = np.arange(0.0, DUR + 0.5 * dt, dt)
    t[-1] = DUR
    return {"version": 1, "t_s": t.tolist(), "x_m": _mj(t).tolist(), "provenance": {"src": "unit"}}


def _with(**kw):
    d = copy.deepcopy(_good())
    for k, v in kw.items():
        if v is _DEL:
            d.pop(k, None)
        else:
            d[k] = v
    return d


_DEL = object()


def _t_with(i, val):
    t = _good()["t_s"]
    t[i] = val
    return t


def _x_with(i, val):
    x = _good()["x_m"]
    x[i] = val
    return x


# ----------------------------------------------------------------------------- validation: every rule refused
@pytest.mark.mujoco
@pytest.mark.parametrize(
    "data,match",
    [
        (_with(extra_key=1), "unknown keys"),
        (_with(version=2), "version"),
        (_with(version=True), "version"),
        (_with(t_s=_DEL), "missing required key 't_s'"),
        (_with(x_m=_DEL), "missing required key 'x_m'"),
        (_with(t_s="abc"), "list of numbers"),
        (_with(x_m=["a"] * 201), "only numbers"),
        (_with(x_m=[True] * 201), "only numbers"),
        (_with(x_m=_x_with(5, float("nan"))), "finite"),
        (_with(x_m=_x_with(5, float("inf"))), "finite"),
        (_with(x_m=_good()["x_m"][:-1]), "samples"),
        (_with(t_s=[0.0, 0.01, 0.02], x_m=[0.0, 0.0, 0.0]), "at least"),
        (_with(provenance="nope"), "provenance"),
        # time axis
        (_with(t_s=[0.001 + v for v in _good()["t_s"]]), "start at 0"),
        (_with(t_s=_t_with(50, _good()["t_s"][49])), "strictly increasing"),
        (_with(t_s=_t_with(50, _good()["t_s"][49] - 0.001)), "strictly increasing"),
        (_with(t_s=[*_good()["t_s"][:50], *[v + 0.02 for v in _good()["t_s"][50:]]]), "spacing"),
        (_with(t_s=[v * 8.0 for v in _good()["t_s"]], x_m=_good()["x_m"]), "spacing"),  # dt 0.08 and 16 s
        # positions
        (_with(x_m=_x_with(0, 0.01)), "start at 0"),
        (_with(x_m=_x_with(-1, 0.002)), "end within"),
        (_with(x_m=_x_with(-1, -0.002)), "end within"),
        # end velocities (finite difference)
        (_with(x_m=_x_with(1, 0.0001)), "speed"),  # (1e-4)/0.01 = 0.01 m/s > 0.005
        (_with(x_m=_x_with(-2, 0.0009)), "speed"),
    ],
)
def test_validation_refuses(data, match):
    with pytest.raises(ValueError, match=match):
        build_line_table(data)


@pytest.mark.mujoco
def test_validation_refuses_long_duration():
    dt = 0.01
    t = np.arange(0.0, 15.0 + 1.5 * dt, dt)
    x = np.zeros_like(t)
    with pytest.raises(ValueError, match="duration"):
        build_line_table({"version": 1, "t_s": t.tolist(), "x_m": x.tolist()})
    t = t[:-1]  # 15.0 s exactly is accepted
    build_line_table({"version": 1, "t_s": t[:1501].tolist(), "x_m": x[:1501].tolist()})


@pytest.mark.mujoco
def test_validation_refuses_given_end_velocity_and_inconsistent_v_a():
    d = _good()
    t = np.asarray(d["t_s"])
    v = np.gradient(np.asarray(d["x_m"]), t)
    ok = dict(d, v_mps=v.tolist())
    build_line_table(ok)  # consistent given v accepted
    bad_end = v.copy()
    bad_end[-1] = 0.01
    with pytest.raises(ValueError, match="speed"):
        build_line_table(dict(d, v_mps=bad_end.tolist()))
    bad_mid = v.copy()
    bad_mid[100] += 0.5
    with pytest.raises(ValueError, match="v_mps is inconsistent"):
        build_line_table(dict(d, v_mps=bad_mid.tolist()))
    a = np.gradient(v, t)
    # a consistent a is accepted only if it matches the spline's knot accelerations; a wild one is refused
    with pytest.raises(ValueError, match="a_mps2 is inconsistent"):
        build_line_table(dict(d, a_mps2=(a + 5.0).tolist()))
    with pytest.raises(ValueError, match="samples"):
        build_line_table(dict(d, v_mps=v[:-1].tolist()))


@pytest.mark.mujoco
def test_validation_refuses_knots_beyond_cylinder():
    with pytest.raises(ValueError, match="cylinder"):
        build_line_table(_good(), cylinder_half_length_m=0.08)  # 0.08 - 0.05 = 0.03 < 0.05
    build_line_table(_good(), cylinder_half_length_m=0.10)  # 0.05 <= 0.05


@pytest.mark.mujoco
def test_load_refuses_unreadable_and_non_json(tmp_path):
    with pytest.raises(ValueError, match="cannot read"):
        load_line_table(tmp_path / "nope.json")
    p = tmp_path / "x.json"
    p.write_text("{not json")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_line_table(p)
    p.write_text('{"version": 1, "t_s": [0, NaN, 0.02, 0.03], "x_m": [0, 0, 0, 0]}')
    with pytest.raises(ValueError, match="not valid JSON|non-finite"):
        load_line_table(p)
    p.write_text("[1, 2]")
    with pytest.raises(ValueError, match="JSON object"):
        load_line_table(p)


@pytest.mark.mujoco
def test_load_hash_and_provenance(tmp_path):
    p = write_line_table(tmp_path / "t.json", _good()["t_s"], _good()["x_m"], provenance={"a": 1})
    tbl = load_line_table(p)
    assert tbl.sha256 == hashlib.sha256(Path(p).read_bytes()).hexdigest()
    assert tbl.provenance == {"a": 1} and tbl.path == str(p)
    with pytest.raises(ValueError, match="start at 0"):  # the generator refuses an invalid table, writes nothing
        write_line_table(tmp_path / "bad.json", [0.0, 0.01, 0.02, 0.03], [0.1, 0.0, 0.0, 0.0])
    assert not (tmp_path / "bad.json").exists()


@pytest.mark.mujoco
def test_duration_rule():
    tbl = build_line_table(_good())
    validate_table_duration(tbl, DUR + 0.5)
    validate_table_duration(tbl, None)
    with pytest.raises(ValueError, match="duration"):
        validate_table_duration(tbl, DUR + 0.49)


# ----------------------------------------------------------------------------- the spline target
@pytest.mark.mujoco
def test_spline_equals_table_at_knots_and_matches_scipy():
    from scipy.interpolate import CubicSpline

    tbl = build_line_table(_good())
    for t, x in zip(tbl.t_s[1:-1:7], tbl.x_m[1:-1:7]):
        assert tbl.state(float(t))[0] == pytest.approx(float(x), abs=1e-12)
    cs = CubicSpline(tbl.t_s, tbl.x_m, bc_type=((1, 0.0), (1, 0.0)))
    for t in np.linspace(0.0007, DUR - 0.0007, 301):
        x, v, a = tbl.state(float(t))
        assert x == pytest.approx(float(cs(t)), abs=1e-10)
        assert v == pytest.approx(float(cs(t, 1)), abs=1e-9)
        assert a == pytest.approx(float(cs(t, 2)), abs=1e-7)
    # the table itself was a min-jerk profile: the spline reproduces its analytic derivative
    assert tbl.state(DUR / 4)[1] == pytest.approx(AMP * (30 * 0.5**2 - 60 * 0.5**3 + 30 * 0.5**4) / (DUR / 2), rel=1e-3)


@pytest.mark.mujoco
def test_spline_is_c2_across_knots_and_x_v_are_derivatives():
    rng = np.random.default_rng(0)
    t = np.arange(0.0, 1.0 + 1e-9, 0.01)
    x = np.sin(np.pi * t) ** 2 * 0.03 + 0.0 * t  # zero at ends, zero end speed
    tbl = build_line_table({"version": 1, "t_s": t.tolist(), "x_m": (x + 0.0).tolist()})
    for k in rng.integers(2, len(t) - 2, 20):
        tk = float(t[k])
        lo, hi = tbl.state(tk - 1e-9), tbl.state(tk + 1e-9)
        for a, b in zip(lo, hi):  # x, v, a all continuous
            assert a == pytest.approx(b, abs=1e-5)
    h = 1e-6
    for tt in np.linspace(0.013, 0.987, 41):
        assert tbl.state(tt)[1] == pytest.approx((tbl.state(tt + h)[0] - tbl.state(tt - h)[0]) / (2 * h), abs=1e-6)
        assert tbl.state(tt)[2] == pytest.approx((tbl.state(tt + h)[1] - tbl.state(tt - h)[1]) / (2 * h), abs=1e-4)


@pytest.mark.mujoco
def test_state_outside_the_table_is_zero_hold():
    tbl = build_line_table(_good())
    for t in (-1.0, 0.0, DUR, DUR + 0.3, 50.0):
        assert tbl.state(t) == (0.0, 0.0, 0.0)
    x, v = x_profile_target("table", 0.7, 0.0, DUR + 0.2, DUR + 1.0, table=tbl)
    assert (x, v) == (0.7, 0.0)
    assert x_profile_accel("table", 0.0, DUR + 0.2, DUR + 1.0, table=tbl) == 0.0


@pytest.mark.mujoco
def test_x_profile_target_and_accel_use_the_table():
    tbl = build_line_table(_good())
    x, v = x_profile_target("table", 0.7, 0.0, 0.5, 3.0, table=tbl)
    sx, sv, sa = tbl.state(0.5)
    assert (x, v) == (0.7 + sx, sv)
    assert x_profile_accel("table", 0.0, 0.5, 3.0, table=tbl) == sa
    with pytest.raises(ValueError, match="LineTable"):
        x_profile_target("table", 0.0, 0.0, 0.5, 3.0)
    with pytest.raises(ValueError, match="LineTable"):
        x_profile_accel("table", 0.0, 0.5, 3.0)


@pytest.mark.mujoco
def test_other_profiles_unchanged_by_the_table_kwarg():
    tbl = build_line_table(_good())
    for prof in ("min_jerk_move_hold", "min_jerk", "step", "ramp"):
        a = x_profile_target(prof, 0.1, 0.05, 0.5, 3.0, move_duration_s=1.0)
        b = x_profile_target(prof, 0.1, 0.05, 0.5, 3.0, move_duration_s=1.0, table=None)
        c = x_profile_target(prof, 0.1, 0.05, 0.5, 3.0, move_duration_s=1.0, table=tbl)  # ignored off-profile
        assert a == b == c
        assert x_profile_accel(prof, 0.05, 0.5, 3.0, move_duration_s=1.0) == x_profile_accel(
            prof, 0.05, 0.5, 3.0, move_duration_s=1.0, table=None
        )


# ----------------------------------------------------------------------------- plan + limits
@pytest.mark.mujoco
def test_plan_peaks_and_limit_checks():
    tbl = build_line_table(_good())
    plan = table_plan(tbl)
    assert plan["peak_abs_x_m"] == pytest.approx(AMP, rel=2e-3)
    assert plan["peak_abs_v_mps"] == pytest.approx(1.875 * AMP / (DUR / 2), rel=2e-3)
    assert plan["peak_abs_a_mps2"] == pytest.approx(5.7735 * AMP / (DUR / 2) ** 2, rel=5e-3)
    assert plan["travel_m"] == pytest.approx(2 * AMP, rel=1e-3) and plan["duration_s"] == DUR
    ok = dict(max_tcp_speed_mps=1.0, max_tcp_accel_mps2=5.0)
    check_table_plan_against_limits(plan, **ok)
    with pytest.raises(ValueError, match="peak speed"):
        check_table_plan_against_limits(plan, max_tcp_speed_mps=0.14, max_tcp_accel_mps2=5.0)  # 0.0933 < 0.09375
    check_table_plan_against_limits(plan, max_tcp_speed_mps=0.1407, max_tcp_accel_mps2=5.0)  # 0.0938 >= 0.09375
    with pytest.raises(ValueError, match="peak accel"):
        check_table_plan_against_limits(plan, max_tcp_speed_mps=1.0, max_tcp_accel_mps2=0.1)
    with pytest.raises(ValueError, match="cylinder"):
        check_table_plan_against_limits(plan, cylinder_half_length_m=0.09, **ok)
    check_table_plan_against_limits(plan, cylinder_half_length_m=0.10, **ok)


@pytest.mark.mujoco
def test_plan_sees_a_spline_overshoot_between_knots():
    # knots are inside the limit but the spline between them is not: the plan must use the spline's peak
    t = np.arange(0.0, 0.5 + 1e-9, 0.01)
    x = np.zeros_like(t)
    x[25] = 0.04  # a one-sample spike
    tbl = build_line_table({"version": 1, "t_s": t.tolist(), "x_m": x.tolist()})
    plan = table_plan(tbl)
    assert plan["peak_abs_x_m"] >= 0.04 - 1e-12
    assert plan["peak_abs_a_mps2"] > 100.0  # a 4 cm spike in 10 ms is a huge acceleration; the check will refuse it
    with pytest.raises(ValueError, match="peak accel"):
        check_table_plan_against_limits(plan, max_tcp_speed_mps=10.0, max_tcp_accel_mps2=5.0)


# ----------------------------------------------------------------------------- sim tool
def _sim_cmd(tmp_path, *extra, table=None):
    cmd = [
        sys.executable, str(REPO_ROOT / "tools" / "ur5e_mujoco_torque_experiments.py"),
        "--mode", "controller-rollout", "--controller-kind", "impedance",
        "--config", str(REPO_ROOT / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v3n_linefrm.yaml"),
        "--start-q-rad", "-2.3688", "-2.1801", "-1.8838", "-0.7962", "-1.5707963267948966", "0.0206",
        "--output-dir", str(tmp_path), "--no-plot",
    ]
    if table is not None:
        cmd += ["--trajectory-profile", "table", "--table-json", str(table)]
    return cmd + list(extra)


def _run(cmd, timeout=900):
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    return subprocess.run(cmd, env=env, cwd=REPO_ROOT, capture_output=True, text=True, timeout=timeout)


@pytest.mark.mujoco
@pytest.mark.slow
def test_sim_smoke_goal1_linefrm_follows_table_without_guard_trip(tmp_path):
    t = np.arange(0.0, 1.5 + 1e-9, 0.01)
    f = lambda u: 10 * u**3 - 15 * u**4 + 6 * u**5  # noqa: E731
    x = 0.05 * (f(np.clip(t / 0.75, 0, 1)) - f(np.clip((t - 0.75) / 0.75, 0, 1)))
    tbl = write_line_table(tmp_path / "t.json", t, x)
    res = _run(_sim_cmd(tmp_path / "out", "--duration", "2.5", table=tbl))
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    s = json.loads(Path(sorted(glob.glob(str(tmp_path / "out" / "*" / "summary.json")))[-1]).read_text())
    assert s["termination_reason"] == "duration_complete" and s["success"]
    assert s["trajectory_profile"] == "table" and s["target_x_delta"] == 0.0
    assert s["table_sha256"] == hashlib.sha256(Path(tbl).read_bytes()).hexdigest()
    assert s["table_duration_s"] == pytest.approx(1.5)
    assert s["table_planned_peak_abs_v_mps"] == pytest.approx(1.875 * 0.05 / 0.75, rel=2e-3)
    # the arm really moved out (a held pose would leave this ~0), and came back near the start
    assert s["table_achieved_peak_plus_m"] > 0.03
    assert abs(s["achieved_x_delta_m"]) < 0.02


@pytest.mark.mujoco
def test_sim_refuses_bad_table_args_without_running(tmp_path):
    t = np.arange(0.0, 1.5 + 1e-9, 0.01)
    f = lambda u: 10 * u**3 - 15 * u**4 + 6 * u**5  # noqa: E731
    x = 0.05 * (f(np.clip(t / 0.75, 0, 1)) - f(np.clip((t - 0.75) / 0.75, 0, 1)))
    tbl = write_line_table(tmp_path / "t.json", t, x)
    # too-short --duration
    res = _run(_sim_cmd(tmp_path / "o1", "--duration", "1.9", table=tbl), timeout=300)
    assert res.returncode == 2 and "table_refused" in res.stdout and "duration" in res.stdout
    # missing --table-json
    res = _run(_sim_cmd(tmp_path / "o2", "--duration", "2.5", "--trajectory-profile", "table"), timeout=300)
    assert res.returncode == 2 and "table_refused" in res.stdout and "requires --table-json" in res.stdout
    # --table-json without the table profile
    res = _run(_sim_cmd(tmp_path / "o3", "--duration", "2.5", "--table-json", str(tbl)), timeout=300)
    assert res.returncode == 2 and "table_refused" in res.stdout
    # over the speed limit (flag given): 0.05/1.5 < 0.0625
    res = _run(_sim_cmd(tmp_path / "o4", "--duration", "2.5", "--max-tcp-speed-mps", "0.05", table=tbl), timeout=300)
    assert res.returncode == 2 and "table_refused" in res.stdout and "peak speed" in res.stdout
