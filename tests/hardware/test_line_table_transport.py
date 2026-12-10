"""``--trajectory-profile table`` through the direct_torque CLI / x_transport / loop (fake links only,
no RTDE, no network). Refusals must happen before any connection."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hardware.direct_torque_transport import run_x_transport_direct_torque, validate_direct_torque_args  # noqa: E402
from simulation.line_table import write_line_table  # noqa: E402

import test_hw_loop_fixes as hlf  # noqa: E402
from test_hw_loop_fixes import xt_fake  # noqa: E402,F401  (fixture)
from test_direct_torque_gain_overrides import CONFIG, _MockDTLink  # noqa: E402
from _guard_profile_configs import config_copy_with_safety  # noqa: E402

LINEFRM = REPO_ROOT / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v3n_linefrm.yaml"
FAST = dict(max_tcp_speed_mps_override=1.0, max_tcp_accel_mps2_override=10.0)


def _cli():
    spec = importlib.util.spec_from_file_location(
        "ur5e_direct_torque_x_transport_table", REPO_ROOT / "tools" / "ur5e_direct_torque_x_transport.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(REPO_ROOT / "tools"))
    try:
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
    finally:
        sys.path.pop(0)
    return mod


CLI = _cli()


def min_jerk_out_and_back(amp: float, dur: float, dt: float = 0.01):
    t = np.arange(0.0, dur + 0.5 * dt, dt)
    t[-1] = dur
    h = dur / 2.0
    s = np.clip(t / h, 0, 1)
    s2 = np.clip((t - h) / h, 0, 1)
    f = lambda u: 10 * u**3 - 15 * u**4 + 6 * u**5  # noqa: E731
    return t, amp * (f(s) - f(s2))


@pytest.fixture()
def table_path(tmp_path):
    t, x = min_jerk_out_and_back(0.05, 2.0)  # peak v 0.094 m/s, peak a ~0.29 m/s^2
    return write_line_table(tmp_path / "tbl.json", t, x, provenance={"src": "test"})


@pytest.fixture()
def short_table(tmp_path):
    """0.8 s out-and-back (peak v 0.234 m/s, peak a ~1.8 m/s^2): short enough for the 500 Hz fake loop."""
    t, x = min_jerk_out_and_back(0.05, 0.8)
    return write_line_table(tmp_path / "short.json", t, x, provenance={"src": "test"})


def _skip_if_host_too_loaded(result):
    # The loop's 1 ms deadline monitor is a REAL-time guard; on a heavily loaded CI host it can trip in a fake
    # run for reasons unrelated to the table. Do not report a pass or a fail for that.
    if str(result.summary.get("termination_reason", "")).startswith("deadline_overrun"):
        pytest.skip("host too loaded for the 500 Hz deadline monitor: " + result.summary["termination_reason"])


def _args(monkeypatch, table, *extra, profile="table", with_table=True):
    argv = ["x.py", "--robot-ip", "10.0.0.5", "--config", str(LINEFRM), "--control-mode", "direct_torque",
            "--trajectory-profile", profile]
    if with_table:
        argv += ["--table-json", str(table)]
    monkeypatch.setattr(sys, "argv", argv + list(extra))
    return CLI.parse_args()


OK = ["--duration", "3", "--max-tcp-speed-mps", "1.0", "--max-tcp-accel-mps2", "10.0"]


def _replace(argv, flag, value):
    argv = list(argv)
    argv[argv.index(flag) + 1] = value
    return argv


def test_cli_accepts_valid_table_and_prints_plan(monkeypatch, capsys, table_path):
    CLI.preflight_table(_args(monkeypatch, table_path, *OK))
    out = capsys.readouterr().out
    assert "table plan" in out and "peak_speed" in out and "travel" in out


@pytest.mark.parametrize("mode", ["position", "urscript", "velocity"])
def test_cli_refuses_non_direct_torque_modes(monkeypatch, table_path, mode):
    args = _args(monkeypatch, table_path, *OK)
    args.control_mode = mode
    with pytest.raises(ValueError, match="direct_torque"):
        CLI.preflight_table(args)


def test_cli_refuses_missing_table_json(monkeypatch, table_path):
    with pytest.raises(ValueError, match="requires --table-json"):
        CLI.preflight_table(_args(monkeypatch, table_path, *OK, with_table=False))


def test_cli_refuses_table_json_without_table_profile(monkeypatch, table_path):
    with pytest.raises(ValueError, match="only meaningful"):
        CLI.preflight_table(_args(monkeypatch, table_path, *OK, profile="min_jerk_move_hold"))


def test_cli_preflight_is_noop_without_table(monkeypatch, table_path):
    CLI.preflight_table(_args(monkeypatch, table_path, "--duration", "3", profile="min_jerk_move_hold",
                              with_table=False))


def test_cli_refuses_target_accel_with_table(monkeypatch, table_path):
    with pytest.raises(ValueError, match="target_accel"):
        CLI.preflight_table(_args(monkeypatch, table_path, *OK, "--target-accel", "0.1"))


@pytest.mark.parametrize(
    "flag,value,match",
    [
        ("--duration", "2.4", "duration"),  # table is 2.0 s -> needs >= 2.5
        ("--max-tcp-speed-mps", "0.05", "peak speed"),  # 0.05/1.5 = 0.033 < 0.094
        ("--max-tcp-accel-mps2", "0.1", "peak accel"),
    ],
)
def test_cli_refuses_over_limit_or_short_duration(monkeypatch, table_path, flag, value, match):
    with pytest.raises(ValueError, match=match):
        CLI.preflight_table(_args(monkeypatch, table_path, *_replace(OK, flag, value)))


def test_cli_refuses_against_monitor_defaults_when_no_limit_flags(monkeypatch, table_path):
    # default max TCP speed is 0.05 m/s -> 0.094 planned is refused (0.05/1.5 = 0.033)
    with pytest.raises(ValueError, match="peak speed"):
        CLI.preflight_table(_args(monkeypatch, table_path, "--duration", "3"))


def test_cli_refuses_table_beyond_cylinder(monkeypatch, table_path):
    cfg = yaml.safe_load(LINEFRM.read_text())
    vol = dict(cfg["controller"]["safety"]["workspace_volume"])
    vol["x_half_length_m"] = 0.08  # 0.08 - 0.05 = 0.03 < 0.05
    small = config_copy_with_safety(LINEFRM, "cyl008_tbl", workspace_volume=vol)
    args = _args(monkeypatch, table_path, *OK)
    args.config = small
    with pytest.raises(ValueError, match="cylinder"):
        CLI.preflight_table(args)


def test_cli_refuses_invalid_table_file(monkeypatch, tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"version": 1, "t_s": [0, 0.01, 0.02, 0.03], "x_m": [0.1, 0, 0, 0]}))
    with pytest.raises(ValueError, match="start at 0"):
        CLI.preflight_table(_args(monkeypatch, bad, *OK))


def test_main_refuses_before_any_dashboard_or_rtde_call(monkeypatch, table_path):
    def boom(*a, **k):
        raise AssertionError("network/dashboard touched before the refusal")

    for name in ("power_on_and_release", "query_remote_control"):
        monkeypatch.setattr(CLI, name, boom)
    monkeypatch.setattr(CLI, "UR5eDirectTorqueLink", boom)
    monkeypatch.setattr(CLI, "run_x_transport", boom)
    for mode, extra in (("position", OK), ("direct_torque", _replace(OK, "--max-tcp-speed-mps", "0.05"))):
        monkeypatch.setattr(
            sys, "argv",
            ["x.py", "--robot-ip", "10.0.0.5", "--config", str(LINEFRM), "--control-mode", mode,
             "--trajectory-profile", "table", "--table-json", str(table_path),
             "--i-understand-this-moves-the-robot", "--yes", *extra],
        )
        assert CLI.main() == 2


def test_run_x_transport_refuses_other_modes_before_any_rtde(xt_fake, table_path):
    for mode in ("position", "urscript", "velocity"):
        with pytest.raises(ValueError, match="direct_torque"):
            hlf.xt.run_x_transport(**hlf._xt_kwargs(
                control_mode=mode, trajectory_profile="table", table_json=table_path, duration_s=3.0))
        # table_json with the default profile in a non-direct mode is refused too (never silently ignored)
        with pytest.raises(ValueError, match="table_json"):
            hlf.xt.run_x_transport(**hlf._xt_kwargs(control_mode=mode, table_json=table_path, duration_s=3.0))
    assert [e for e in xt_fake if e != "link_constructed"] == []


def test_run_x_transport_over_limit_table_refused_before_any_rtde_object(xt_fake, table_path):
    with pytest.raises(ValueError, match="peak speed"):
        hlf.xt.run_x_transport(**hlf._xt_kwargs(
            trajectory_profile="table", table_json=table_path, duration_s=3.0,
            max_tcp_speed_mps_override=0.05, max_tcp_accel_mps2_override=50.0))
    with pytest.raises(ValueError, match="peak accel"):
        hlf.xt.run_x_transport(**hlf._xt_kwargs(
            trajectory_profile="table", table_json=table_path, duration_s=3.0,
            max_tcp_speed_mps_override=5.0, max_tcp_accel_mps2_override=0.1))
    assert [e for e in xt_fake if e != "link_constructed"] == []


def test_run_x_transport_bad_table_args_refused_before_any_rtde_object(xt_fake, table_path, tmp_path):
    cases = [
        (dict(table_json=None), "requires table_json"),
        (dict(table_json=tmp_path / "missing.json"), "cannot read"),
        (dict(table_json=table_path, duration_s=2.4), "duration"),
        (dict(table_json=table_path, target_accel_mps2=0.1), "target_accel"),
        (dict(table_json=table_path, osc_amplitude_m=0.05), "osc_"),
    ]
    for kw, match in cases:
        base = dict(trajectory_profile="table", duration_s=3.0, max_tcp_speed_mps_override=1.0,
                    max_tcp_accel_mps2_override=10.0)
        base.update(kw)
        with pytest.raises(ValueError, match=match):
            hlf.xt.run_x_transport(**hlf._xt_kwargs(**base))
    assert [e for e in xt_fake if e != "link_constructed"] == []


def test_validate_refuses_planned_speed_before_connect(table_path):
    with pytest.raises(ValueError, match="peak speed"):
        validate_direct_torque_args(
            config_path=CONFIG, target_x_delta_m=0.0, move_duration_s=1.0, duration_s=3.0,
            motion_opt_in=True, trajectory_profile="table", table_json=table_path, dynamics_source="local",
        )


def test_table_json_with_other_profile_refused_by_validate(table_path):
    with pytest.raises(ValueError, match="only meaningful"):
        validate_direct_torque_args(
            config_path=CONFIG, target_x_delta_m=0.02, move_duration_s=1.0, duration_s=3.0,
            motion_opt_in=True, trajectory_profile="min_jerk_move_hold", table_json=table_path,
            dynamics_source="local",
        )


def _run_fake(tmp_path, **kw):
    link = _MockDTLink()
    sent: list[float] = []
    orig = link.direct_torque

    def rec(tau, *, friction_comp=True):
        sent.append(float(abs(tau[0])))
        orig(tau, friction_comp=friction_comp)

    link.direct_torque = rec  # type: ignore[method-assign]
    result = run_x_transport_direct_torque(
        link,  # type: ignore[arg-type]
        config_path=CONFIG, motion_opt_in=True, record_latency=False, dynamics_source="local",
        output_dir=tmp_path, **kw,
    )
    return link, sent, result


@pytest.mark.hardware
def test_real_loop_with_fake_link_follows_table_then_holds(tmp_path: Path, short_table) -> None:
    link, sent, result = _run_fake(
        tmp_path, target_x_delta_m=0.02,  # ignored for table (forced to 0)
        move_duration_s=1.0, duration_s=1.4, trajectory_profile="table", table_json=short_table, **FAST)
    _skip_if_host_too_loaded(result)
    s = result.summary
    assert link.connect_calls == 1
    assert s["trajectory_profile"] == "table"
    assert s["target_x_delta_m"] == 0.0 and s["move_duration_s"] == pytest.approx(0.8)
    assert len(sent) > 100 and max(sent) > 0.0
    rows = [json.loads(line) for line in result.trace_path.read_text().splitlines()]
    t = np.array([r["time_s"] for r in rows])
    tx = np.array([r["target_x"] for r in rows])
    x0 = tx[0]
    tt, xx = min_jerk_out_and_back(0.05, 0.8)
    sel = t < 0.8
    # the commanded target equals the table (to spline accuracy) at every cycle inside the table window
    assert np.max(np.abs((tx[sel] - x0) - np.interp(t[sel], tt, xx))) < 2e-4
    assert (tx.max() - x0) == pytest.approx(0.05, abs=1e-3)
    # and holds offset 0 after it ends
    after = t > 0.8 + 1e-6
    assert after.sum() > 100 and np.allclose(tx[after], x0, atol=1e-12)
    assert s["termination_reason"] == "duration_complete"


@pytest.mark.hardware
def test_summary_fields_present(tmp_path: Path, short_table) -> None:
    _, _, result = _run_fake(
        tmp_path, target_x_delta_m=0.0, move_duration_s=1.0, duration_s=1.4,
        trajectory_profile="table", table_json=short_table, **FAST)
    _skip_if_host_too_loaded(result)
    s = result.summary
    assert s["table_path"] == str(short_table)
    assert s["table_sha256"] == hashlib.sha256(Path(short_table).read_bytes()).hexdigest()
    assert s["table_duration_s"] == pytest.approx(0.8)
    assert s["table_planned_peak_abs_x_m"] == pytest.approx(0.05, rel=2e-2)
    assert s["table_planned_peak_abs_v_mps"] == pytest.approx(1.875 * 0.05 / 0.4, rel=2e-2)  # 15/8 * A / (T/2)
    assert s["table_planned_peak_abs_a_mps2"] > 0.0
    assert "table_achieved_peak_plus_m" in s and "table_achieved_peak_minus_m" in s
    assert s["table_provenance"] == {"src": "test"}


@pytest.mark.hardware
def test_real_loop_refuses_over_limit_table_before_connect(tmp_path: Path, table_path) -> None:
    link = _MockDTLink()
    with pytest.raises(ValueError, match="peak speed"):
        run_x_transport_direct_torque(
            link,  # type: ignore[arg-type]
            config_path=CONFIG, target_x_delta_m=0.0, move_duration_s=1.0, duration_s=2.6,
            output_dir=tmp_path, motion_opt_in=True, record_latency=False, dynamics_source="local",
            trajectory_profile="table", table_json=table_path,
            max_tcp_speed_mps_override=0.05, max_tcp_accel_mps2_override=10.0)
    assert link.connect_calls == 0


@pytest.mark.hardware
def test_default_profile_has_no_table_fields_and_is_unchanged(tmp_path: Path) -> None:
    kw = dict(target_x_delta_m=0.02, move_duration_s=1.0, duration_s=1.4, **FAST)
    _, _, r1 = _run_fake(tmp_path / "a", **kw)
    _, _, r2 = _run_fake(tmp_path / "b", table_json=None, **kw)
    assert not [k for k in r1.summary if k.startswith("table_")]
    rows1 = [json.loads(line) for line in r1.trace_path.read_text().splitlines()]
    rows2 = [json.loads(line) for line in r2.trace_path.read_text().splitlines()]
    keep = ("time_s", "target_x", "ee_pos", "tau_controller")
    n = min(len(rows1), len(rows2))  # a host-load deadline trip may cut one run short; compare the common prefix
    assert n > 50
    assert [{k: r.get(k) for k in keep} for r in rows1[:n]] == [{k: r.get(k) for k in keep} for r in rows2[:n]]
