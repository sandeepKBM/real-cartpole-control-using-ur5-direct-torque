"""``--trajectory-profile oscillate`` through the direct_torque CLI / x_transport / loop (fake links only,
no RTDE, no network). Refusals must happen before any connection."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hardware.direct_torque_transport import run_x_transport_direct_torque, validate_direct_torque_args  # noqa: E402

import test_hw_loop_fixes as hlf  # noqa: E402
from test_hw_loop_fixes import xt_fake  # noqa: E402,F401  (fixture)
from test_direct_torque_gain_overrides import CONFIG, _MockDTLink  # noqa: E402
from _guard_profile_configs import config_copy_with_safety  # noqa: E402

LINEFRM = REPO_ROOT / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v3n_linefrm.yaml"
FAST = dict(max_tcp_speed_mps_override=1.0, max_tcp_accel_mps2_override=10.0)


def _cli():
    spec = importlib.util.spec_from_file_location(
        "ur5e_direct_torque_x_transport_osc", REPO_ROOT / "tools" / "ur5e_direct_torque_x_transport.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(REPO_ROOT / "tools"))
    try:
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
    finally:
        sys.path.pop(0)
    return mod


CLI = _cli()


def _args(monkeypatch, *extra):
    monkeypatch.setattr(
        sys, "argv",
        ["x.py", "--robot-ip", "10.0.0.5", "--config", str(LINEFRM), "--control-mode", "direct_torque",
         "--trajectory-profile", "oscillate", *extra],
    )
    return CLI.parse_args()


OK = ["--osc-amplitude-m", "0.05", "--osc-period-s", "1.0", "--osc-cycles", "3", "--duration", "4",
      "--max-tcp-speed-mps", "1.0", "--max-tcp-accel-mps2", "10.0"]


def _replace(argv, flag, value):
    argv = list(argv)
    argv[argv.index(flag) + 1] = value
    return argv


def test_cli_accepts_valid_oscillate(monkeypatch, capsys):
    CLI.preflight_oscillate(_args(monkeypatch, *OK))
    assert "oscillate plan" in capsys.readouterr().out


@pytest.mark.parametrize("mode", ["position", "urscript", "velocity"])
def test_cli_refuses_non_direct_torque_modes(monkeypatch, mode):
    args = _args(monkeypatch, *OK)
    args.control_mode = mode
    with pytest.raises(ValueError, match="direct_torque"):
        CLI.preflight_oscillate(args)


@pytest.mark.parametrize(
    "flag,value,match",
    [
        ("--osc-amplitude-m", "0", "amplitude"),
        ("--osc-amplitude-m", "0.31", "amplitude"),
        ("--osc-period-s", "0.3", "period"),
        ("--osc-cycles", "1", "cycles"),
        ("--osc-cycles", "11", "cycles"),
        ("--duration", "3.4", "duration"),
        ("--max-tcp-speed-mps", "0.4", "peak speed"),  # 0.4/1.5 = 0.267 < 0.314
        ("--max-tcp-accel-mps2", "2.0", "peak accel"),
    ],
)
def test_cli_refuses_bad_parameters_and_limits(monkeypatch, flag, value, match):
    args = _args(monkeypatch, *_replace(OK, flag, value))
    with pytest.raises(ValueError, match=match):
        CLI.preflight_oscillate(args)


def test_cli_refuses_missing_osc_params(monkeypatch):
    args = _args(monkeypatch, "--duration", "4", "--max-tcp-speed-mps", "1.0")
    with pytest.raises(ValueError, match="requires"):
        CLI.preflight_oscillate(args)


def test_cli_refuses_against_monitor_defaults_when_no_limit_flags(monkeypatch):
    # defaults: 0.05 m/s -> planned 0.314 m/s is refused
    args = _args(monkeypatch, "--osc-amplitude-m", "0.05", "--osc-period-s", "1.0", "--osc-cycles", "3",
                 "--duration", "4")
    with pytest.raises(ValueError, match="peak speed"):
        CLI.preflight_oscillate(args)


def test_cli_refuses_amplitude_beyond_cylinder(monkeypatch, tmp_path):
    cfg = yaml.safe_load(LINEFRM.read_text())
    vol = dict(cfg["controller"]["safety"]["workspace_volume"])
    vol["x_half_length_m"] = 0.08
    small = config_copy_with_safety(LINEFRM, "cyl008", workspace_volume=vol)
    args = _args(monkeypatch, *OK)
    args.config = small
    with pytest.raises(ValueError, match="cylinder"):
        CLI.preflight_oscillate(args)


def test_osc_flags_without_oscillate_profile_refused(monkeypatch):
    args = _args(monkeypatch, *OK)
    args.trajectory_profile = "min_jerk_move_hold"
    with pytest.raises(ValueError, match="only meaningful"):
        CLI.preflight_oscillate(args)


def test_main_refuses_before_any_dashboard_or_rtde_call(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network/dashboard touched before the refusal")

    for name in ("power_on_and_release", "query_remote_control"):
        monkeypatch.setattr(CLI, name, boom)
    monkeypatch.setattr(CLI, "UR5eDirectTorqueLink", boom)
    monkeypatch.setattr(CLI, "run_x_transport", boom)
    monkeypatch.setattr(
        sys, "argv",
        ["x.py", "--robot-ip", "10.0.0.5", "--config", str(LINEFRM), "--control-mode", "position",
         "--trajectory-profile", "oscillate", "--i-understand-this-moves-the-robot", "--yes", *OK],
    )
    assert CLI.main() == 2


def test_run_x_transport_refuses_other_modes_before_any_rtde(xt_fake):
    for mode in ("position", "urscript", "velocity"):
        with pytest.raises(ValueError, match="direct_torque"):
            hlf.xt.run_x_transport(**hlf._xt_kwargs(
                control_mode=mode, trajectory_profile="oscillate",
                osc_amplitude_m=0.05, osc_period_s=1.0, osc_cycles=3, duration_s=4.0))
    assert [e for e in xt_fake if e != "link_constructed"] == []


def test_run_x_transport_bad_osc_refused_before_any_rtde_object(xt_fake):
    with pytest.raises(ValueError, match="amplitude"):
        hlf.xt.run_x_transport(**hlf._xt_kwargs(
            trajectory_profile="oscillate", osc_amplitude_m=0.9, osc_period_s=1.0, osc_cycles=3, duration_s=4.0,
            max_tcp_speed_mps_override=5.0, max_tcp_accel_mps2_override=50.0))
    assert [e for e in xt_fake if e != "link_constructed"] == []


def test_validate_refuses_planned_speed_before_connect(tmp_path):
    with pytest.raises(ValueError, match="peak speed"):
        validate_direct_torque_args(
            config_path=CONFIG, target_x_delta_m=0.0, move_duration_s=1.0, duration_s=4.0,
            motion_opt_in=True, trajectory_profile="oscillate",
            osc_amplitude_m=0.05, osc_period_s=1.0, osc_cycles=3, dynamics_source="local",
        )


@pytest.mark.hardware
def test_real_loop_with_fake_link_runs_profile_and_sends_torques(tmp_path: Path) -> None:
    link = _MockDTLink()
    sent: list[float] = []
    orig = link.direct_torque

    def rec(tau, *, friction_comp=True):
        sent.append(float(abs(tau[0])))
        orig(tau, friction_comp=friction_comp)

    link.direct_torque = rec  # type: ignore[method-assign]
    result = run_x_transport_direct_torque(
        link,  # type: ignore[arg-type]
        config_path=CONFIG, target_x_delta_m=0.02,  # ignored for oscillate (forced to 0)
        move_duration_s=1.0, duration_s=1.4, output_dir=tmp_path, motion_opt_in=True,
        record_latency=False, dynamics_source="local", trajectory_profile="oscillate",
        osc_amplitude_m=0.05, osc_period_s=0.4, osc_cycles=2, **FAST,
    )
    s = result.summary
    assert link.connect_calls == 1
    assert s["trajectory_profile"] == "oscillate"
    assert s["target_x_delta_m"] == 0.0 and s["move_duration_s"] == pytest.approx(0.8)
    assert s["osc_amplitude_m"] == 0.05 and s["osc_cycles"] == 2
    assert s["osc_commanded_peak_abs_v_mps"] == pytest.approx(0.05 * 2 * 3.141592653589793 / 0.4, rel=1e-3)
    assert "osc_achieved_peak_plus_m" in s and "osc_achieved_peak_minus_m" in s
    assert len(sent) > 100 and max(sent) > 0.0
    rows = [json.loads(line) for line in result.trace_path.read_text().splitlines()]
    tx = [r["target_x"] for r in rows]
    assert max(tx) - min(tx) > 0.05  # swings both sides of x0 (+-0.05)
    assert s["termination_reason"] == "duration_complete"
