"""Safety-review fixes: effective move limits in summary.json, accel-violation cap, stopJ failure
recording, and early controller.line_frame validation. Fakes only; nothing connects to a robot."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hardware import x_transport as xt  # noqa: E402
from hardware.direct_torque_link import STOPJ_DECEL_RAD_S2, UR5eDirectTorqueLink  # noqa: E402
from hardware.direct_torque_transport import (  # noqa: E402
    MAX_ACCEL_CONSECUTIVE_VIOLATIONS, run_x_transport_direct_torque, validate_direct_torque_args,
)
from test_direct_torque_transport_pre_trip_trend import CONFIG, _MockDTLink  # noqa: E402

pytestmark = pytest.mark.hardware

DT_KW = dict(config_path=CONFIG, target_x_delta_m=0.0, move_duration_s=0.02, duration_s=0.03, motion_opt_in=True)


# ------------------------------------------------------------------ 2. effective limits + cap
def test_summary_records_effective_move_limits_from_the_monitor(tmp_path):
    result = run_x_transport_direct_torque(
        _MockDTLink(), output_dir=tmp_path, record_latency=False, dynamics_source="local",
        max_tcp_accel_mps2_override=1.5, accel_max_consecutive_violations_override=7,
        speed_hard_multiple_override=6.0, **DT_KW)
    eff = result.summary["effective_move_limits"]
    assert eff["max_tcp_accel_mps2"] == 1.5
    assert eff["accel_max_consecutive_violations"] == 7
    assert eff["speed_hard_multiple"] == 6.0
    for k in ("max_tcp_speed_mps", "accel_hard_multiple", "speed_max_consecutive_violations",
              "tcp_rate_source", "accel_gap_cycles"):
        assert k in eff
    import json
    assert json.loads((tmp_path / "summary.json").read_text())["effective_move_limits"] == eff


def test_accel_consecutive_violations_above_50_refused_before_anything():
    assert MAX_ACCEL_CONSECUTIVE_VIOLATIONS == 50
    validate_direct_torque_args(accel_max_consecutive_violations_override=50, **DT_KW)  # at the cap: ok
    with pytest.raises(ValueError, match="accel_max_consecutive_violations=51"):
        validate_direct_torque_args(accel_max_consecutive_violations_override=51, **DT_KW)
    with pytest.raises(ValueError, match="100 ms"):
        run_x_transport_direct_torque(
            _MockDTLink(), output_dir=None, record_latency=False, dynamics_source="local",
            accel_max_consecutive_violations_override=500, **DT_KW)


# ------------------------------------------------------------------ 3. stopJ failure recorded
class _Ctl:
    def __init__(self, stopj):
        self.stopj, self.calls = stopj, []

    def directTorque(self, tau, fc):
        return True

    def stopJ(self, a):
        self.calls.append(("stopJ", a))
        return self.stopj(a)

    def servoStop(self):
        self.calls.append("servoStop")

    def stopScript(self):
        self.calls.append("stopScript")

    def disconnect(self):
        pass


def _link(ctl):
    link = UR5eDirectTorqueLink("fake", control_factory=lambda *a: ctl, receive_factory=lambda *a: object())
    link.connect(with_control=True)
    return link


def _raise(_a):
    raise RuntimeError("controller says no")


@pytest.mark.parametrize("stopj,why", [(_raise, "controller says no"), (lambda a: False, "returned False")])
def test_stopj_failure_logged_recorded_and_stops_continue(stopj, why, caplog):
    ctl = _Ctl(stopj)
    link = _link(ctl)
    with caplog.at_level(logging.ERROR, logger="hardware.direct_torque_link"):
        link.safe_stop("unit test")
    assert why in (link.stopj_failure or "")
    assert any(why in r.getMessage() and "stopJ failed" in r.getMessage() for r in caplog.records)
    assert ctl.calls == [("stopJ", STOPJ_DECEL_RAD_S2), "servoStop", "stopScript"]  # still called after failure
    assert link._control is None  # disconnected as before


def test_stopj_success_path_unchanged(caplog):
    ctl = _Ctl(lambda a: None)
    link = _link(ctl)
    with caplog.at_level(logging.ERROR, logger="hardware.direct_torque_link"):
        link.safe_stop("unit test")
    assert link.stopj_failure is None and not caplog.records
    assert ctl.calls == [("stopJ", STOPJ_DECEL_RAD_S2), "servoStop", "stopScript"]
    ctl2 = _Ctl(lambda a: True)
    link2 = _link(ctl2)
    link2.safe_stop("unit test")
    assert link2.stopj_failure is None


class _StopJFailLink(_MockDTLink):
    stopj_failure = None

    def safe_stop(self, reason: str) -> None:
        self.stopj_failure = "stopJ raised RuntimeError: boom"
        super().safe_stop(reason)


def test_transport_summary_shows_stopj_failed(tmp_path):
    bad = run_x_transport_direct_torque(
        _StopJFailLink(), output_dir=tmp_path, record_latency=False, dynamics_source="local", **DT_KW)
    assert bad.summary["stopj_failed"] == "stopJ raised RuntimeError: boom"
    ok = run_x_transport_direct_torque(
        _MockDTLink(), output_dir=None, record_latency=False, dynamics_source="local", **DT_KW)
    assert ok.summary["stopj_failed"] is None


# ------------------------------------------------------------------ 4. line_frame validated before connect
BASE = yaml.safe_load(CONFIG.read_text())
VEL_CFG = REPO / "config" / "ur5e_real_velocity_goal1_xline.yaml"

BAD_SECTIONS = [
    pytest.param(("line_frame", {"enabled": True, "headng": 10}), "unknown", id="unknown_key"),
    pytest.param(("line_frame", {"enabled": "yes"}), "bool", id="bad_type"),
    pytest.param(("line_frame", [1, 2]), "mapping", id="not_mapping"),
    pytest.param(("lineframe", {"enabled": True}), "misspelling", id="misspelled_lineframe"),
    pytest.param(("line_frames", {"enabled": True}), "misspelling", id="misspelled_line_frames"),
    pytest.param(("linefrm", {"enabled": True}), "misspelling", id="misspelled_linefrm"),
]


def _cfg_with(base_path, tmp_path, key, value):
    cfg = yaml.safe_load(Path(base_path).read_text())
    cfg.setdefault("controller", {})[key] = value
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


@pytest.mark.parametrize("entry,match", BAD_SECTIONS)
def test_validate_direct_torque_args_rejects_bad_line_frame(tmp_path, entry, match):
    p = _cfg_with(CONFIG, tmp_path, *entry)
    with pytest.raises(ValueError, match=match):
        validate_direct_torque_args(**{**DT_KW, "config_path": p})
    validate_direct_torque_args(**DT_KW)  # control: the untouched config passes
    good = _cfg_with(CONFIG, tmp_path, "line_frame", {"enabled": True, "heading": "start_reach"})
    validate_direct_torque_args(**{**DT_KW, "config_path": good})  # well-formed section: syntax only


class _Boom:
    constructed = 0

    def __init__(self, *a, **k):
        type(self).constructed += 1
        raise AssertionError("a link was constructed / connected before the line_frame section was validated")


@pytest.mark.parametrize("entry,match", BAD_SECTIONS)
@pytest.mark.parametrize("mode,cls,base", [
    ("direct_torque", "UR5eDirectTorqueLink", CONFIG),
    ("velocity", "UR5eLink", VEL_CFG),
])
def test_x_transport_bad_line_frame_fails_before_any_link_or_moveJ(tmp_path, monkeypatch, mode, cls, base,
                                                                   entry, match):
    _Boom.constructed = 0
    monkeypatch.setattr(xt, cls, _Boom)
    p = _cfg_with(base, tmp_path, *entry)
    with pytest.raises(ValueError, match=match):
        xt.run_x_transport(
            control_mode=mode, robot_ip="127.0.0.1", config_path=p, target_x_delta_m=0.01,
            move_duration_s=1.0, duration_s=2.0, output_dir=tmp_path, motion_opt_in=True,
            start_q_rad=[-2.3688, -2.1801, -1.8838, -0.7962, -1.5707963267948966, 0.0206])
    assert _Boom.constructed == 0
