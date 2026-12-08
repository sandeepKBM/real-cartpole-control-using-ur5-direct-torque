"""safe_stop on the direct-torque link decelerates with STOPJ_DECEL_RAD_S2 = 10 rad/s^2 (user ruling
2026-12-08), not the 2.0 that let a real trip at 0.23 m/s coast 4.1 cm."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import hardware.direct_torque_link as dtl  # noqa: E402


class _Control:
    def __init__(self):
        self.calls = []

    def stopJ(self, a):
        self.calls.append(("stopJ", a))

    def servoStop(self):
        self.calls.append(("servoStop",))

    def stopScript(self):
        self.calls.append(("stopScript",))

    def disconnect(self):
        self.calls.append(("disconnect",))


def test_stopj_deceleration_constant_is_ten():
    assert dtl.STOPJ_DECEL_RAD_S2 == 10.0


def test_safe_stop_sends_stopj_at_the_ruled_deceleration_first():
    link = dtl.UR5eDirectTorqueLink("127.0.0.1", frequency_hz=500.0)
    ctl = _Control()
    link._control = ctl
    link.safe_stop("test")
    assert ctl.calls[0] == ("stopJ", 10.0)
    assert link._control is None
