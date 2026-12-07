"""Start-up clock wait in ``pendulum_osc_transport`` (the "fresh" read after the preflight window).

The preflight itself reads the state several times; the stall is injected only AFTER
``run_preflight`` returns, i.e. exactly at the read the wait replaced. Offline, fakes only.
"""

from __future__ import annotations

import time

import pytest

import test_pendulum_osc_transport as tpo
from hardware import pendulum_osc_transport as pot
from _guard_profile_configs import config_copy_with_safety

# fixtures (module-scoped heavy objects) from the existing pendulum test module
from test_pendulum_osc_transport import dyn, fk  # noqa: F401

pytestmark = pytest.mark.hardware

SHORT_TIMEOUT_S = 0.05


class _Gate:
    """Robot clock for FakeReceive: live (monotonic) until ``freeze`` reads are armed."""

    def __init__(self) -> None:
        self.freeze = 0
        self.last = time.monotonic()
        self.reads_while_frozen = 0

    def getTimestamp(self, _receive) -> float:
        if self.freeze > 0:
            self.freeze -= 1
            self.reads_while_frozen += 1
            return self.last
        self.last = time.monotonic()
        return self.last


def _arm_after_preflight(monkeypatch, gate: _Gate, n_frozen_reads: int) -> None:
    monkeypatch.setattr(tpo.FakeReceive, "getTimestamp", lambda self: gate.getTimestamp(self))
    real_preflight = pot.run_preflight

    def _preflight_then_freeze(*args, **kwargs):
        out = real_preflight(*args, **kwargs)
        gate.freeze = n_frozen_reads
        return out

    monkeypatch.setattr(pot, "run_preflight", _preflight_then_freeze)


def test_fresh_read_waits_for_live_clock_and_run_is_not_stale(tmp_path, fk, dyn, monkeypatch):
    gate = _Gate()
    _arm_after_preflight(monkeypatch, gate, n_frozen_reads=8)
    link = tpo.make_link(fk)
    res = tpo.run("r2_damp", link, tpo.FakeSensor(), tpo.CONFIG, tmp_path, dyn=dyn, fk=fk, duration=0.1)
    assert "stale_state" not in res.summary["termination_reason"], res.summary["termination_reason"]
    assert res.ok, res.reason
    assert gate.reads_while_frozen == 8
    assert res.summary["startup_clock"]["outcome"] == "live"
    assert res.summary["startup_clock"]["advances"] == 3
    assert "phase" not in res.summary


def test_clock_frozen_forever_after_preflight_refuses_with_zero_torque(tmp_path, fk, dyn, monkeypatch):
    gate = _Gate()
    _arm_after_preflight(monkeypatch, gate, n_frozen_reads=10**9)
    cfg = config_copy_with_safety(tpo.CONFIG, "startup_short_pot", startup_clock_timeout_s=SHORT_TIMEOUT_S)
    link = tpo.make_link(fk)
    res = tpo.run("r2_damp", link, tpo.FakeSensor(), cfg, tmp_path, dyn=dyn, fk=fk, duration=0.1)
    assert not res.ok
    assert link.log["torque"] == []
    assert res.summary["torque_sent"] is False
    assert res.summary["startup_clock"]["outcome"] == "timeout"
    assert res.summary["startup_clock"]["timeout_s"] == SHORT_TIMEOUT_S  # YAML reached the helper
    assert res.summary["phase"] == "startup"
    assert res.summary["termination_reason"].startswith("refused to start: robot clock advanced 0/3")
    assert link.log["safe_stop"] >= 1


def test_summary_carries_startup_clock_on_every_run(tmp_path, fk, dyn):
    link = tpo.make_link(fk)
    res = tpo.run("r2_damp", link, tpo.FakeSensor(), tpo.CONFIG, tmp_path, dyn=dyn, fk=fk, duration=0.1)
    assert res.summary["startup_clock"]["outcome"] == "live"


def test_bad_startup_clock_yaml_fails_before_connect(tmp_path, fk, dyn):
    cfg = config_copy_with_safety(tpo.CONFIG, "startup_bad_pot", startup_clock_advances=0)
    link = tpo.make_link(fk)
    with pytest.raises(ValueError, match="startup_clock_advances"):
        tpo.run("r2_damp", link, tpo.FakeSensor(), cfg, tmp_path, dyn=dyn, fk=fk, duration=0.1)
    assert link.log["connect"] == []
