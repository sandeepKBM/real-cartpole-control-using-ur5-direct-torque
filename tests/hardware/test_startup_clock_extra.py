"""validate_startup_clock bounds (N1) and "the start is the NEWEST read" loop-level tests (S4).

Offline, fakes only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from hardware.direct_torque_transport import run_x_transport_direct_torque  # noqa: E402
from hardware.link import UR5eLink  # noqa: E402
from hardware.position_transport import run_x_transport_position  # noqa: E402
from hardware.safety import CartesianMoveMonitor, validate_startup_clock  # noqa: E402

from test_deadline_and_staleness import CONFIG, _MockDTLink, _PosControl, _PosReceive  # noqa: E402


@pytest.mark.parametrize("advances", [None, True, False, "3", 3.0, 2.5, 0, -1, 101, np.bool_(True)])
def test_validate_startup_clock_rejects_bad_advances_with_valueerror(advances):
    with pytest.raises(ValueError, match="startup_clock_advances"):
        validate_startup_clock(advances, 0.5)


@pytest.mark.parametrize("timeout", [None, True, "0.5", 0, 0.0, -0.1, 5.01, 6, float("nan"), float("inf")])
def test_validate_startup_clock_rejects_bad_timeout_with_valueerror(timeout):
    with pytest.raises(ValueError, match="startup_clock_timeout_s"):
        validate_startup_clock(3, timeout)


def test_validate_startup_clock_accepts_edges_and_numpy_ints():
    assert validate_startup_clock(1, 1e-3) == (1, 1e-3)
    assert validate_startup_clock(100, 5.0) == (100, 5.0)
    assert validate_startup_clock(np.int64(4), 1) == (4, 1.0)


@pytest.mark.hardware
def test_direct_torque_start_is_the_newest_read_after_the_wait(tmp_path):
    step = 1.0e-4
    link = _MockDTLink(frozen_first=8, ts_start=5.0, tcp_x_drift=(step, 40))
    result = run_x_transport_direct_torque(
        link,  # type: ignore[arg-type]
        config_path=CONFIG, target_x_delta_m=0.01, move_duration_s=0.1, duration_s=0.2,
        output_dir=tmp_path, motion_opt_in=True, record_latency=False, dynamics_source="rtde",
    )
    reads = result.summary["startup_clock"]["reads"]
    assert reads >= 4
    expected_x0 = 0.4 + reads * step  # the read the wait returned, not the first read's value
    assert result.summary["initial_ee_pos"][0] == pytest.approx(expected_x0, abs=1e-12)
    assert result.summary["initial_ee_pos"][0] != pytest.approx(0.4 + step, abs=1e-9)


@pytest.mark.hardware
def test_position_start_is_the_newest_read_after_the_wait(tmp_path, monkeypatch):
    step = 1.0e-4
    receive = _PosReceive(frozen_first=8, tcp_x_drift=(step, 40))
    link = UR5eLink("127.0.0.1", 500.0, receive_factory=lambda ip, freq: receive,
                    control_factory=lambda ip, freq: _PosControl(receive))
    seen: dict = {}
    real_set_start = CartesianMoveMonitor.set_start

    def spy(self, start_pose, *a, **kw):
        seen.setdefault("start_x", float(start_pose[0]))
        return real_set_start(self, start_pose, *a, **kw)

    monkeypatch.setattr(CartesianMoveMonitor, "set_start", spy)
    result = run_x_transport_position(
        link, config_path=CONFIG, target_x_delta_m=0.01, move_duration_s=0.1, duration_s=0.2,
        output_dir=tmp_path, motion_opt_in=True, rate_hz=500.0, shadow_osc=False,
    )
    reads = result.summary["startup_clock"]["reads"]
    expected_x0 = 0.4 + reads * step
    assert result.summary["initial_ee_pos"][0] == pytest.approx(expected_x0, abs=1e-12)
    assert seen["start_x"] == pytest.approx(expected_x0, abs=1e-12)
