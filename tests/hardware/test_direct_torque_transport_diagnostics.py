"""Controller-internal diagnostics (jacobian_cond, task_backtrack_iters,
task_scale, singular_scale) must reach ``trace_rows`` -- previously computed
by ``controller.compute()`` every cycle but silently discarded, which blocked
the 2026-07-28 velocity-overshoot investigation (see
docs/status/clock_timing_late_cycles_2026-07-28.md)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest

from hardware.direct_torque_link import UR5eDirectTorqueLink
from hardware.direct_torque_transport import run_x_transport_direct_torque
from hardware.link import UR5eState
from hardware.poses import HEIGHT_ALPHA_0_5_Q
from hardware.safety import UR5eSafetyLimits

REPO_ROOT = Path(__file__).resolve().parents[2]
from _guard_profile_configs import legacy_tube_copy  # noqa: E402

# legacy_tube copy: the live-torque loop refuses the shipped config (workspace profile, no volume).
CONFIG = legacy_tube_copy(REPO_ROOT / "config" / "ur5e_mujoco_torque_osc_tuned.yaml")


class _MockDTLink:
    def __init__(self) -> None:
        self._tcp_x = 0.35  # off target so kp_x actually produces a nonzero Fx
        self.limits = UR5eSafetyLimits()
        self.connect_calls = 0

    def connect(self) -> None:
        self.connect_calls += 1

    def read_state(self) -> UR5eState:
        return UR5eState(
            q=HEIGHT_ALPHA_0_5_Q.copy(),
            qd=np.zeros(6),
            tcp_pose=np.array([self._tcp_x, -0.2, 0.3, 0.0, 3.14, 0.0]),
            host_stamp_ns=time.monotonic_ns(),
            robot_timestamp_s=None,
            safety_status=None,
        )

    def get_jacobian(self) -> np.ndarray:
        return np.eye(6)

    def get_mass_matrix(self) -> np.ndarray:
        return np.eye(6)

    def direct_torque(self, tau_nm: np.ndarray, *, friction_comp: bool = True) -> None:
        self._tcp_x += float(tau_nm[0]) * 1e-6

    @staticmethod
    def compose_robot_state(link_state, *, jacobian, mass_matrix, time_s, target_x, target_x_vel, dt_s=None, target_x_accel=None, transport_axis_index=0):
        return UR5eDirectTorqueLink.compose_robot_state(
            link_state, jacobian=jacobian, mass_matrix=mass_matrix,
            time_s=time_s, target_x=target_x, target_x_vel=target_x_vel, dt_s=dt_s,
            target_x_accel=target_x_accel, transport_axis_index=transport_axis_index,
        )

    def build_robot_state(self, link_state, *, time_s, target_x, target_x_vel, dt_s=None, transport_axis_index=0):
        return self.compose_robot_state(
            link_state, jacobian=self.get_jacobian(), mass_matrix=self.get_mass_matrix(),
            time_s=time_s, target_x=target_x, target_x_vel=target_x_vel, dt_s=dt_s,
            transport_axis_index=transport_axis_index,
        )

    def safe_stop(self, reason: str) -> None:
        pass


@pytest.mark.hardware
def test_trace_rows_include_controller_diagnostics(tmp_path: Path) -> None:
    link = _MockDTLink()
    result = run_x_transport_direct_torque(
        link,  # type: ignore[arg-type]
        config_path=CONFIG, target_x_delta_m=0.01,
        move_duration_s=0.02, duration_s=0.03, output_dir=tmp_path,
        motion_opt_in=True, record_latency=False, dynamics_source="local",
    )
    assert result.trace_path is not None
    rows = [json.loads(line) for line in result.trace_path.read_text().splitlines()]
    assert rows, "expected at least one trace row"

    diagnostic_fields = ("jacobian_cond", "singular_scale", "task_scale", "task_backtrack_iters")
    row = rows[0]
    for field_name in diagnostic_fields:
        assert field_name in row, f"trace row missing controller diagnostic field {field_name!r}"
        assert row[field_name] is not None, f"trace row field {field_name!r} is None, not populated"

    # jacobian_cond/singular_scale/task_scale are floats, task_backtrack_iters
    # is an int -- confirm they came through as real numeric values, not
    # placeholders or NaN.
    assert np.isfinite(row["jacobian_cond"])
    assert np.isfinite(row["singular_scale"])
    assert np.isfinite(row["task_scale"])
    assert isinstance(row["task_backtrack_iters"], int)
    assert row["task_backtrack_iters"] >= 0


class _StampedDTLink(_MockDTLink):
    """Same mock link, but the robot reports its clock (``getTimestamp``)."""

    def __init__(self) -> None:
        super().__init__()
        self._robot_t = 1000.0

    def read_state(self) -> UR5eState:
        st = super().read_state()
        self._robot_t += 0.002
        return UR5eState(q=st.q, qd=st.qd, tcp_pose=st.tcp_pose, host_stamp_ns=st.host_stamp_ns,
                         robot_timestamp_s=self._robot_t, safety_status=st.safety_status)


def test_trace_rows_log_robot_timestamp_only_when_reported(tmp_path: Path) -> None:
    kw = dict(config_path=CONFIG, target_x_delta_m=0.01, move_duration_s=0.02, duration_s=0.03,
              motion_opt_in=True, record_latency=False, dynamics_source="local")
    stamped = run_x_transport_direct_torque(_StampedDTLink(), output_dir=tmp_path / "a", **kw)  # type: ignore[arg-type]
    rows = [json.loads(line) for line in stamped.trace_path.read_text().splitlines()]
    stamps = [r["robot_timestamp_s"] for r in rows]
    assert stamps and all(isinstance(t, float) for t in stamps) and stamps == sorted(stamps)
    plain = run_x_transport_direct_torque(_MockDTLink(), output_dir=tmp_path / "b", **kw)  # type: ignore[arg-type]
    rows = [json.loads(line) for line in plain.trace_path.read_text().splitlines()]
    assert rows and all("robot_timestamp_s" not in r for r in rows)  # row shape unchanged without a robot clock
