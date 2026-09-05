"""State sources for the RT node: a real RTDE-backed source and an offline stub.

The RT loop reads a StateSource each cycle and gets back a plain dict mirroring
controller_core/state_types.RobotState. The stub lets the node (and its tests) run
with no robot present; the RTDE source wraps the repo's hardware link. Selecting the
stub when no rtde_ip is given is what makes receive-only development safe by default.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# Goal-1 home pose (ARM_Q0 with wrist_2 = -90 deg), used only for synthetic stub state.
ARM_Q0 = np.array([-2.3688, -2.1801, -1.8838, -0.7962, -1.5707963, 0.0206], dtype=np.float64)


class StateSource:
    """Interface: read() -> RobotState-shaped dict; close() to release resources."""

    def read(self) -> dict[str, Any]:  # pragma: no cover - interface
        raise NotImplementedError

    def close(self) -> None:  # pragma: no cover - interface
        pass


class StubStateSource(StateSource):
    """Synthetic, no-hardware state source for offline dev / CI / dry-run.

    Emits a fixed home pose with zero velocities and an identity Jacobian. It is
    NOT a dynamics simulator -- it exists so the node's threading, telemetry, and
    timing paths can be exercised without a robot. Never used to command anything.
    """

    def __init__(self, q0: np.ndarray | None = None) -> None:
        self._q = np.asarray(q0 if q0 is not None else ARM_Q0, dtype=np.float64).reshape(6)

    def read(self) -> dict[str, Any]:
        return {
            "q": self._q.copy(),
            "qd": np.zeros(6),
            "ee_pos": np.array([0.5, 0.0, 0.3]),
            "ee_quat": np.array([1.0, 0.0, 0.0, 0.0]),  # [w,x,y,z]
            "ee_lin_vel": np.zeros(3),
            "ee_ang_vel": np.zeros(3),
            "jacobian": np.eye(6),
            "source": "stub",
        }


class RtdeStateSource(StateSource):
    """Real UR5e state via the repo's hardware link (ur_rtde under the hood).

    Import-guarded: constructing this requires ur_rtde and a reachable robot, so it
    is only built when an rtde_ip is provided. Wraps UR5eDirectTorqueLink (500 Hz,
    exposes get_jacobian/get_mass_matrix) so the RT loop can read state + Jacobian
    from one owner of the RTDE control interface (see plan risk R1: single owner).
    """

    def __init__(self, robot_ip: str, frequency_hz: float = 500.0) -> None:
        from real_cartpole_rt.repo_path import ensure_repo_on_path

        ensure_repo_on_path()
        from hardware.direct_torque_link import UR5eDirectTorqueLink  # type: ignore

        self._link = UR5eDirectTorqueLink(robot_ip, frequency_hz=float(frequency_hz))
        self._link.connect(with_control=False)  # receive-only until motion is armed

    def read(self) -> dict[str, Any]:
        st = self._link.read_state()  # hardware.link state object
        q = np.asarray(st.q, dtype=np.float64).reshape(6)
        qd = np.asarray(st.qd, dtype=np.float64).reshape(6)
        ee_pos = np.asarray(getattr(st, "ee_pos", np.zeros(3)), dtype=np.float64).reshape(3)
        ee_quat = np.asarray(getattr(st, "ee_quat", np.array([1.0, 0, 0, 0])), dtype=np.float64).reshape(4)
        ee_lin = np.asarray(getattr(st, "ee_lin_vel", np.zeros(3)), dtype=np.float64).reshape(3)
        ee_ang = np.asarray(getattr(st, "ee_ang_vel", np.zeros(3)), dtype=np.float64).reshape(3)
        try:
            jac = np.asarray(self._link.get_jacobian(), dtype=np.float64).reshape(6, 6)
        except Exception:
            jac = np.eye(6)
        return {
            "q": q, "qd": qd, "ee_pos": ee_pos, "ee_quat": ee_quat,
            "ee_lin_vel": ee_lin, "ee_ang_vel": ee_ang, "jacobian": jac,
            "safety_status": getattr(st, "safety_status", None), "source": "rtde",
        }

    def close(self) -> None:
        try:
            self._link.disconnect()
        except Exception:
            pass


def make_state_source(robot_ip: str | None, frequency_hz: float, *, dry_run: bool) -> StateSource:
    """Pick the source: stub when no robot_ip (offline/dry-run dev), else real RTDE."""
    if not robot_ip:
        return StubStateSource()
    return RtdeStateSource(robot_ip, frequency_hz=frequency_hz)
