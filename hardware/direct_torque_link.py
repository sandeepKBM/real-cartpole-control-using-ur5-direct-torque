"""RTDE connection specialized for PolyScope ``direct_torque()`` control.

Unlike ``hardware.link.UR5eLink`` (``servoL`` position streaming), this opens
the control socket and streams joint torques via ``ur_rtde``'s
``RTDEControlInterface.directTorque()``. PolyScope compensates gravity inside
``direct_torque()`` -- callers must not add gravity compensation on top.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable

import numpy as np

from controller_core.kinematics_utils import rotvec_to_quat_wxyz

from .link import RTDELinkError, RTDEStateError, UR5eState, _load_rtde_classes
from .pendulum_sidecar import PendulumLinkMixin
from .safety import ConnectionHealth, UR5eSafetyLimits, read_robot_safety_status

#: Joint deceleration [rad/s^2] of the stopJ in ``safe_stop`` (user ruling 2026-12-08: 10 rad/s^2).
#: Measured on the real arm at 2.0: a trip at 0.226 m/s TCP / 0.736 rad/s peak joint speed coasted 4.1 cm;
#: stopping distance ~ v_tcp * qd_max / (2 * decel), so 0.75 m/s at 2 rad/s stops in ~7.5 cm here.
STOPJ_DECEL_RAD_S2 = 10.0

logger = logging.getLogger(__name__)


def _reshape_square_matrix(flat: Any, *, name: str) -> np.ndarray:
    arr = np.asarray(flat, dtype=np.float64).reshape(-1)
    n = int(round(np.sqrt(arr.size)))
    if n * n != arr.size:
        raise RTDEStateError(f"{name} returned {arr.size} elements; expected a square matrix")
    return arr.reshape(n, n)


class UR5eDirectTorqueLink(PendulumLinkMixin):
    """Receive + direct-torque control over RTDE."""

    def __init__(
        self,
        robot_ip: str,
        frequency_hz: float = 500.0,
        *,
        limits: UR5eSafetyLimits | None = None,
        control_factory: Callable[[str, float], Any] | None = None,
        receive_factory: Callable[[str, float], Any] | None = None,
    ) -> None:
        if not robot_ip:
            raise ValueError("robot_ip must be a non-empty string")
        if frequency_hz <= 0.0:
            raise ValueError("frequency_hz must be positive")
        self.robot_ip = str(robot_ip)
        self.frequency_hz = float(frequency_hz)
        self.limits = limits or UR5eSafetyLimits()
        self.limits.validate()
        self.health = ConnectionHealth(max_state_age_s=self.limits.state_stale_max_s)
        self._control_factory = control_factory
        self._receive_factory = receive_factory
        self._control: Any | None = None
        self._receive: Any | None = None
        #: None, or why the last safe_stop()'s stopJ failed (exception text / 'returned False').
        #: Survives disconnect(); the transport copies it into summary.json as ``stopj_failed``.
        self.stopj_failure: str | None = None

    def connect(self, *, with_control: bool = True) -> None:
        """Start the pendulum sidecar (before any RTDE object; ``require`` refuses here), then open RTDE."""
        self._pendulum_start(RTDELinkError)
        try:
            self._connect_rtde(with_control=with_control)
        except BaseException:
            self._pendulum_stop()
            raise

    def _connect_rtde(self, *, with_control: bool = True) -> None:
        """Open the receive socket, and the control socket too if
        ``with_control`` (default True, matching every existing call site's
        prior unconditional behavior exactly). Set ``with_control=False`` for
        a receive-only probe that never opens (and never validates
        ``directTorque()`` on) the control interface -- mirrors
        ``UR5eLink.connect(with_control=...)``."""
        if self._receive is None:
            if self._receive_factory is not None:
                self._receive = self._receive_factory(self.robot_ip, self.frequency_hz)
            else:
                _, receive_cls = _load_rtde_classes()
                try:
                    self._receive = receive_cls(self.robot_ip, self.frequency_hz)
                except Exception as exc:
                    raise RTDELinkError(f"Failed to open RTDE receive interface: {exc}") from exc

        if with_control and self._control is None:
            if self._control_factory is not None:
                self._control = self._control_factory(self.robot_ip, self.frequency_hz)
            else:
                control_cls, _ = _load_rtde_classes()
                try:
                    self._control = control_cls(self.robot_ip, self.frequency_hz)
                except Exception as exc:
                    raise RTDELinkError(f"Failed to open RTDE control interface: {exc}") from exc
            if not callable(getattr(self._control, "directTorque", None)):
                raise RTDELinkError(
                    "Connected RTDE control interface has no directTorque() method. "
                    "Upgrade ur_rtde to >=1.6 and ensure PolyScope >=5.23 with remote control enabled."
                )

    def read_state(self) -> UR5eState:
        if self._receive is None:
            raise RTDEStateError("read_state() called before connect()")
        host_stamp_ns = time.monotonic_ns()
        try:
            q = self._receive.getActualQ()
            qd = self._receive.getActualQd()
            tcp_pose = self._receive.getActualTCPPose()
        except Exception as exc:
            raise RTDEStateError(f"RTDE state read failed: {exc}") from exc

        q_arr = np.asarray(q, dtype=np.float64).reshape(-1)
        qd_arr = np.asarray(qd, dtype=np.float64).reshape(-1)
        pose_arr = np.asarray(tcp_pose, dtype=np.float64).reshape(-1)
        if q_arr.shape[0] != 6 or qd_arr.shape[0] != 6 or pose_arr.shape[0] != 6:
            raise RTDEStateError(
                f"unexpected shapes: q={q_arr.shape}, qd={qd_arr.shape}, tcp_pose={pose_arr.shape}"
            )
        if not np.all(np.isfinite(q_arr + qd_arr + pose_arr)):
            raise RTDEStateError("NaN/Inf in q, qd, or tcp_pose")

        robot_timestamp_s = None
        get_timestamp = getattr(self._receive, "getTimestamp", None)
        if get_timestamp is not None:
            try:
                robot_timestamp_s = float(get_timestamp())
            except Exception as exc:
                # The getter EXISTS but failed: fail closed. Returning None here would make the start-up
                # clock wait return at once ("no_robot_clock") and disable stale detection for the run.
                raise RTDEStateError(f"getTimestamp() failed: {exc}") from exc

        safety_status = read_robot_safety_status(self._receive)

        state = UR5eState(
            q=q_arr,
            qd=qd_arr,
            tcp_pose=pose_arr,
            host_stamp_ns=host_stamp_ns,
            robot_timestamp_s=robot_timestamp_s,
            safety_status=safety_status,
            pendulum=self._pendulum_reading(),
        )
        self.health.record_success(host_stamp_ns)
        return state

    def get_jacobian(self) -> np.ndarray:
        if self._control is None:
            raise RTDEStateError("get_jacobian() called before connect()")
        try:
            flat = self._control.getJacobian()
        except Exception as exc:
            raise RTDEStateError(f"getJacobian() failed: {exc}") from exc
        return _reshape_square_matrix(flat, name="getJacobian")

    def get_mass_matrix(self) -> np.ndarray:
        if self._control is None:
            raise RTDEStateError("get_mass_matrix() called before connect()")
        try:
            flat = self._control.getMassMatrix()
        except Exception as exc:
            raise RTDEStateError(f"getMassMatrix() failed: {exc}") from exc
        return _reshape_square_matrix(flat, name="getMassMatrix")

    def direct_torque(self, tau_nm: np.ndarray, *, friction_comp: bool = True) -> None:
        if self._control is None:
            raise RTDEStateError("direct_torque() called before connect()")
        tau = np.asarray(tau_nm, dtype=np.float64).reshape(6)
        if not np.all(np.isfinite(tau)):
            raise RTDEStateError("direct_torque() got non-finite torques")
        try:
            result = self._control.directTorque(tau.tolist(), friction_comp)
        except Exception as exc:
            raise RTDEStateError(f"directTorque() failed: {exc}") from exc
        if result is False:
            raise RTDEStateError("directTorque() returned false")

    @staticmethod
    def compose_robot_state(
        link_state: UR5eState,
        *,
        jacobian: np.ndarray,
        mass_matrix: np.ndarray,
        time_s: float,
        target_x: float,
        target_x_vel: float,
        dt_s: float | None = None,
        target_x_accel: float | None = None,
        transport_axis_index: int = 0,
        line_frame: Any = None,
    ) -> dict[str, np.ndarray | float | bool | None]:
        """Map RTDE telemetry + pre-fetched dynamics into controller_core RobotState.

        ``line_frame`` (a ``controller_core.line_frame.LineFrame`` or ``None``): when given, the
        CARTESIAN parts of the state (``ee_pos``, ``ee_quat``, ``ee_lin_vel``/``ee_ang_vel`` and both
        3-row blocks of ``jacobian``) are expressed in the line frame; joint quantities are frame-free
        and untouched. ``None`` (default) is the unchanged base-frame behaviour.

        ``dt_s`` is the real per-cycle timestep (seconds), when the caller has
        one cheaply available (e.g. the measured interval between successive
        control-loop cycles) -- optional and additive; omitted (``None``)
        callers get byte-identical dicts to before this parameter existed.
        See ``controller_core/state_types.py``'s ``RobotState.dt_s`` docstring.

        ``target_x_accel`` is the analogous optional/additive reference
        acceleration (see ``simulation/ur5e_mujoco_torque.py::x_profile_accel``
        and ``CartesianImpedanceConfig.acceleration_feedforward``) -- same
        None-by-default, byte-identical-dict-when-omitted contract as ``dt_s``.

        ``transport_axis_index`` is the world Cartesian axis ``target_x``/
        ``target_x_vel`` refer to (0=X default, 1=Y, 2=Z) -- see
        ``controller_core/state_types.py``'s ``RobotState.transport_axis_index``.
        It was previously hardcoded to 0 here; omitting it reproduces that
        exactly. Note ``XAxisCartesianImpedanceController`` itself does not
        read this field (it regulates world-X unconditionally), so a non-zero
        value only reaches axis-aware consumers of the state contract.
        """
        tcp = np.asarray(link_state.tcp_pose, dtype=np.float64).reshape(6)
        ee_pos = tcp[:3].copy()
        ee_quat = rotvec_to_quat_wxyz(tcp[3:6])
        q = np.asarray(link_state.q, dtype=np.float64).reshape(6)
        qd = np.asarray(link_state.qd, dtype=np.float64).reshape(6)
        if line_frame is not None:
            ee_pos = line_frame.pos_to_line(ee_pos)
            ee_quat = line_frame.quat_to_line(ee_quat)
            jacobian = line_frame.jacobian_to_line(jacobian)
        twist = jacobian @ qd
        state_dict = {
            "time": float(time_s),
            "q": q,
            "qd": qd,
            "ee_pos": ee_pos,
            "ee_quat": ee_quat,
            "ee_lin_vel": np.asarray(twist[:3], dtype=np.float64),
            "ee_ang_vel": np.asarray(twist[3:6], dtype=np.float64),
            "jacobian": jacobian,
            "mass_matrix": mass_matrix,
            "target_x": float(target_x),
            "target_x_vel": float(target_x_vel),
            "target_x_accel": float(target_x_accel) if target_x_accel is not None else None,
            "transport_axis_index": int(transport_axis_index),
            "dt_s": float(dt_s) if dt_s is not None else None,
        }
        # Pendulum encoder, captured at the same read as q/qd. Added ONLY when the link state carries one, so
        # a run without an encoder gets a byte-identical dict. as_*_robot_state() whitelists keys: logging only.
        pendulum = getattr(link_state, "pendulum", None)
        if pendulum is not None:
            state_dict["pendulum_encoder"] = pendulum.trace_fields()
        return state_dict

    def build_robot_state(
        self,
        link_state: UR5eState,
        *,
        time_s: float,
        target_x: float,
        target_x_vel: float,
        dt_s: float | None = None,
        target_x_accel: float | None = None,
        transport_axis_index: int = 0,
        line_frame: Any = None,
    ) -> dict[str, np.ndarray | float | bool | None]:
        """Map RTDE telemetry into the controller_core RobotState contract."""
        return self.compose_robot_state(
            link_state,
            jacobian=self.get_jacobian(),
            mass_matrix=self.get_mass_matrix(),
            time_s=time_s,
            target_x=target_x,
            target_x_vel=target_x_vel,
            dt_s=dt_s,
            target_x_accel=target_x_accel,
            transport_axis_index=transport_axis_index,
            line_frame=line_frame,
        )

    def move_j(
        self,
        q_rad: np.ndarray,
        *,
        speed_rad_s: float = 0.5,
        acceleration_rad_s2: float = 0.5,
    ) -> None:
        """Blocking joint-space move via RTDE ``moveJ`` (position mode)."""
        if self._control is None:
            raise RTDEStateError("move_j() called before connect()")
        q = np.asarray(q_rad, dtype=np.float64).reshape(6)
        if not np.all(np.isfinite(q)):
            raise RTDEStateError("move_j() got non-finite joint targets")
        move_j = getattr(self._control, "moveJ", None)
        if move_j is None:
            raise RTDELinkError("Connected RTDE control interface has no moveJ() method")
        try:
            result = move_j(q.tolist(), float(speed_rad_s), float(acceleration_rad_s2))
        except Exception as exc:
            raise RTDEStateError(f"moveJ() failed: {exc}") from exc
        if result is False:
            raise RTDEStateError("moveJ() returned false")

    def _record_stopj_failure(self, why: str, stop_reason: str) -> None:
        self.stopj_failure = why if self.stopj_failure is None else f"{self.stopj_failure}; {why}"
        logger.error("safe_stop(%r): stopJ failed (%s); still calling servoStop/stopScript", stop_reason, why)

    def safe_stop(self, reason: str) -> None:
        if self._control is not None:
            for method_name in ("stopJ", "stopj", "servoStop", "stopScript"):
                method = getattr(self._control, method_name, None)
                if method is None:
                    continue
                try:
                    if method_name in ("stopJ", "stopj"):
                        result = method(STOPJ_DECEL_RAD_S2)
                        if result is False:
                            self._record_stopj_failure(f"{method_name} returned False", reason)
                    else:
                        method()
                except Exception as exc:
                    if method_name in ("stopJ", "stopj"):
                        self._record_stopj_failure(f"{method_name} raised {type(exc).__name__}: {exc}", reason)
        self.disconnect()

    def disconnect(self) -> None:
        self._pendulum_stop()
        for attr in ("_control", "_receive"):
            obj = getattr(self, attr)
            if obj is not None:
                disconnect_fn = getattr(obj, "disconnect", None)
                if disconnect_fn is not None:
                    try:
                        disconnect_fn()
                    except Exception:
                        pass
            setattr(self, attr, None)
