"""Real Goal 1 cart-pole loop: Goal1 cascade + plain OSC + ``directTorque()``.

Staged real-rig runner (stages in ``controller_core.cartpole.real_contracts.STAGES``):

* ``r0_receive``  RTDE receive-only + encoder logging. Control interface never opened.
* ``r1_shadow``   500 Hz loop computes cascade + OSC torque every cycle, SENDS NOTHING
                  (control interface never opened; J/M from local Pinocchio). Every guard
                  is evaluated in log-only mode (what WOULD have tripped is recorded).
* ``r2_damp`` / ``r3_catch`` / ``r3_flip_hold``  live torque. Require ``motion_opt_in``
                  (refused BEFORE any connection), pre-flight checks, armed encoder monitor
                  and the extra pendulum guards below.

The cycle skeleton is copied from
``hardware/direct_torque_transport.py::run_x_transport_direct_torque`` (that file is not
modified). Frames: sim world == UR base frame, so ``tcp_pose[0]`` IS the sim cart ``x``
provided the PolyScope TCP offset is zero -- verified in pre-flight.

Guards in motion stages (each a separate reason string, each trips the one-way ``EStopLatch``):
the three standard monitors (``ImpedanceSafetyMonitor``, ``CartesianMoveMonitor``, deadline,
stale-state, robot safety bits) built from the STAGE ENVELOPE in the YAML, plus
``pendulum_sensor:`` (encoder monitor), ``drive_travel``, ``pendulum_fell``,
``damp_pumping`` (r2 only), ``tip_floor`` and ``estimator_not_ready``. ``r3_catch`` ends
cleanly with ``catch_timeout`` if the pendulum never enters the capture band.
"""
from __future__ import annotations

import contextlib
import gc
import json
import math
import signal
import time
import traceback
from collections import deque
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import yaml

from controller_core.cartpole.real_contracts import (
    CONTRACT_VERSION,
    MOTION_STAGES,
    STAGES,
    CascadeOutput,
    PendulumCalibration,
)
from controller_core.dynamics_residual import joint_acceleration_residual, predict_joint_acceleration
from controller_core.model_dynamics import PinocchioUR5eDynamics
from controller_core.safety import ImpedanceSafetyConfig, ImpedanceSafetyMonitor, guard_profile_summary
from controller_core.line_frame import line_frame_from_section
from controller_core.workspace_volume import anchor_volume_from_points
from controller_core.x_axis_cartesian_impedance import (
    CartesianImpedanceConfig,
    XAxisCartesianImpedanceController,
)
from hardware.pendulum_sidecar import attach_pendulum_summary
from observability.run_logger import RunLogger

from .joint_accel_estimator import JointAccelEstimator
from .line_frame_start import line_frame_section_from_cfg, resolve_line_frame
from .latency import PhaseLatencyRecorder
from .link import RTDEStateError
from .startup import StartupClockError, resolve_startup_clock_params, wait_for_live_robot_clock_from_limits
from .local_dynamics import LocalMujocoDynamics, LocalPinocchioFastDynamics, normalize_dynamics_source
from .safety import (
    CartesianMoveLimits,
    CartesianMoveMonitor,
    DeadlineMonitor,
    EStopLatch,
    StaleStateMonitor,
    UR5eSafetyLimits,
    is_robot_safety_normal,
    rate_fields_from_section,
)
from .timing import TimingTracker, monotonic_ns
from .transport_common import impedance_safety_config_from_section
from .workspace_guard import point_model_from_config, preflight_workspace

#: Pre-flight thresholds (user-specified for the real rig).
POSE_TOL_RAD = 0.03
TCP_OFFSET_TOL_M = 0.005
HANGING_TOL_RAD = math.radians(15.0)
CATCH_MIN_PHI_UP_RAD = 0.6
ENCODER_PREFLIGHT_WINDOW_S = 0.5
ENCODER_PREFLIGHT_MIN_SAMPLES = 50
#: Re-read RTDE state after the (0.5 s) encoder preflight window; the arm must be at rest.
FRESH_QD_TOL_RADPS = 0.02
#: Longest run accepted (bounds trace memory: every cycle is buffered until exit).
MAX_DURATION_S = 120.0
DEFAULT_PAYLOAD_TOL_KG = 0.05
DEFAULT_OMEGA_TOL_FRAC = 0.05
FLIP_HOLD_NOT_ROBUST_MSG = (
    'r3_flip_hold refused: the params bundle does not have "flip_hold_validated_robust": true. '
    "The sim swing-up rides the 0.25 rad orientation guard with 1% margin and fails under realistic "
    "sensing latency; use a robust-validated bundle (e.g. config/real_pendulum_goal1_params_robust.json)."
)

_SAFETY_KEYS = frozenset(
    {
        "max_abs_y_drift_m",
        "max_abs_z_drift_m",
        "max_abs_orthogonal_drift_m",
        "max_orientation_error_rad",
        "max_joint_velocity_radps",
    }
)
#: guard_profile / workspace_volume come from controller.safety for every stage, never from an envelope.
_GUARD_KEYS = frozenset({"guard_profile", "workspace_volume"})
_MOVE_KEYS = frozenset(f.name for f in fields(CartesianMoveLimits)) - _GUARD_KEYS
_EXTRA_KEYS = frozenset(
    {
        "max_drive_travel_m",
        "fall_phi_rad",
        "min_tip_z_m",
        "catch_timeout_s",
        "damp_energy_ratio",
        "damp_energy_window_s",
        "damp_energy_floor_j",
    }
)


def _wrap_pi(a: float) -> float:
    return float((a + math.pi) % (2.0 * math.pi) - math.pi)


#: Max TCP-vs-FK rotation mismatch before the translation-only TCP correction is refused.
TCP_ROTATION_TOL_RAD = math.radians(2.0)


def rotvec_to_matrix(rotvec) -> np.ndarray:
    """UR axis-angle (Rodrigues) -> 3x3 rotation matrix."""
    rv = np.asarray(rotvec, dtype=np.float64).reshape(3)
    th = float(np.linalg.norm(rv))
    if th < 1e-12:
        return np.eye(3)
    k = rv / th
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(th) * kx + (1.0 - math.cos(th)) * (kx @ kx)


def _offset_vec(offset) -> np.ndarray:
    v = np.zeros(3) if offset is None else np.asarray(offset, dtype=np.float64).reshape(-1)
    if v.shape != (3,) or not np.all(np.isfinite(v)):
        raise ValueError(f"tcp_offset_in_flange_m must be 3 finite numbers; got {offset!r}")
    return v


def tcp_pose_to_flange_pose(tcp_pose6, offset_in_flange_m3) -> np.ndarray:
    """PolyScope TCP pose -> flange pose: ``p_flange = p_tcp - R(rotvec) @ offset``.

    ``offset_in_flange_m3`` is the TCP position expressed in the flange frame. The offset is
    translation-only, so the rotation (axis-angle) is returned unchanged.
    """
    pose = np.asarray(tcp_pose6, dtype=np.float64).reshape(6).copy()
    pose[:3] = pose[:3] - rotvec_to_matrix(pose[3:]) @ _offset_vec(offset_in_flange_m3)
    return pose


def _flange_state(state, offset):
    """Return ``state`` with ``tcp_pose`` replaced by the flange pose. A zero offset returns the
    same object (byte-identical legacy behavior)."""
    off = _offset_vec(offset)
    if not np.any(off):
        return state
    return replace(state, tcp_pose=tcp_pose_to_flange_pose(state.tcp_pose, off))


def _np_default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serializable: {type(obj).__name__}")


# ----------------------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class StageEnvelope:
    """Guard thresholds for one stage, built from the YAML ``envelopes:`` section."""

    safety_cfg: ImpedanceSafetyConfig
    move_limits: CartesianMoveLimits
    max_drive_travel_m: Optional[float] = None
    fall_phi_rad: float = 0.7
    min_tip_z_m: Optional[float] = None
    catch_timeout_s: Optional[float] = None
    damp_energy_ratio: float = 1.3
    damp_energy_window_s: float = 0.6
    damp_energy_floor_j: float = 1.0e-3
    raw: dict = field(default_factory=dict)


@dataclass(frozen=True)
class PendulumOscConfig:
    impedance_cfg: CartesianImpedanceConfig
    controller_safety_raw: dict
    frequency_hz: float
    dynamics_source: str
    friction_comp: bool
    coriolis_feedforward: bool
    robot_ip: Optional[str]
    arm_q: np.ndarray
    asset: Optional[str]
    params_json: Optional[str]
    rod_length_m: float
    #: Legacy key (world-z hinge offset). No longer used for geometry: the workspace points and
    #: tip_floor come from FK + controller_core.workspace_points.PendulumGeometry (pendulum: keys).
    hinge_offset_z_m: float
    expected_payload_kg: Optional[float]
    envelopes_raw: dict
    raw: dict
    payload_tolerance_kg: float = DEFAULT_PAYLOAD_TOL_KG
    omega_tolerance_frac: float = DEFAULT_OMEGA_TOL_FRAC
    dynamics_source_requested: str = "auto"
    tcp_offset_in_flange_m: tuple = (0.0, 0.0, 0.0)

    def envelope_for(self, stage: str) -> StageEnvelope:
        return build_stage_envelope(self.controller_safety_raw, self.envelopes_raw.get(stage) or {})


def build_stage_envelope(controller_safety_raw: dict, env_raw: dict) -> StageEnvelope:
    unknown = set(env_raw) - _SAFETY_KEYS - _MOVE_KEYS - _EXTRA_KEYS
    if unknown:
        raise ValueError(f"unknown envelope keys {sorted(unknown)}")
    merged_safety = dict(controller_safety_raw or {})
    merged_safety.update({k: v for k, v in env_raw.items() if k in _SAFETY_KEYS})
    safety_cfg = impedance_safety_config_from_section(merged_safety)
    limits = CartesianMoveLimits.from_impedance_safety_config(safety_cfg)
    limits = replace(limits, **rate_fields_from_section(controller_safety_raw))
    move_over = {k: v for k, v in env_raw.items() if k in _MOVE_KEYS}
    typed: dict[str, Any] = {}
    for k, v in move_over.items():
        cur = getattr(limits, k)
        if isinstance(cur, str):
            typed[k] = str(v)
            continue
        typed[k] = bool(v) if isinstance(cur, bool) else (int(v) if isinstance(cur, int) else float(v))
    if typed:
        limits = replace(limits, **typed)
    kw: dict[str, Any] = {}
    for k in _EXTRA_KEYS:
        if k in env_raw and env_raw[k] is not None:
            kw[k] = float(env_raw[k])
    return StageEnvelope(safety_cfg=safety_cfg, move_limits=limits, raw=dict(env_raw), **kw)


def resolve_dynamics_source(requested: str) -> str:
    """``auto`` -> ``local_pinocchio`` if pinocchio imports, else ``local`` (MuJoCo-backed)."""
    req = str(requested).strip().lower()
    if req != "auto":
        return normalize_dynamics_source(req)
    try:
        import pinocchio  # noqa: F401
    except Exception:  # noqa: BLE001 - ImportError or a broken install
        return "local"
    return "local_pinocchio"


def load_pendulum_osc_config(config_path: Path, stage: Optional[str] = None) -> PendulumOscConfig:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    ctrl = cfg.get("controller", {}) or {}
    hw = cfg.get("hardware", {}) or {}
    pend = cfg.get("pendulum", {}) or {}
    arm_q = np.asarray(pend.get("arm_q", []), dtype=np.float64).reshape(-1)
    if arm_q.shape[0] != 6:
        raise ValueError("config pendulum.arm_q must have 6 entries")
    frequency_hz = float(hw.get("rtde_frequency_hz", 500.0))
    if abs(frequency_hz - 500.0) > 1.0:
        raise ValueError(f"direct_torque loop expects ~500 Hz; config requested {frequency_hz}")
    payload = pend.get("expected_payload_kg")
    requested = str(hw.get("dynamics_source", "auto")).strip().lower()
    if requested == "rtde" and (stage is None or stage in MOTION_STAGES):
        raise ValueError(
            "hardware.dynamics_source=rtde is not supported by the pendulum loop in a motion stage "
            "(no RTDE J/M path here); use local, local_pinocchio or auto"
        )
    return PendulumOscConfig(
        impedance_cfg=CartesianImpedanceConfig.from_controller_yaml_section(ctrl),
        controller_safety_raw=dict(ctrl.get("safety", {}) or {}),
        frequency_hz=frequency_hz,
        dynamics_source=resolve_dynamics_source(requested),
        friction_comp=bool(hw.get("friction_comp", True)),
        coriolis_feedforward=bool(hw.get("coriolis_feedforward", False)),
        robot_ip=hw.get("robot_ip"),
        arm_q=arm_q,
        asset=pend.get("asset"),
        params_json=pend.get("params_json"),
        rod_length_m=float(pend.get("rod_length_m", 0.12)),
        hinge_offset_z_m=float(pend.get("hinge_offset_z_m", 0.0)),
        expected_payload_kg=None if payload is None else float(payload),
        envelopes_raw=dict(cfg.get("envelopes", {}) or {}),
        raw=cfg,
        payload_tolerance_kg=float(pend.get("payload_tolerance_kg", DEFAULT_PAYLOAD_TOL_KG)),
        omega_tolerance_frac=float(pend.get("omega_tolerance_frac", DEFAULT_OMEGA_TOL_FRAC)),
        dynamics_source_requested=requested,
        tcp_offset_in_flange_m=tuple(float(v) for v in _offset_vec(hw.get("tcp_offset_in_flange_m"))),
    )


# ----------------------------------------------------------------------------------------
# Params bundle -> cascade factory / estimator (lazy imports of the parallel WPs)
# ----------------------------------------------------------------------------------------
STAGE_CASCADE_MODE = {
    "r1_shadow": "flip_hold",
    "r2_damp": "damp",
    "r3_catch": "catch_only",
    "r3_flip_hold": "flip_hold",
}


def _numeric(d: dict) -> dict:
    """Drop non-numeric annotation keys (e.g. 'provenance') from a bundle section."""
    return {k: v for k, v in d.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}


def load_params_bundle(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def cascade_factory_from_params(
    params: dict, calibration: PendulumCalibration, dt: float = 1.0 / 500.0
) -> Callable[[str], Any]:
    """Return ``factory(mode) -> Goal1Cascade`` (imported lazily; WP-B module).

    An optional ``predictor`` block (encoder-latency predictor, see
    ``controller_core.cartpole.goal1_cascade.delay_predictor_config_from_block``) is
    validated HERE, eagerly, so a bundle that enables it with missing / non-finite
    constants refuses before any connection (CLI ``--dry-run`` included)."""
    if abs(float(params["hanging_angle_sim"]) - float(calibration.hanging_angle_sim)) > 1e-6:
        raise ValueError("params bundle hanging_angle_sim != calibration.hanging_angle_sim")
    if abs(float(params["inverted_angle_sim"]) - float(calibration.inverted_angle_sim)) > 1e-6:
        raise ValueError("params bundle inverted_angle_sim != calibration.inverted_angle_sim")
    predictor_block = params.get("predictor")
    if predictor_block is not None:
        from controller_core.cartpole.goal1_cascade import delay_predictor_config_from_block

        pcfg = delay_predictor_config_from_block(predictor_block)
        if pcfg is not None and abs(pcfg.hanging_angle - float(calibration.hanging_angle_sim)) > 1e-6:
            raise ValueError("params bundle predictor.hanging_angle != calibration.hanging_angle_sim")

    def factory(mode: str):
        from controller_core.cartpole.goal1_cascade import Goal1Cascade

        c, lqr, sw = params["constants"], params["lqr"], params["switch"]
        return Goal1Cascade(
            hanging_angle=calibration.hanging_angle_sim,
            inverted_angle=calibration.inverted_angle_sim,
            omega=c["omega"],
            i_pivot=c["i_pivot"],
            mgr=c["mgr"],
            e_top=c["e_top"],
            swingup=_numeric(params["swingup"]),
            K=lqr["K"],
            lqr_a_max=lqr["a_max"],
            v_max=lqr["v_max"],
            s_switch=sw["s_switch"],
            phi_switch_max_rad=sw["phi_switch_max_rad"],
            dt=dt,
            mode=mode,
            damp=None if params.get("damp") is None else _numeric(params["damp"]),
            **({} if predictor_block is None else {"predictor": predictor_block}),
        )

    return factory


def predictor_block_enabled(params_bundle: Optional[dict]) -> bool:
    """True when the bundle carries ``predictor: {"enabled": true, ...}``."""
    if not params_bundle:
        return False
    block = params_bundle.get("predictor")
    return isinstance(block, dict) and block.get("enabled") is True


def estimator_from_params(params: dict):
    from controller_core.cartpole.velocity_estimators import CausalLSSlope

    est = params.get("estimator", {}) or {}
    return CausalLSSlope(n=int(est.get("n", 8)), order=int(est.get("order", 1)))


# ----------------------------------------------------------------------------------------
# Result + pre-flight
# ----------------------------------------------------------------------------------------
@dataclass
class PendulumOscResult:
    ok: bool
    reason: str
    summary: dict[str, Any]
    trace_path: Optional[Path]
    output_dir: Optional[Path]
    stage: str


def _default_fk_fn() -> Callable[[np.ndarray], np.ndarray]:
    from .local_dynamics import LocalMujocoDynamics

    dyn = LocalMujocoDynamics()

    def fk(q):
        return np.asarray(dyn.fk_and_jacobian(q)[0], dtype=np.float64)

    def rotation(q):  # flange rotation matrix; enables the TCP-vs-FK rotation pre-flight check
        quat = np.asarray(dyn.fk_and_jacobian(q)[1], dtype=np.float64)
        w, x, y, z = quat
        return np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ])

    fk.rotation = rotation
    return fk


def _check(name: str, ok: bool, detail: str, **extra: Any) -> dict:
    return {"name": name, "ok": bool(ok), "detail": detail, **extra}


class _EncoderFeed:
    """Drains new encoder samples in order, feeds the estimator, buffers the log."""

    def __init__(self, sensor, estimator, calibration, rows: list[dict]) -> None:
        self.sensor = sensor
        self.estimator = estimator
        self.calibration = calibration
        self.rows = rows
        self.last_seq: Optional[int] = None
        self.last_counts: Optional[float] = None
        self.last_rate_counts: Optional[float] = None
        self.last_t_ard_us: Optional[int] = None
        self.n_clock_stalls = 0
        self.n_new_total = 0
        # Every good sample drained by the LAST poll(), in order. The encoder (1 kHz) is faster than the
        # loop (500 Hz), so a poll can drain several samples; the sensor monitor must see ALL of them,
        # not just `latest`, or a one-sample spike inside a batch is fed to the estimator unseen.
        self.last_new: list = []

    def record_new(self, sensor_monitor, now_ns: int, stats: dict, latest, *, age_from_rx: bool = False):
        """Vet every sample the last poll() drained, then keep the once-per-cycle ``record(latest)``.

        Returns the first trip reason, else None. `age_from_rx` (backlog discard): content checks only,
        no once-per-cycle record(latest) (sample age of queued-up samples is meaningless there).
        """
        first = None
        check_only = getattr(sensor_monitor, "check_sample", None)
        if check_only is not None:
            # Content checks (jump / clock / fault burst) on EVERY drained sample, oldest first.
            for s in self.last_new:
                r = check_only(s, now_ns, stats)
                if r is not None and first is None:
                    first = r
        if not age_from_rx:
            # Exactly the pre-fix once-per-cycle record(latest): staleness / startup grace / age and the
            # soft-age consecutive counter are properties of the NEWEST sample and keep their meaning.
            newest = latest
            if self.last_new and (latest is None or latest.seq < self.last_new[-1].seq):
                # latest() was read BEFORE drain(), so the drain can be newer: never show the monitor a
                # sample older than one it has already seen (that reads as a clock reset).
                newest = self.last_new[-1]
            r = sensor_monitor.record(newest, now_ns, stats)
            if r is not None and first is None:
                first = r
        return first

    def discard_backlog(self, sensor_monitor, stats: dict):
        """Consume everything queued since the last poll (e.g. across the start-up clock wait).

        Samples are processed in order (estimator ends consistent with the NEWEST sample, nothing stale is
        served as current) and content-checked by the monitor, so no spike hides in the backlog. Call BEFORE the loop deadline is set so the drain cost cannot become a deadline overrun.
        Returns the monitor's first trip reason, if any.
        """
        latest, _ = self.poll()
        return self.record_new(sensor_monitor, monotonic_ns(), stats, latest, age_from_rx=True)

    def poll(self):
        """Return (latest_sample, n_new_this_poll)."""
        latest = self.sensor.latest()
        drain = getattr(self.sensor, "drain", None)
        if drain is not None:
            new = list(drain())
        else:
            new = [latest] if (latest is not None and latest.seq != self.last_seq) else []
        self.last_new = [s for s in new if getattr(s, "ok", True)]
        for s in new:
            if not getattr(s, "ok", True):
                continue
            self.last_seq = s.seq
            self.last_counts = float(s.counts_unwrapped)
            if self.estimator is not None:
                if self.last_t_ard_us is not None and s.t_ard_us <= self.last_t_ard_us:
                    # NEW seq but the Arduino clock did not advance (reset / stuck): the window is
                    # not a time series any more. Never keep serving the last rate.
                    self.n_clock_stalls += 1
                    self.estimator.reset()
                    rate = None
                else:
                    rate = self.estimator.update(s.t_ard_us * 1e-6, s.counts_unwrapped)
                # None must propagate (estimator_not_ready trip), not leave a stale rate behind.
                self.last_rate_counts = None if rate is None else float(rate)
            self.last_t_ard_us = s.t_ard_us
            self.rows.append(
                {
                    "seq": s.seq,
                    "t_ard_us": s.t_ard_us,
                    "t_rx_ns": s.t_rx_ns,
                    "pos14": s.pos14,
                    "counts_unwrapped": s.counts_unwrapped,
                }
            )
        self.n_new_total += len(new)
        if latest is not None and (self.last_counts is None):
            self.last_counts = float(latest.counts_unwrapped)
        return latest, len(new)

    def theta_thetadot(self):
        if self.calibration is None or self.last_counts is None:
            return None, None
        theta = self.calibration.theta_sim(self.last_counts)
        thetadot = (
            None
            if self.last_rate_counts is None
            else self.calibration.thetadot_sim(self.last_rate_counts)
        )
        return float(theta), None if thetadot is None else float(thetadot)


def pose_checks(state, config: PendulumOscConfig, fk_fn: Callable[[np.ndarray], np.ndarray], suffix: str = "") -> list[dict]:
    """Pose-vs-``arm_q`` and PolyScope-TCP-offset checks on one RTDE state snapshot."""
    checks: list[dict] = []
    dq = float(np.max(np.abs(np.asarray(state.q) - config.arm_q)))
    checks.append(
        _check("pose" + suffix, dq <= POSE_TOL_RAD, f"max|q-arm_q|={dq:.4f} rad (tol {POSE_TOL_RAD})", max_dq_rad=dq)
    )
    flange = np.asarray(fk_fn(np.asarray(state.q, dtype=np.float64)), dtype=np.float64).reshape(3)
    off = float(np.linalg.norm(np.asarray(state.tcp_pose[:3]) - flange))
    ok = off <= TCP_OFFSET_TOL_M
    r_tcp = rotvec_to_matrix(state.tcp_pose[3:6])
    cfg_off = _offset_vec(getattr(config, "tcp_offset_in_flange_m", None))
    detail = (
        f"|flange_pose[:3]-FK_flange(q)|={off * 1e3:.2f} mm (tol {TCP_OFFSET_TOL_M * 1e3:.0f} mm; "
        f"configured tcp_offset_in_flange_m={cfg_off.tolist()})"
    )
    extra: dict[str, Any] = {"offset_m": off}
    if not ok:
        # raw RTDE TCP position = corrected + R @ configured offset; implied offset in the flange frame
        p_tcp_raw = np.asarray(state.tcp_pose[:3], dtype=np.float64) + r_tcp @ cfg_off
        implied = r_tcp.T @ (p_tcp_raw - flange)
        extra["implied_tcp_offset_in_flange_m"] = implied.tolist()
        detail += (
            f"; implied TCP offset in the flange frame = [{implied[0]:.4f}, {implied[1]:.4f}, {implied[2]:.4f}] m "
            "-- set hardware.tcp_offset_in_flange_m (or --tcp-offset-in-flange-m) to it, or set the PolyScope "
            "TCP to the FLANGE (zero offset)"
        )
    checks.append(_check("tcp_offset_zero" + suffix, ok, detail, **extra))
    rot_fn = getattr(fk_fn, "rotation", None)
    if rot_fn is not None:
        r_fk = np.asarray(rot_fn(np.asarray(state.q, dtype=np.float64)), dtype=np.float64).reshape(3, 3)
        cosang = float(np.clip((np.trace(r_tcp.T @ r_fk) - 1.0) / 2.0, -1.0, 1.0))
        ang = math.acos(cosang)
        checks.append(
            _check(
                "tcp_rotation_matches_fk" + suffix,
                ang <= TCP_ROTATION_TOL_RAD,
                f"TCP-vs-FK rotation differs by {math.degrees(ang):.2f} deg (tol {math.degrees(TCP_ROTATION_TOL_RAD):.0f}); "
                "a rotational TCP offset invalidates the translation-only correction",
                rotation_diff_rad=ang,
            )
        )
    return checks


def payload_check(
    link,
    *,
    is_motion: bool,
    expected_payload_kg: Optional[float],
    tolerance_kg: float,
    unverifiable_ok: bool,
) -> dict:
    """Compare the robot's configured payload mass with the expected rig payload.

    Motion stages: FAIL on mismatch, on a read error, and when no ``getPayload()`` is exposed
    (unless ``unverifiable_ok``, which is logged loudly). r0/r1: log only (always ok).
    """
    info: dict[str, Any] = {"expected_payload_kg": expected_payload_kg, "tolerance_kg": tolerance_kg}
    values: dict[str, Any] = {}
    for iface_name in ("_receive", "_control"):
        iface = getattr(link, iface_name, None)
        for name in ("getPayload", "getPayloadCog"):
            fn = getattr(iface, name, None)
            if fn is None or name in values:
                continue
            try:
                values[name] = fn()
            except Exception as exc:  # noqa: BLE001
                values[name] = f"error: {exc!r}"
    info.update(values)
    if not is_motion:
        return _check("payload_logged", True, "logged only (not a motion stage)", **info)
    raw = values.get("getPayload")
    if raw is None:
        if unverifiable_ok:
            msg = "robot payload NOT readable (no getPayload()); proceeding ONLY because --payload-unverifiable-ok"
            print(f"[pendulum_osc] WARNING: {msg}", flush=True)
            return _check("payload", True, msg, unverifiable=True, **info)
        return _check(
            "payload", False,
            "robot payload not readable (no getPayload() exposed); verify it by hand, then pass --payload-unverifiable-ok",
            unverifiable=True, **info,
        )
    try:
        measured = float(raw)
    except (TypeError, ValueError):
        return _check("payload", False, f"getPayload() returned {raw!r}", **info)
    ok = expected_payload_kg is not None and abs(measured - expected_payload_kg) <= tolerance_kg
    return _check(
        "payload", ok,
        f"robot payload {measured:.3f} kg vs expected {expected_payload_kg} kg (tol {tolerance_kg} kg)",
        measured_payload_kg=measured, **info,
    )


def run_preflight(
    *,
    stage: str,
    state0,
    link,
    config: PendulumOscConfig,
    feed: _EncoderFeed,
    sensor_monitor,
    sensor,
    fk_fn: Callable[[np.ndarray], np.ndarray],
    calibration: Optional[PendulumCalibration],
    encoder_window_s: float = ENCODER_PREFLIGHT_WINDOW_S,
    expected_payload_kg: Optional[float] = None,
    payload_unverifiable_ok: bool = False,
) -> dict:
    checks: list[dict] = pose_checks(state0, config, fk_fn)

    t_end = time.monotonic() + float(encoder_window_s)
    n0 = feed.n_new_total
    reason = None
    while time.monotonic() < t_end:
        latest, _ = feed.poll()
        r = feed.record_new(sensor_monitor, monotonic_ns(), sensor.stats(), latest)
        if r is not None:
            reason = r
            break
        time.sleep(0.001)
    n_samples = feed.n_new_total - n0
    last = getattr(sensor_monitor, "last_reason", None)
    enc_ok = reason is None and last is None and n_samples >= ENCODER_PREFLIGHT_MIN_SAMPLES
    checks.append(
        _check(
            "encoder_clean",
            enc_ok,
            f"{n_samples} samples in {encoder_window_s:.2f} s, monitor reason={reason or last}",
            n_samples=n_samples,
        )
    )

    checks.append(
        _check(
            "robot_safety_status",
            is_robot_safety_normal(state0.safety_status),
            f"safety_status={state0.safety_status}",
        )
    )

    theta, _ = feed.theta_thetadot()
    if calibration is None or theta is None:
        checks.append(_check("pendulum_start_angle", True, "skipped (no calibration / no sample)", skipped=True))
    else:
        phi_sw = _wrap_pi(theta - calibration.hanging_angle_sim)
        phi_up = _wrap_pi(theta - calibration.inverted_angle_sim)
        if stage == "r3_catch":
            ok = abs(phi_up) > CATCH_MIN_PHI_UP_RAD
            detail = f"|phi_up|={abs(phi_up):.3f} rad must be > {CATCH_MIN_PHI_UP_RAD} (pendulum not yet presented)"
        else:
            ok = abs(phi_sw) <= HANGING_TOL_RAD
            detail = f"|phi_sw|={math.degrees(abs(phi_sw)):.1f} deg must be <= 15 (hanging at rest)"
        checks.append(_check("pendulum_start_angle", ok, detail, phi_sw=phi_sw, phi_up=phi_up))

    checks.append(
        payload_check(
            link,
            is_motion=stage in MOTION_STAGES,
            expected_payload_kg=expected_payload_kg,
            tolerance_kg=config.payload_tolerance_kg,
            unverifiable_ok=payload_unverifiable_ok,
        )
    )

    return {"ok": all(c["ok"] for c in checks), "checks": checks}


def check_motion_prerequisites(
    stage: str,
    config: PendulumOscConfig,
    *,
    calibration: Optional[PendulumCalibration],
    params_bundle: Optional[dict],
    expected_payload_kg: Optional[float],
) -> Optional[float]:
    """Refusals that need no connection. Returns the effective expected payload (kg).

    Used by the loop AND by the CLI ``--dry-run`` so a dry run fails exactly where a real run would.
    """
    if stage not in MOTION_STAGES:
        return expected_payload_kg if expected_payload_kg is not None else config.expected_payload_kg
    payload = expected_payload_kg if expected_payload_kg is not None else config.expected_payload_kg
    if payload is None:
        raise ValueError(
            "motion stages require the expected rig payload: set pendulum.expected_payload_kg in the YAML "
            "or pass --expected-payload-kg (weigh the tool-changer + rod)"
        )
    if calibration is None or calibration.omega_measured_radps is None:
        raise ValueError(
            "motion stages require calibration.omega_measured_radps (free-swing omega from "
            "tools/pendulum_calibrate.py); it is not set"
        )
    if params_bundle is None:
        raise ValueError("motion stages require the params bundle (model omega, validation flags)")
    omega_model = float(params_bundle["constants"]["omega"])
    omega_meas = float(calibration.omega_measured_radps)
    rel = abs(omega_meas - omega_model) / omega_model
    print(
        f"[pendulum_osc] model-vs-real omega gate: measured {omega_meas:.4f} rad/s vs bundle "
        f"{omega_model:.4f} rad/s (rel diff {rel:.3%}, tol {config.omega_tolerance_frac:.1%})",
        flush=True,
    )
    if rel > config.omega_tolerance_frac:
        raise ValueError(
            f"model-vs-real gate: measured omega {omega_meas:.4f} rad/s differs from the bundle's "
            f"{omega_model:.4f} rad/s by {rel:.1%} > {config.omega_tolerance_frac:.1%}; the bundle's physics "
            "does not describe this rod -- re-derive the bundle"
        )
    if stage == "r3_flip_hold" and params_bundle.get("flip_hold_validated_robust") is not True:
        raise ValueError(FLIP_HOLD_NOT_ROBUST_MSG)
    safety_cfg = config.envelope_for(stage).safety_cfg
    # Volume present + closed (workspace profile), and every body/tool ball at pendulum.arm_q
    # (pendulum: full sweep ball, the angle is unknown before connecting) inside it.
    preflight_workspace(
        entry_point=f"pendulum stage {stage!r}",
        cfg=config.raw,
        guard_profile=safety_cfg.guard_profile,
        workspace_volume=safety_cfg.workspace_volume,
        start_q=config.arm_q,
        start_label="pendulum.arm_q (pendulum: full sweep ball)",
    )
    return payload


@contextlib.contextmanager
def termination_signal_handlers():
    """SIGTERM/SIGHUP raise :class:`TerminationSignal` once so the loop's ``finally`` runs
    (zero torque, stop, sensor close). Previous handlers are restored on exit. Main thread only."""
    fired = {"n": 0}

    def handler(signum, frame):  # noqa: ARG001
        fired["n"] += 1
        if fired["n"] == 1:  # idempotent: a repeat must not interrupt the cleanup itself
            raise TerminationSignal(signal.Signals(signum).name)

    previous = {}
    for sig in (signal.SIGTERM, signal.SIGHUP):
        previous[sig] = signal.signal(sig, handler)
    try:
        yield
    finally:
        for sig, prev in previous.items():
            signal.signal(sig, prev)


class TerminationSignal(Exception):
    """Raised from the SIGTERM/SIGHUP handler."""


# ----------------------------------------------------------------------------------------
# Main loop
# ----------------------------------------------------------------------------------------
def build_dynamics(source: str):
    """J/M(/C) provider. ``local`` = MuJoCo-backed (supports Coriolis via qfrc_bias differencing),
    ``local_pinocchio`` = Pinocchio-backed (needs ``pinocchio``; ImportError propagates)."""
    if source == "local":
        return LocalMujocoDynamics()
    if source == "local_pinocchio":
        return LocalPinocchioFastDynamics()
    raise ValueError(f"no local dynamics provider for dynamics_source={source!r}")


_build_dynamics = build_dynamics  # back-compat name


def construct_run_objects(stage: str, config: PendulumOscConfig, *, cascade_factory=None, estimator=None) -> dict:
    """Build every object a real run would build (dynamics, FK, controller, cascade, encoder monitor,
    stage monitors) WITHOUT connecting to anything. ``--dry-run`` calls this so it fails where a run would."""
    from .pendulum_encoder import PendulumSensorLimits, PendulumSensorMonitor

    is_motion = stage in MOTION_STAGES
    envelope = config.envelope_for(stage)
    objs: dict[str, Any] = {
        "sensor_monitor": PendulumSensorMonitor(PendulumSensorLimits(), armed=is_motion),
        "fk_fn": _default_fk_fn(),
        "safety": ImpedanceSafetyMonitor(envelope.safety_cfg),
        "move_monitor": CartesianMoveMonitor(envelope.move_limits),
        "workspace_points": point_model_from_config(config.raw),
    }
    if stage != "r0_receive":
        objs["dynamics"] = build_dynamics(config.dynamics_source)
        objs["controller"] = XAxisCartesianImpedanceController(config.impedance_cfg)
        if cascade_factory is not None:
            objs["cascade"] = cascade_factory(STAGE_CASCADE_MODE[stage])
        objs["estimator"] = estimator
    return objs


def _percentiles(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "p50": None, "p99": None, "max": None}
    a = np.asarray(values, dtype=np.float64)
    return {"n": int(a.size), "p50": float(np.percentile(a, 50)), "p99": float(np.percentile(a, 99)),
            "max": float(a.max())}


def run_pendulum_osc(
    link,
    sensor,
    *,
    stage: str,
    config_path: Path,
    calibration: Optional[PendulumCalibration] = None,
    cascade_factory: Optional[Callable[[str], Any]] = None,
    estimator=None,
    duration_s: float,
    output_dir: Optional[Path] = None,
    motion_opt_in: bool = False,
    sensor_monitor=None,
    dynamics=None,
    fk_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    enable_residual_observer: bool = True,
    encoder_window_s: float = ENCODER_PREFLIGHT_WINDOW_S,
    params_path: Optional[Path] = None,
    record_latency: bool = True,
    params_bundle: Optional[dict] = None,
    expected_payload_kg: Optional[float] = None,
    payload_unverifiable_ok: bool = False,
    tcp_offset_in_flange_m=None,
    line_transform_provider: Optional[Callable[[np.ndarray, float], Any]] = None,
) -> PendulumOscResult:
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}; got {stage!r}")
    is_motion = stage in MOTION_STAGES
    if is_motion and not motion_opt_in:
        raise ValueError(f"stage {stage!r} sends live torque: motion_opt_in must be True")
    duration_s = float(duration_s)
    if duration_s <= 0.0:
        raise ValueError("duration_s must be positive")
    if duration_s > MAX_DURATION_S:
        raise ValueError(f"duration_s {duration_s} > {MAX_DURATION_S} s cap (trace memory is bounded by it)")
    config = load_pendulum_osc_config(Path(config_path), stage=stage)
    if tcp_offset_in_flange_m is not None:  # CLI override of hardware.tcp_offset_in_flange_m
        config = replace(config, tcp_offset_in_flange_m=tuple(float(v) for v in _offset_vec(tcp_offset_in_flange_m)))
    tcp_offset = _offset_vec(config.tcp_offset_in_flange_m)
    envelope = config.envelope_for(stage)
    # Line frame (controller.line_frame, default off): validated before any connection; the heading is
    # derived from the measured start q below. transport_axis 0 then means LINE X.
    line_frame_section = line_frame_section_from_cfg(config.raw)
    _, _lf_probe_record = line_frame_from_section(line_frame_section, (0.0, 1.0, 0.0), (1.0, 0.0))  # raises on a bad section
    line_frame = None
    line_transform = None
    line_frame_record = line_frame_from_section(None)[1]
    lf_kw: dict[str, Any] = {}
    payload_expected = check_motion_prerequisites(
        stage, config, calibration=calibration, params_bundle=params_bundle,
        expected_payload_kg=expected_payload_kg,
    )
    needs_control_law = stage != "r0_receive"
    if needs_control_law and (calibration is None or cascade_factory is None or estimator is None):
        raise ValueError(f"stage {stage!r} requires calibration, cascade_factory and estimator")
    if stage == "r1_shadow" and config.dynamics_source == "rtde":
        raise ValueError("r1_shadow cannot use dynamics_source=rtde (no control interface); use local_pinocchio")
    if is_motion and getattr(sensor_monitor, "armed", True) is False:
        raise ValueError("motion stages require an ARMED pendulum sensor monitor")
    if config.coriolis_feedforward and config.dynamics_source not in ("local", "local_pinocchio"):
        raise ValueError("coriolis_feedforward requires a local dynamics source")
    print(
        f"[pendulum_osc] dynamics_source requested={config.dynamics_source_requested!r} -> "
        f"{config.dynamics_source!r} (coriolis_feedforward={config.coriolis_feedforward}; both local "
        "providers implement Coriolis, so it is not forced off)",
        flush=True,
    )

    if sensor_monitor is None:
        from .pendulum_encoder import PendulumSensorLimits, PendulumSensorMonitor  # lazy: WP-A

        sensor_monitor = PendulumSensorMonitor(PendulumSensorLimits(), armed=is_motion)
    if fk_fn is None:
        fk_fn = _default_fk_fn()

    dt_s = 1.0 / config.frequency_hz
    controller = None
    local_dynamics = dynamics
    cascade = None
    if needs_control_law:
        controller = XAxisCartesianImpedanceController(config.impedance_cfg)
        if local_dynamics is None:
            local_dynamics = build_dynamics(config.dynamics_source)
        cascade = cascade_factory(STAGE_CASCADE_MODE[stage])
        if predictor_block_enabled(params_bundle):
            # Refuse (before connecting) a bundle that enables the latency predictor with missing /
            # non-finite constants, or a cascade that silently dropped it.
            from controller_core.cartpole.goal1_cascade import delay_predictor_config_from_block

            delay_predictor_config_from_block(params_bundle["predictor"])
            if not getattr(cascade, "predictor_enabled", False):
                raise ValueError("params bundle enables the encoder-latency predictor but the cascade "
                                 "built by cascade_factory has none")
    # None (no predictor / FakeCascade) -> the cascade call, the guards and the trace are unchanged.
    pred_mode = None if cascade is None else getattr(cascade, "predictor_latency_mode", None)
    pred_latencies_s: list[float] = []

    residual_dynamics = residual_est = None
    if is_motion and enable_residual_observer:
        try:
            residual_dynamics = PinocchioUR5eDynamics()
            residual_est = JointAccelEstimator(gap_cycles=1, lowpass_alpha=1.0)
        except Exception as exc:  # noqa: BLE001 - diagnostic only
            print(f"[pendulum_osc] WARNING: residual observer disabled ({exc!r})", flush=True)
            residual_dynamics = residual_est = None

    # ---- line frame: identify the cart->pole transform BEFORE any connection --------------------------
    # k = Re(c_ref,eff / c_L,eff): c_ref = base-X coupling at the pose the LAW WAS FITTED AT (the params
    # bundle's arm_q), c_L = line X at the start pose. Run offline in the sim at pendulum.arm_q (which must
    # match the bundle's arm_q); after connecting, the measured q is pose-checked against that same arm_q
    # (POSE_TOL_RAD) and the measured line heading against the identified one, so the identified k belongs to
    # the pose the run actually starts at. Nothing here connects to anything. r0_receive needs no k.
    identified_heading_rad: Optional[float] = None
    if _lf_probe_record["enabled"] and needs_control_law:
        bundle_q = None if params_bundle is None else params_bundle.get("arm_q")
        if bundle_q is None:
            raise ValueError("line frame needs the params bundle's arm_q (the pose the law was fitted at); "
                             "refusing before any connection")
        bundle_q = np.asarray(bundle_q, dtype=np.float64).reshape(-1)
        if bundle_q.shape[0] != 6 or float(np.max(np.abs(bundle_q - config.arm_q))) > POSE_TOL_RAD:
            raise ValueError(
                f"line frame: config pendulum.arm_q differs from the params bundle's arm_q by "
                f"{float(np.max(np.abs(bundle_q - config.arm_q))):.4f} rad (> {POSE_TOL_RAD}); the law was fitted "
                "at the bundle pose; refusing before any connection")
        if line_transform_provider is None:
            def line_transform_provider(q, heading_rad, _cfg=Path(config_path), _bq=bundle_q,
                                        _w=(params_bundle.get("constants") or {}).get("omega"),
                                        _asset=None if calibration is None else calibration.asset):
                from simulation.line_transform_model import identify_line_transform_at_start
                return identify_line_transform_at_start(q, heading_rad, config_path=_cfg, ref_arm_q=_bq,
                                                        omega=None if _w is None else float(_w), asset=_asset)
        _q_id = np.asarray(config.arm_q, dtype=np.float64)
        _pose_id = np.concatenate([np.asarray(fk_fn(_q_id), dtype=np.float64).reshape(3), np.zeros(3)])
        _frame_id, _ = resolve_line_frame(line_frame_section, _q_id, _pose_id, dyn=local_dynamics)
        identified_heading_rad = float(_frame_id.heading_rad)
        print("[pendulum_osc] identifying the line-frame cart-pole transform in the sim (offline, no connection)...",
              flush=True)
        line_transform = line_transform_provider(_q_id, identified_heading_rad)
        print(f"[pendulum_osc] {line_transform.describe()}", flush=True)
        if getattr(line_transform, "heading_rad", None) is not None:   # the heading k was identified at
            identified_heading_rad = float(line_transform.heading_rad)
        from controller_core.cartpole.line_transform import LineFrameLaw

        cascade = LineFrameLaw(cascade, line_transform)

    safety = ImpedanceSafetyMonitor(envelope.safety_cfg)
    move_monitor = CartesianMoveMonitor(envelope.move_limits)
    # Workspace balls (arm links, flange, tool changer, hub, rod tip) from FK(q) and the encoder
    # angle -- one shared implementation (controller_core.workspace_points); nothing from the RTDE TCP.
    ws_model = point_model_from_config(config.raw)
    ws_volume = envelope.safety_cfg.workspace_volume
    estop = EStopLatch()
    tracker = TimingTracker(config.frequency_hz)
    phases = PhaseLatencyRecorder() if record_latency else None
    safety_limits = getattr(link, "limits", None) or UR5eSafetyLimits()
    deadline_monitor = DeadlineMonitor(
        min(safety_limits.max_deadline_ms, safety_limits.max_deadline_fraction_of_period * dt_s * 1000.0)
    )
    stale_monitor = StaleStateMonitor()

    enc_rows: list[dict] = []
    trace_rows: list[dict] = []
    feed = _EncoderFeed(sensor, estimator if needs_control_law else None, calibration, enc_rows)
    would_trip: dict[str, dict] = {}
    termination_reason = "duration_complete"
    preflight: dict = {"ok": False, "checks": []}
    steps = 0
    t_s = 0.0
    state0 = None
    last_link_state = None
    catch_achieved: Optional[bool] = None
    t_switch_s: Optional[float] = None
    max_phi_up_after_switch = 0.0
    max_drive_travel = 0.0
    exception_text: Optional[str] = None
    gc_was_enabled = gc.isenabled()
    torque_sent_any = False
    enc_ages_ms: list[float] = []
    pending_raise: Optional[BaseException] = None
    startup_clock_report: Optional[dict] = None
    startup_refused = False
    # Parse/validate the start-up clock limits BEFORE any connection (a bad value fails here).
    startup_params = resolve_startup_clock_params(safety_limits, config.controller_safety_raw)

    try:
        link.connect(with_control=is_motion)
        sensor.start()
        raw_state0 = link.read_state()
        state0 = _flange_state(raw_state0, tcp_offset)
        last_link_state = state0
        preflight = run_preflight(
            stage=stage,
            state0=state0,
            link=link,
            config=config,
            feed=feed,
            sensor_monitor=sensor_monitor,
            sensor=sensor,
            fk_fn=fk_fn,
            calibration=calibration,
            encoder_window_s=encoder_window_s,
            expected_payload_kg=payload_expected,
            payload_unverifiable_ok=payload_unverifiable_ok,
        )
        # The preflight window is 0.5 s: everything below (x0, drift references, controller/cascade
        # reset) must come from state read AFTER it, and the arm must be at rest.
        # Wait for a live robot clock instead of a bare read (no command is sent here); the in-loop
        # StaleStateMonitor is unchanged.
        fresh_raw, startup_clock_report = wait_for_live_robot_clock_from_limits(
            link, params=startup_params
        )
        # Samples queued since the preflight (incl. the start-up clock wait, up to ~0.5 s) would be drained
        # inside cycle 1 and blow its deadline: consume + vet them now, BEFORE the workspace start check
        # (so it uses the current theta) and before the loop deadline is set.
        pending_sensor_trip = feed.discard_backlog(sensor_monitor, sensor.stats())
        fresh = _flange_state(fresh_raw, tcp_offset)
        last_link_state = fresh
        fresh_qd = float(np.max(np.abs(np.asarray(fresh.qd, dtype=np.float64))))
        fresh_checks = pose_checks(fresh, config, fk_fn, suffix="_fresh")
        fresh_checks.append(
            _check("qd_fresh", fresh_qd <= FRESH_QD_TOL_RADPS,
                   f"max|qd|={fresh_qd:.4f} rad/s after preflight (tol {FRESH_QD_TOL_RADPS})", max_qd=fresh_qd)
        )
        # Line frame heading from the START q (FK of the shoulder_lift axis), before the cylinder anchors.
        line_frame, line_frame_record = resolve_line_frame(
            line_frame_section, fresh.q, fresh.tcp_pose, dyn=local_dynamics
        )
        lf_kw = {} if line_frame is None else {"line_frame": line_frame}
        if line_frame is not None and needs_control_law and identified_heading_rad is not None:
            # the identified k belongs to the identified heading; refuse a start pose whose line heading moved
            _dh = math.degrees(abs((float(line_frame.heading_rad) - identified_heading_rad + math.pi) % (2 * math.pi)
                                   - math.pi))
            if _dh > 2.0:
                raise ValueError(f"line heading at the measured start q ({math.degrees(line_frame.heading_rad):.2f} deg) "
                                 f"differs by {_dh:.2f} deg from the heading the transform was identified at "
                                 f"({math.degrees(identified_heading_rad):.2f} deg); refusing")
        if ws_volume is not None:
            theta_now, _ = feed.theta_thetadot()
            ws_start_set = ws_model.point_set(fresh.q, theta_now)
            # x_line_cylinder: centred on the measured start (heading = line heading; lab planes never rotate)
            anchor_volume_from_points(
                ws_volume, ws_start_set, force=True,
                heading_rad=None if line_frame is None else line_frame.heading_rad,
            )
            ws0 = ws_volume.check(ws_start_set)
            fresh_checks.append(
                _check("workspace_start", ws0.ok,
                       f"body/tool points at the measured start pose: min clearance {ws0.min_clearance_m:.4f} m "
                       f"(worst {ws0.worst_point} vs {ws0.worst_plane}){'; ' + ws0.reason if ws0.reason else ''}",
                       min_clearance_m=ws0.min_clearance_m)
            )
        preflight["checks"].extend(fresh_checks)
        preflight["ok"] = all(c["ok"] for c in preflight["checks"])
        state0 = fresh
        if is_motion and not preflight["ok"]:
            failed = [c["name"] + ": " + c["detail"] for c in preflight["checks"] if not c["ok"]]
            termination_reason = "preflight_failed: " + " | ".join(failed)
        else:
            # Line-frame start flange pose (the same object as state0.tcp_pose when the line frame is off).
            tcp_start_line = (
                state0.tcp_pose if line_frame is None else line_frame.rotvec_pose_to_line(state0.tcp_pose)
            )
            x0 = float(tcp_start_line[0])
            transport_axis = 0
            if needs_control_law:
                J0, M0 = local_dynamics.jacobian_and_mass_matrix(state0.q)
                init_state = link.compose_robot_state(
                    state0, jacobian=J0, mass_matrix=M0, time_s=0.0, target_x=x0, target_x_vel=0.0,
                    transport_axis_index=transport_axis, **lf_kw,
                )
                controller.reset_from_state(init_state)
                cascade.reset(x0)
                if residual_est is not None:
                    residual_est.reset(state0.qd)
            safety.reset(keep_workspace_anchor=True)
            safety.set_initial_position(np.asarray(tcp_start_line[:3], dtype=np.float64), move_axis=transport_axis)
            # tcp_pose here is the FLANGE pose; under tcp_rate_source=model the reference point is FK of the
            # same attachment_site the local Jacobian is taken at, so the model guard measures the flange too.
            move_monitor.set_start(
                tcp_start_line, move_axis_index=transport_axis,
                # The accel window is seeded with v0 = J(q0) qd0, so the accel guard is live from cycle 1
                # (the monitor is only checked on control-law stages, which always have local_dynamics).
                **({"model_reference_position": (
                        fk_fn(state0.q) if line_frame is None else line_frame.pos_to_line(fk_fn(state0.q)))}
                   if envelope.move_limits.tcp_rate_source == "model" else {}),
                **({"start_qd": state0.qd,
                    "start_jacobian": (
                        local_dynamics.jacobian_and_mass_matrix(state0.q)[0] if line_frame is None
                        else line_frame.jacobian_to_line(local_dynamics.jacobian_and_mass_matrix(state0.q)[0])),
                    "nominal_dt_s": dt_s}
                   if envelope.move_limits.tcp_rate_source == "model" and local_dynamics is not None else {}),
            )
            target_x, target_x_vel, target_x_accel = x0, 0.0, 0.0
            energy_hist: deque = deque(maxlen=max(1, int(round(envelope.damp_energy_window_s / dt_s))))
            energy_ref: Optional[float] = None
            prev_cycle_start_ns: Optional[int] = None
            if pending_sensor_trip is not None:
                # A sensor fault in the start-up backlog: do not start the loop at all (no torque is ever
                # sent); record it once as the termination reason.
                termination_reason = pending_sensor_trip
                estop.trip(termination_reason)
            next_deadline_ns = monotonic_ns() + tracker.period_ns
            gc.disable()

            while t_s < duration_s - 1e-12 and pending_sensor_trip is None:
                if estop.tripped:
                    termination_reason = estop.reason or "estop"
                    break
                cycle_start_ns = monotonic_ns()
                interval_ns = None if prev_cycle_start_ns is None else cycle_start_ns - prev_cycle_start_ns
                real_dt_s = dt_s if interval_ns is None else max(dt_s, interval_ns / 1e9)
                lateness_ns = max(0, cycle_start_ns - next_deadline_ns)
                trips: list[tuple[str, str]] = []

                r = deadline_monitor.record(lateness_ns)
                if r:
                    trips.append(("deadline", r))

                t_read = monotonic_ns()
                raw_link_state = link.read_state()
                raw_tcp = np.asarray(raw_link_state.tcp_pose, dtype=np.float64)
                link_state = _flange_state(raw_link_state, tcp_offset)
                last_link_state = link_state
                if phases is not None:
                    phases.record("read_state_ns", monotonic_ns() - t_read)
                r = stale_monitor.record(link_state.robot_timestamp_s, link_state.host_stamp_ns)
                if r:
                    trips.append(("stale_state", r))
                if not is_robot_safety_normal(link_state.safety_status):
                    trips.append(("robot_safety_status", f"robot_safety_status_abnormal: {link_state.safety_status}"))

                # ---- encoder ---------------------------------------------------------
                latest, n_new = feed.poll()
                now_ns = monotonic_ns()
                r = feed.record_new(sensor_monitor, now_ns, sensor.stats(), latest)  # EVERY drained sample
                if r is not None:
                    trips.append(("sensor", r))
                sensor_last_reason = getattr(sensor_monitor, "last_reason", None)
                enc_age_ms = None if latest is None else (now_ns - latest.t_rx_ns) * 1e-6
                if enc_age_ms is not None:
                    enc_ages_ms.append(enc_age_ms)
                theta, thetadot = feed.theta_thetadot()

                tcp = np.asarray(link_state.tcp_pose, dtype=np.float64)
                # Line-frame flange pose (the same array as tcp when the line frame is off).
                tcp_line = tcp if line_frame is None else line_frame.rotvec_pose_to_line(tcp)
                x_cart = float(tcp_line[0])
                row: dict[str, Any] = {
                    "time_s": t_s,
                    "stage": stage,
                    "q": link_state.q.tolist(),
                    "qd": link_state.qd.tolist(),
                    "tcp_pose": tcp.tolist(),
                    "tcp_pose_rtde": raw_tcp.tolist(),
                    "flange_pose": tcp.tolist(),
                    "theta": theta,
                    "thetadot": thetadot,
                    "encoder_seq": None if latest is None else latest.seq,
                    "encoder_age_ms": enc_age_ms,
                    "encoder_new_samples": n_new,
                    "sensor_last_reason": sensor_last_reason,
                    "phase": "receive",
                }
                if line_frame is not None:
                    row["line_pos"] = tcp_line[:3].tolist()
                if link_state.robot_timestamp_s is not None:  # robot clock, for jitter / stale-read analysis
                    row["robot_timestamp_s"] = float(link_state.robot_timestamp_s)

                tau = None
                tau_controller = None
                out: Optional[CascadeOutput] = None
                if needs_control_law:
                    t_jac = monotonic_ns()
                    tau_coriolis = np.zeros(6)
                    if config.coriolis_feedforward:
                        jacobian, mass_matrix, tau_coriolis = local_dynamics.jacobian_mass_and_coriolis(
                            link_state.q, link_state.qd
                        )
                    else:
                        jacobian, mass_matrix = local_dynamics.jacobian_and_mass_matrix(link_state.q)
                    if phases is not None:
                        phases.record("local_dynamics_ns", monotonic_ns() - t_jac)
                    jacobian_line = jacobian if line_frame is None else line_frame.jacobian_to_line(jacobian)
                    v_cart = float((jacobian_line @ link_state.qd)[0])

                    if theta is None or thetadot is None:
                        trips.append(("estimator_not_ready", "estimator_not_ready: no theta/thetadot yet"))
                    else:
                        if pred_mode == "measured_age":
                            out = cascade.step(t=t_s, theta=theta, thetadot=thetadot, x_cart=x_cart, v_cart=v_cart,
                                               encoder_age_s=None if enc_age_ms is None else enc_age_ms * 1e-3)
                        else:
                            out = cascade.step(t=t_s, theta=theta, thetadot=thetadot, x_cart=x_cart, v_cart=v_cart)
                        target_x, target_x_vel, target_x_accel = out.target_x, out.target_x_vel, out.target_x_accel
                        row.update(
                            phase=out.phase, phi_up=out.phi_up, phi_sw=out.phi_sw, s=out.s,
                            energy_j=out.energy_j, switched=out.switched,
                        )
                        # Guards keep acting on the MEASURED state (unchanged by the predictor); the law's
                        # (predicted) view is what phi_up/phi_sw/s/energy_j above log.
                        phi_up_guard, energy_guard = out.phi_up, out.energy_j
                        if pred_mode is not None:
                            _, _, th_pred, thd_pred, lat_s, phi_up_guard, energy_guard = cascade.last_prediction
                            pred_latencies_s.append(lat_s)
                            row.update(theta_pred=th_pred, thetadot_pred=thd_pred, predictor_latency_s=lat_s,
                                       predictor_latency_mode=pred_mode, phi_up_measured=phi_up_guard,
                                       energy_measured_j=energy_guard)
                        if out.switched and t_switch_s is None:
                            t_switch_s = t_s
                        if out.phase == "lqr":
                            max_phi_up_after_switch = max(max_phi_up_after_switch, abs(phi_up_guard))

                    robot_state = link.compose_robot_state(
                        link_state, jacobian=jacobian, mass_matrix=mass_matrix, time_s=t_s,
                        target_x=target_x, target_x_vel=target_x_vel, dt_s=real_dt_s,
                        target_x_accel=target_x_accel, transport_axis_index=transport_axis, **lf_kw,
                    )
                    t_ctrl = monotonic_ns()
                    output = controller.compute(robot_state)
                    tau_controller = np.asarray(output.tau, dtype=np.float64).reshape(6)
                    tau = tau_controller + tau_coriolis
                    if phases is not None:
                        phases.record("controller_ns", monotonic_ns() - t_ctrl)

                    # Workspace balls from FK(q) + the encoder angle (theta None -> full sweep ball).
                    ws_points = None
                    if ws_volume is not None or envelope.min_tip_z_m is not None:
                        t_ws = monotonic_ns()
                        ws_points = ws_model.point_set(link_state.q, theta)
                        if phases is not None:
                            phases.record("workspace_points_ns", monotonic_ns() - t_ws)
                    d = safety.check(
                        robot_state, x_error=float(output.x_error),
                        orientation_error_norm=float(output.orientation_error_norm), axis_target_moving=True,
                        workspace_points=ws_points if ws_volume is not None else None,
                    )
                    if not d.ok:
                        trips.append(("safety", d.reason or "safety_stop"))
                    target_tcp_pose = tcp_start_line.copy()
                    target_tcp_pose[transport_axis] = target_x
                    md = move_monitor.check(
                        q=link_state.q, qd=link_state.qd, tcp_pose=tcp_line,
                        target_tcp_pose=target_tcp_pose,
                        orientation_error_rad=float(output.orientation_error_norm),
                        axis_target_moving=True, dt_s=real_dt_s, jacobian=jacobian_line,
                        workspace_points=ws_points if ws_volume is not None else None,
                    )
                    if not md.ok:
                        trips.append(("cartesian", md.reason or "cartesian_move_stop"))

                    # ---- pendulum / drive guards -------------------------------------
                    tube_advisories = [r for r in (d.advisory_reason, md.advisory_reason) if r]
                    travel = abs(x_cart - x0)
                    max_drive_travel = max(max_drive_travel, travel)
                    if envelope.max_drive_travel_m is not None and travel > envelope.max_drive_travel_m:
                        travel_reason = f"drive_travel: |x-x0|={travel:.4f} m > {envelope.max_drive_travel_m} m"
                        if envelope.safety_cfg.tube_trips:
                            trips.append(("drive_travel", travel_reason))
                        else:
                            tube_advisories.append(travel_reason)
                    if tube_advisories:
                        row["tube_advisory"] = "; ".join(tube_advisories)
                    if d.workspace_min_clearance_m is not None:
                        row["workspace_min_clearance_m"] = d.workspace_min_clearance_m
                        row["workspace_worst_point"] = d.workspace_worst_point
                    if ws_points is not None:
                        tip_trace = ws_points.get("pendulum_tip")
                        if tip_trace is not None:
                            row["pendulum_tip_m"] = [float(v) for v in tip_trace]
                    if out is not None:
                        if out.phase == "lqr" and abs(phi_up_guard) > envelope.fall_phi_rad:
                            trips.append(
                                ("pendulum_fell", f"pendulum_fell: |phi_up|={abs(phi_up_guard):.3f} rad > {envelope.fall_phi_rad}")
                            )
                        tip_fk = None if ws_points is None else ws_points.get("pendulum_tip")
                        if envelope.min_tip_z_m is not None and tip_fk is not None:
                            tip_z = float(tip_fk[2])  # FK tip centre (same point set as the volume)
                            row["tip_z_m"] = tip_z
                            if tip_z < envelope.min_tip_z_m:
                                trips.append(
                                    ("tip_floor", f"tip_floor: tip_z={tip_z:.4f} m < {envelope.min_tip_z_m} m")
                                )
                        if stage == "r2_damp":
                            if energy_ref is None:
                                energy_ref = energy_guard
                            energy_hist.append(energy_guard)
                            limit = envelope.damp_energy_ratio * max(energy_ref, envelope.damp_energy_floor_j)
                            roll_max = max(energy_hist)
                            row["energy_roll_max_j"] = roll_max
                            if roll_max > limit:
                                trips.append(
                                    ("damp_pumping", f"damp_pumping: energy rolling max {roll_max:.5f} J > {limit:.5f} J")
                                )
                        if stage == "r3_catch" and out.phase == "wait_catch":
                            if envelope.catch_timeout_s is not None and t_s > envelope.catch_timeout_s:
                                trips.append(("catch_timeout", "catch_timeout"))

                    row.update(
                        target_x=target_x, target_x_vel=target_x_vel, target_x_accel=target_x_accel,
                        x_cart=x_cart, v_cart=v_cart, x_error=float(output.x_error),
                        orientation_error_norm=float(output.orientation_error_norm),
                        jacobian_cond=float(output.jacobian_cond),
                        tau_controller=tau_controller.tolist(), tau_applied=tau.tolist(),
                        ee_pos=(robot_state["ee_pos"] if line_frame is None else np.asarray(tcp[:3], dtype=float)).tolist(),
                    )

                # ---- trip handling ----------------------------------------------------
                row["guard_reasons"] = [r for _, r in trips]
                if sensor_last_reason is not None and not is_motion:
                    trips_log = trips + [("sensor", sensor_last_reason)]
                else:
                    trips_log = trips
                if is_motion:
                    clean = [t for t in trips if t[0] != "catch_timeout"]
                    timeout = [t for t in trips if t[0] == "catch_timeout"]
                    if clean:
                        termination_reason = clean[0][1]
                        row["tripped"] = termination_reason
                        trace_rows.append(row)
                        estop.trip(termination_reason)
                        break
                    if timeout:
                        termination_reason = "catch_timeout"
                        catch_achieved = False
                        trace_rows.append(row)
                        break
                else:
                    for label, reason in trips_log:
                        rec = would_trip.setdefault(label, {"first_time_s": t_s, "reason": reason, "count": 0})
                        rec["count"] += 1

                if is_motion:
                    t_torque = monotonic_ns()
                    torque_sent_any = True
                    link.direct_torque(tau, friction_comp=config.friction_comp)
                    if phases is not None:
                        phases.record("direct_torque_ns", monotonic_ns() - t_torque)

                cycle_end_ns = monotonic_ns()
                work_ns = cycle_end_ns - cycle_start_ns
                next_deadline_ns += tracker.period_ns
                sleep_ns = max(0, next_deadline_ns - cycle_end_ns)
                if sleep_ns > 0:
                    time.sleep(sleep_ns / 1e9)
                if phases is not None:
                    phases.record("lateness_ns", lateness_ns)
                    phases.record("total_work_ns", work_ns)
                    phases.record("sleep_ns", sleep_ns)
                tracker.add_sample(
                    cycle_index=steps, start_ns=cycle_start_ns,
                    deadline_ns=next_deadline_ns - tracker.period_ns, end_ns=cycle_end_ns,
                    sleep_ns=sleep_ns, interval_ns=interval_ns,
                )
                prev_cycle_start_ns = cycle_start_ns

                qdd_pred = qdd_meas = qdd_res = None
                if residual_dynamics is not None and residual_est is not None and tau is not None:
                    cor = residual_dynamics.coriolis(link_state.q, link_state.qd)
                    qdd_pred = predict_joint_acceleration(mass_matrix, tau, cor)
                    qdd_meas = residual_est.update(link_state.qd, real_dt_s)
                    if qdd_meas is not None:
                        qdd_res = joint_acceleration_residual(qdd_meas, qdd_pred)
                row.update(
                    qdd_pred=None if qdd_pred is None else qdd_pred.tolist(),
                    qdd_measured=None if qdd_meas is None else qdd_meas.tolist(),
                    qdd_residual=None if qdd_res is None else qdd_res.tolist(),
                    cycle_work_ms=work_ns / 1e6, lateness_ms=lateness_ns / 1e6,
                )
                trace_rows.append(row)
                steps += 1
                t_s += dt_s

            if stage == "r3_catch" and catch_achieved is None:
                catch_achieved = t_switch_s is not None
    except StartupClockError as exc:
        termination_reason = str(exc)
        startup_clock_report = dict(exc.report)
        startup_refused = True
        estop.trip(termination_reason)
    except RTDEStateError as exc:
        termination_reason = f"rtde_state_error: {exc}"
        estop.trip(termination_reason)
    except Exception as exc:  # noqa: BLE001 - record then fail closed
        termination_reason = f"exception: {type(exc).__name__}: {exc}"
        exception_text = traceback.format_exc()
        estop.trip(termination_reason)
    except BaseException as exc:  # KeyboardInterrupt / SystemExit: finally + artifacts, then re-raise
        termination_reason = f"interrupted: {type(exc).__name__}: {exc}"
        exception_text = traceback.format_exc()
        estop.trip(termination_reason)
        pending_raise = exc
    finally:
        if gc_was_enabled:
            gc.enable()
        if is_motion and torque_sent_any:  # never enter torque mode just to say "zero"
            try:
                # friction_comp=False: firmware joint friction would otherwise brake the arm (and keep it
                # in torque mode) until stopJ; the RUN used friction_comp from the YAML.
                link.direct_torque(np.zeros(6), friction_comp=False)
            except Exception:  # noqa: BLE001
                pass
        try:
            link.safe_stop("pendulum_osc_exit")
        except Exception:  # noqa: BLE001
            pass
        try:
            sensor_stats = dict(sensor.stats())
        except Exception:  # noqa: BLE001
            sensor_stats = {}
        try:
            sensor.close()
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------------------------
    clean_end = termination_reason in ("duration_complete", "catch_timeout")
    ok = bool(clean_end and not estop.tripped)
    if stage == "r3_flip_hold":
        success = bool(ok and termination_reason == "duration_complete" and t_switch_s is not None)
    elif stage == "r3_catch":
        success = bool(ok and termination_reason == "duration_complete" and t_switch_s is not None)
    else:
        success = bool(ok and termination_reason == "duration_complete")
    qd_arr = np.asarray([r["qd"] for r in trace_rows], dtype=np.float64).reshape(-1, 6)
    tcp_arr = np.asarray([r["tcp_pose"] for r in trace_rows], dtype=np.float64).reshape(-1, 6)
    init_pos = None if state0 is None else np.asarray(state0.tcp_pose[:3], dtype=np.float64)
    # Drift is reported in the line frame when it is on (lateral deviation from the line).
    if line_frame is not None and init_pos is not None:
        tcp_arr = np.asarray(
            [np.concatenate([r.get("line_pos", line_frame.pos_to_line(r["tcp_pose"][:3])), r["tcp_pose"][3:]])
             for r in trace_rows], dtype=np.float64).reshape(-1, 6)
        drift_ref = line_frame.pos_to_line(init_pos)
    else:
        drift_ref = init_pos
    summary: dict[str, Any] = {
        "backend": "real_rtde_direct_torque_pendulum" if is_motion else "real_rtde_receive_pendulum",
        "contract_version": CONTRACT_VERSION,
        "stage": stage,
        "config_path": str(config_path),
        "params_path": None if params_path is None else str(params_path),
        "controller_kind": "impedance",
        "trajectory_profile": "cascade",
        "termination_reason": termination_reason,
        "startup_clock": startup_clock_report,
        **({"phase": "startup"} if startup_refused else {}),
        "ok": ok,
        "success": success,
        "steps": steps,
        "frequency_hz": config.frequency_hz,
        "dt_s": dt_s,
        "duration_s": duration_s,
        "sim_time_s": min(t_s, duration_s),
        "motion_stage": is_motion,
        "torque_sent": torque_sent_any,
        "preflight": preflight,
        "envelope": envelope.raw,
        "envelope_resolved": {
            "safety_cfg": {k: getattr(envelope.safety_cfg, k) for k in sorted(_SAFETY_KEYS)},
            "move_limits": {
                f.name: getattr(envelope.move_limits, f.name)
                for f in fields(envelope.move_limits)
                if f.name not in _GUARD_KEYS
            },
            "max_drive_travel_m": envelope.max_drive_travel_m,
            "fall_phi_rad": envelope.fall_phi_rad,
            "min_tip_z_m": envelope.min_tip_z_m,
            "catch_timeout_s": envelope.catch_timeout_s,
        },
        "would_have_tripped_log_only": would_trip,
        **guard_profile_summary(envelope.safety_cfg, trace_rows),
        "dynamics_source": config.dynamics_source,
        "friction_comp": config.friction_comp,
        "tcp_offset_in_flange_m": tcp_offset.tolist(),
        "t_switch_s": t_switch_s,
        "catch_achieved": catch_achieved,
        "max_abs_phi_up_after_switch": max_phi_up_after_switch if t_switch_s is not None else None,
        "max_drive_travel_m": max_drive_travel,
        "initial_ee_pos": None if init_pos is None else init_pos.tolist(),
        "max_abs_qd_radps": float(np.max(np.abs(qd_arr))) if qd_arr.size else 0.0,
        "max_abs_y_drift_m": float(np.max(np.abs(tcp_arr[:, 1] - drift_ref[1]))) if qd_arr.size else 0.0,
        "max_abs_z_drift_m": float(np.max(np.abs(tcp_arr[:, 2] - drift_ref[2]))) if qd_arr.size else 0.0,
        "line_frame": line_frame_record,
        "line_transform": None if line_transform is None else line_transform.record(),
        "max_abs_orientation_error_rad": float(
            max([r.get("orientation_error_norm") or 0.0 for r in trace_rows] or [0.0])
        ),
        "calibration": None if calibration is None else {
            "zero_counts": calibration.zero_counts, "sign": calibration.sign, "source": calibration.source,
            "hanging_angle_sim": calibration.hanging_angle_sim,
        },
        "encoder_stats": sensor_stats,
        "encoder_samples_logged": len(enc_rows),
        "encoder_age_ms": _percentiles(enc_ages_ms),
        **({} if pred_mode is None else {"predictor": {
            "latency_mode": pred_mode, "latency_s": _percentiles(pred_latencies_s),
            "config": dict(vars(cascade.predictor_config)),
        }}),
        "encoder_rx_period_ms": _percentiles(
            [(b["t_rx_ns"] - a["t_rx_ns"]) * 1e-6 for a, b in zip(enc_rows, enc_rows[1:])]
        ),
        "encoder_clock_stalls": feed.n_clock_stalls,
        "dynamics_source_requested": config.dynamics_source_requested,
        "payload_expected_kg": payload_expected,
        "omega_measured_radps": None if calibration is None else calibration.omega_measured_radps,
        "omega_bundle_radps": None if params_bundle is None else params_bundle.get("constants", {}).get("omega"),
        "flip_hold_validated_robust": None if params_bundle is None else params_bundle.get("flip_hold_validated_robust"),
        "timing": tracker.summary(),
        "exception": exception_text,
    }
    if phases is not None:
        summary["latency_phases"] = phases.summary()

    out_dir = None if output_dir is None else Path(output_dir)
    attach_pendulum_summary(summary, out_dir)  # shared sidecar block (+ pendulum_encoder.jsonl); osc guards unchanged
    trace_path = None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        trace_path = out_dir / "trace.jsonl"
        with trace_path.open("w", encoding="utf-8") as fh:
            for row in trace_rows:
                fh.write(json.dumps(row, default=_np_default) + "\n")
        with (out_dir / "encoder.jsonl").open("w", encoding="utf-8") as fh:
            for row in enc_rows:
                fh.write(json.dumps(row) + "\n")
        summary["summary_path"] = str(out_dir / "summary.json")
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=_np_default), encoding="utf-8")
        RunLogger(
            output_root=out_dir, source_script="hardware/pendulum_osc_transport.py",
            backend=summary["backend"], safety_cfg=envelope.safety_cfg,
        ).log_run(summary, run_dir=out_dir, seed=0, config_path=config_path, run_label=f"{stage}")

    reason = "" if ok and termination_reason == "duration_complete" else termination_reason
    result = PendulumOscResult(ok=ok, reason=reason, summary=summary, trace_path=trace_path,
                               output_dir=out_dir, stage=stage)
    if pending_raise is not None:
        raise pending_raise
    return result
