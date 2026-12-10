"""MuJoCo UR5e torque-control helpers.

This module is the simulator-side bridge between a MuJoCo UR5e model with
torque motors and the simulator-independent controller_core stack.

No CoppeliaSim, RTDE, or hardware code is imported here.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

import mujoco
import numpy as np

from controller_core import (
    CartesianImpedanceConfig,
    HardYConstraintQPConfig,
    HardYConstraintQPController,
    ImpedanceSafetyConfig,
    ImpedanceSafetyMonitor,
    JsonlTraceWriter,
    TorqueCommandFilter,
    TorqueTaskQPConfig,
    TorqueTaskQPController,
    XAxisCartesianImpedanceController,
    validated_task_rotation,
)
from controller_core.kinematics_utils import orientation_error_vec_wxyz, rotmat_to_quat
from controller_core.line_frame import line_frame_from_section
from controller_core.workspace_volume import XLineCylinderVolume, anchor_volume_from_points
from simulation.line_table import LineTable
from controller_core.safety import guard_fields_from_section
from controller_core.x_task_yz_corridor_qp import XTaskYZCorridorQPConfig, XTaskYZCorridorQPController

from mujoco_ur5e_tools import (
    UR5E_JOINT_ORDER,
    UR5E_TORQUE_ACTUATOR_SPECS,
    compute_gravity_torque,
    validate_ur5e_torque_xml_source_tree,
    validate_compiled_ur5e_torque_model,
    torque_limit_vector,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENE_XML = REPO_ROOT / "assets" / "ur5e_torque" / "scene.xml"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "ur5e_mujoco_torque"

ControllerKind = Literal["torque_qp", "impedance", "zero_torque", "hard_constraint_qp", "x_task_yz_corridor_qp"]

# Default per-joint magnitudes for the asymmetric-Coulomb plant friction extra
# term below, mirroring the size3/size1 joint-class split already used for the
# MJCF's own frictionloss values (assets/ur5e_torque/ur5e_torque.xml:
# size3 = shoulder_pan/shoulder_lift/elbow, 5.0 Nm; size1 = wrists, 1.0 Nm).
# Set to 30% of the matching frictionloss value -- a modest, literature-
# informed but NOT precisely-calibrated placeholder (no authoritative UR5e
# backdrive/drive friction-ratio table was found any more than one existed
# for the base frictionloss/damping values themselves; see
# docs/status/ur5e_sim_friction_modeling_2026-07-31.md sec 1 for that same
# honest gap). Order-of-magnitude only, meant to be replaced by a real
# calibration once real breakaway/backdrive data exists.
_ASYM_FRICTION_DEFAULT_EXTRA_NM = np.array([1.5, 1.5, 1.5, 0.3, 0.3, 0.3], dtype=np.float64)


@dataclass
class AsymmetricCoulombFrictionConfig:
    """Opt-in PLANT-side extra Coulomb friction, asymmetric in the direction of
    mechanical power flow through the joint (motor-to-load "driving" vs.
    load-to-motor "backdriving"), not just in the sign of qd like the existing
    static symmetric frictionloss/damping model already baked into the MJCF.

    Motivation (Clochiatti et al., Robotica 2024 -- UR5e-specific electro-
    mechanical identification): real UR5e joint friction is NOT symmetric
    Coulomb+viscous; harmonic-drive reducers have direction-of-power-flow-
    dependent friction (backdriving typically sees MORE resistance than
    driving). This is a genuinely different physical regime than "which way
    is qd pointing" -- it depends on the SIGN of tau_drive * qd, not the sign
    of qd alone. MuJoCo's native joint frictionloss is a single, direction-
    symmetric scalar and cannot represent this, so this term is injected as an
    extra generalized force (data.qfrc_applied) by the caller's per-step loop,
    not expressed in the MJCF itself.

    Purely additive: default `enabled=False` reproduces exactly today's plant
    behavior (this term contributes nothing; existing frictionloss/damping in
    the MJCF are untouched either way). Never replaces or modifies the
    existing static friction values -- it can only add extra resistance on
    top of them, and only when explicitly turned on.
    """

    enabled: bool = False
    # Extra Coulomb-only torque magnitude (Nm), applied ONLY during load-to-
    # motor ("backdriving") power flow -- i.e. when tau_drive and qd have
    # opposite signs. Zero during motor-to-load ("driving") flow. Per-joint,
    # matching JOINT_NAME_ORDER / UR5E_JOINT_ORDER.
    extra_coulomb_backdrive_nm: np.ndarray = field(
        default_factory=lambda: _ASYM_FRICTION_DEFAULT_EXTRA_NM.copy()
    )
    # Smoothing scale (rad/s) for the sign(qd) term, same role as
    # controller_core's friction_ff_qd_deadband -- avoids a hard
    # discontinuity/chatter exactly at qd=0.
    qd_deadband_radps: float = 0.02

    def validate(self) -> None:
        self.extra_coulomb_backdrive_nm = np.asarray(
            self.extra_coulomb_backdrive_nm, dtype=np.float64
        ).reshape(6)
        if np.any(self.extra_coulomb_backdrive_nm < 0.0):
            raise ValueError("extra_coulomb_backdrive_nm must be non-negative")
        if not np.isfinite(float(self.qd_deadband_radps)) or float(self.qd_deadband_radps) <= 0.0:
            raise ValueError("qd_deadband_radps must be a positive finite scalar")

    @classmethod
    def from_mujoco_yaml_section(cls, mujoco_cfg: dict[str, Any]) -> "AsymmetricCoulombFrictionConfig":
        """Build from the optional `mujoco: asymmetric_coulomb_friction:` YAML
        block. Missing/absent block -> default (disabled), byte-identical to
        every existing config that doesn't mention this feature."""
        section = (mujoco_cfg or {}).get("asymmetric_coulomb_friction") or {}
        if not isinstance(section, dict):
            raise ValueError("mujoco.asymmetric_coulomb_friction must be a mapping")
        cfg = cls(enabled=bool(section.get("enabled", False)))
        extra_nm = section.get("extra_coulomb_backdrive_nm")
        if extra_nm is not None:
            if isinstance(extra_nm, dict):
                cfg.extra_coulomb_backdrive_nm = np.array(
                    [float(extra_nm[name]) for name in UR5E_JOINT_ORDER], dtype=np.float64
                )
            else:
                cfg.extra_coulomb_backdrive_nm = np.asarray(extra_nm, dtype=np.float64).reshape(6)
        if "qd_deadband_radps" in section:
            cfg.qd_deadband_radps = float(section["qd_deadband_radps"])
        cfg.validate()
        return cfg


def asymmetric_coulomb_backdrive_torque(
    qd: np.ndarray,
    tau_drive: np.ndarray,
    cfg: AsymmetricCoulombFrictionConfig,
) -> np.ndarray:
    """Extra plant-side friction torque (Nm), opposing motion, active only
    during load-to-motor ("backdriving") power flow.

    Power-flow direction is determined by sign(tau_drive * qd): positive means
    the drive torque and joint velocity agree (motor driving the load
    forward), negative means they oppose (the load is driving the joint back
    through the gearbox). Returns all-zeros when `cfg.enabled` is False, or
    trivially at any instant where the joint is in the driving regime -- this
    is a pure function of the instantaneous state, no persistent state,
    matching the "simpler than LuGre, no new integrated state" scope decision
    documented in docs/status/literature_grounded_sim_forces_2026-08-01.md.
    """
    if not cfg.enabled:
        return np.zeros(6, dtype=np.float64)
    qd = np.asarray(qd, dtype=np.float64).reshape(6)
    tau_drive = np.asarray(tau_drive, dtype=np.float64).reshape(6)
    power_flow = tau_drive * qd
    backdriving = power_flow < 0.0
    smooth_sign = np.tanh(qd / max(float(cfg.qd_deadband_radps), 1e-6))
    extra = -np.asarray(cfg.extra_coulomb_backdrive_nm, dtype=np.float64).reshape(6) * smooth_sign
    return np.where(backdriving, extra, 0.0).astype(np.float64)


def _mass_matrix_by_mulm(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Dense mass matrix built column by column with ``mj_mulM`` (M @ e_j)."""
    nv = model.nv
    mass_full = np.zeros((nv, nv), dtype=np.float64)
    unit = np.zeros(nv, dtype=np.float64)
    col = np.zeros(nv, dtype=np.float64)
    for j in range(nv):
        unit[:] = 0.0
        unit[j] = 1.0
        mujoco.mj_mulM(model, data, col, unit)
        mass_full[:, j] = col
    return mass_full


#: ``mj_fullM`` spellings across MuJoCo binding versions, tried in this order. Bindings differ in the
#: argument order and in the name of the compressed-inertia field (``qM`` in older releases; absent in
#: some newer ones).
_FULLM_CALLS = {
    "model_dst_qM": lambda model, data, dst: mujoco.mj_fullM(model, dst, data.qM),
    "model_data_dst": lambda model, data, dst: mujoco.mj_fullM(model, data, dst),
    "model_dst_M": lambda model, data, dst: mujoco.mj_fullM(model, dst, data.M),
}


def _detect_fullm_signature() -> str:
    """Pick the dense-mass-matrix method ONCE (import time), not per call.

    A candidate ``mj_fullM`` spelling is accepted only if it runs AND reproduces the ``mj_mulM``
    reference on a 3-DOF probe with off-diagonal inertia; a call that raises (wrong argument order,
    missing ``qM`` field) or fills a different matrix is skipped. If none qualifies, the ``mj_mulM``
    column build is used (correct on every version, slower). Picking once also avoids paying a pybind
    argument-mismatch error (~0.5 ms) on every control tick.
    """
    probe_model = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><body><joint type='hinge' axis='0 0 1'/><geom size='.1' pos='.2 0 0'/>"
        "<body pos='.3 0 0'><joint type='hinge' axis='0 1 0'/><geom size='.05' pos='0 0 .15'/>"
        "<body pos='0 0 .3'><joint type='hinge' axis='1 0 0'/><geom size='.04' pos='0 .1 0'/>"
        "</body></body></body></worldbody></mujoco>"
    )
    probe_data = mujoco.MjData(probe_model)
    probe_data.qpos[:] = [0.3, -0.7, 1.1]
    mujoco.mj_forward(probe_model, probe_data)
    reference = _mass_matrix_by_mulm(probe_model, probe_data)
    for name, call in _FULLM_CALLS.items():
        dst = np.zeros((probe_model.nv, probe_model.nv), dtype=np.float64)
        try:
            call(probe_model, probe_data, dst)
        except (TypeError, AttributeError, ValueError):
            continue
        if np.allclose(dst, reference, rtol=1e-10, atol=1e-12):
            return name
    return "mulm_columns"


_FULLM_SIGNATURE = _detect_fullm_signature()


def expand_mass_matrix(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Dense ``nv x nv`` mass matrix of ``data``'s current configuration.

    Uses the ``mj_fullM`` spelling that ``_detect_fullm_signature`` verified at import against
    ``mj_mulM``; on bindings where no spelling qualifies, builds it from ``mj_mulM`` columns.
    """
    if _FULLM_SIGNATURE == "mulm_columns":
        return _mass_matrix_by_mulm(model, data)
    mass_full = np.zeros((model.nv, model.nv), dtype=np.float64)
    _FULLM_CALLS[_FULLM_SIGNATURE](model, data, mass_full)
    return mass_full


@dataclass
class ZeroTorqueControllerOutput:
    tau: np.ndarray

    def as_dict(self) -> dict[str, Any]:
        return {"mode": "zero_torque", "tau": np.asarray(self.tau, dtype=np.float64).reshape(6).tolist()}


class ZeroTorqueController:
    """Diagnostic controller that always returns zero torque."""

    def __init__(self) -> None:
        self._initialized = False

    def reset_from_state(self, state: dict[str, Any]) -> None:  # pragma: no cover - trivial
        del state
        self._initialized = True

    @property
    def initialized(self) -> bool:  # pragma: no cover - trivial
        return self._initialized

    def compute(self, state: dict[str, Any]) -> ZeroTorqueControllerOutput:
        del state
        if not self._initialized:
            self._initialized = True
        return ZeroTorqueControllerOutput(tau=np.zeros(6, dtype=np.float64))


@dataclass
class MujocoUR5eState:
    time_s: float
    dt_s: float
    q: np.ndarray
    qd: np.ndarray
    ee_pos: np.ndarray
    ee_quat: np.ndarray
    ee_lin_vel: np.ndarray
    ee_ang_vel: np.ndarray
    jacobian: np.ndarray
    gravity_torque: np.ndarray | None = None
    mass_matrix: np.ndarray | None = None
    target_x: float = 0.0
    target_x_vel: float = 0.0
    target_x_accel: float = 0.0
    target_axis: float | None = None
    target_axis_vel: float | None = None
    target_ee_pos: np.ndarray | None = None
    target_ee_vel: np.ndarray | None = None
    reference_quat: np.ndarray | None = None
    hold_current_pose: bool = False
    transport_axis_index: int = 0
    # Provenance of ``gravity_torque``: "live" = MuJoCo inverse dynamics on the plant being
    # stepped (the historical behaviour); "nominal" = inverse dynamics on a separate NOMINAL
    # model (see ``build_mujoco_state(gravity_model=...)``). Never reaches the controller
    # (``as_robot_state`` does not copy it); the adapter reads it to refuse a silent no-op.
    gravity_model_kind: str = "live"
    # Line frame (opt-in, ``build_mujoco_state(line_frame=...)``): when set, ``ee_pos``/``ee_quat``/
    # ``ee_lin_vel``/``ee_ang_vel``/``jacobian`` (and the caller-supplied targets) are in the LINE frame
    # and this holds the raw BASE-frame tool position (workspace volume points, logs). None = off.
    ee_pos_base: np.ndarray | None = None

    def as_robot_state(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "time": float(self.time_s),
            "dt_s": float(self.dt_s),
            "q": np.asarray(self.q, dtype=np.float64).reshape(6),
            "qd": np.asarray(self.qd, dtype=np.float64).reshape(6),
            "ee_pos": np.asarray(self.ee_pos, dtype=np.float64).reshape(3),
            "ee_quat": np.asarray(self.ee_quat, dtype=np.float64).reshape(4),
            "ee_lin_vel": np.asarray(self.ee_lin_vel, dtype=np.float64).reshape(3),
            "ee_ang_vel": np.asarray(self.ee_ang_vel, dtype=np.float64).reshape(3),
            "jacobian": np.asarray(self.jacobian, dtype=np.float64).reshape(6, 6),
            "target_x": float(self.target_x),
            "target_x_vel": float(self.target_x_vel),
            "target_x_accel": float(self.target_x_accel),
            "hold_current_pose": bool(self.hold_current_pose),
            "transport_axis_index": int(self.transport_axis_index),
        }
        if self.target_axis is not None:
            out["target_axis"] = float(self.target_axis)
        if self.target_axis_vel is not None:
            out["target_axis_vel"] = float(self.target_axis_vel)
        if self.target_ee_pos is not None:
            out["target_ee_pos"] = np.asarray(self.target_ee_pos, dtype=np.float64).reshape(3)
        if self.target_ee_vel is not None:
            out["target_ee_vel"] = np.asarray(self.target_ee_vel, dtype=np.float64).reshape(3)
        if self.reference_quat is not None:
            out["reference_quat"] = np.asarray(self.reference_quat, dtype=np.float64).reshape(4)
        if self.mass_matrix is not None:
            out["mass_matrix"] = np.asarray(self.mass_matrix, dtype=np.float64).reshape(6, 6)
        return out


@dataclass
class MujocoUR5eTorqueAdapterConfig:
    controller_kind: ControllerKind = "torque_qp"
    torque_limit_nm: np.ndarray = field(default_factory=torque_limit_vector)
    torque_limit_scale: float = 1.0
    rate_limit_nm_per_sec: np.ndarray = field(
        default_factory=lambda: np.array([800.0, 800.0, 800.0, 160.0, 160.0, 160.0], dtype=np.float64)
    )
    lowpass_alpha: float = 1.0
    gravity_mode: Literal["raw", "gravity_comp"] = "raw"
    gravity_compensation: bool | None = None
    # Where the gravity-compensation vector comes from when gravity_mode ==
    # "gravity_comp". "mujoco_qfrc" is the historical static qd=0 inverse-dynamics
    # bias; "pinocchio" uses controller_core.model_dynamics.PinocchioUR5eDynamics
    # (verified <1e-8 Nm parity against the MuJoCo source on this MJCF).
    gravity_source: Literal["mujoco_qfrc", "pinocchio"] = "mujoco_qfrc"
    # What the gravity torque the adapter ADDS is evaluated on. NOTE: whenever the state carries
    # ``gravity_torque`` (build_mujoco_state fills it from the live plant whenever gravity
    # compensation is on) the adapter uses it and ``gravity_source`` is NOT consulted, so
    # ``gravity_source: pinocchio`` does not change the added gravity in the sim loops.
    #   "live"    (default, historical): MuJoCo qfrc_bias of the plant being simulated, i.e. the TRUE
    #             payload (tool + rod at its current hinge angle, with any perturbation applied).
    #   "nominal": inverse dynamics of the NOMINAL (unperturbed) model = arm + tool + nominal rod,
    #             evaluated at the current measured joint AND hinge angles. Requires the state to be
    #             built with ``build_mujoco_state(gravity_model=<nominal model>)``; the adapter
    #             raises if it was not, so a misrouted run cannot silently stay on "live".
    gravity_feedforward_model: Literal["live", "nominal"] = "live"
    # Adds C(q, qd) @ qd feedforward on top of gravity compensation. Historical
    # behavior never compensated velocity-product dynamics, so this defaults off.
    # Computed from the configured gravity_source's engine (MuJoCo: live bias minus
    # static bias on a scratch MjData; Pinocchio: rnea-based coriolis()).
    coriolis_feedforward: bool = False
    transport_axis_index: int = 0

    def validate(self) -> None:
        if self.controller_kind not in ("torque_qp", "impedance", "zero_torque", "hard_constraint_qp", "x_task_yz_corridor_qp"):
            raise ValueError(f"Unsupported controller_kind: {self.controller_kind!r}")
        self.torque_limit_nm = np.asarray(self.torque_limit_nm, dtype=np.float64).reshape(6)
        if not np.isfinite(float(self.torque_limit_scale)) or float(self.torque_limit_scale) <= 0.0:
            raise ValueError("torque_limit_scale must be a positive finite scalar")
        self.rate_limit_nm_per_sec = np.asarray(self.rate_limit_nm_per_sec, dtype=np.float64).reshape(6)
        if np.any(self.torque_limit_nm <= 0.0):
            raise ValueError("torque_limit_nm must be strictly positive")
        if np.any(self.rate_limit_nm_per_sec <= 0.0):
            raise ValueError("rate_limit_nm_per_sec must be strictly positive")
        if not np.isfinite(float(self.lowpass_alpha)):
            raise ValueError("lowpass_alpha must be finite")
        if not (0.0 < float(self.lowpass_alpha) <= 1.0):
            raise ValueError("lowpass_alpha must be in (0, 1]")
        if int(self.transport_axis_index) not in (0, 1, 2):
            raise ValueError("transport_axis_index must be 0, 1, or 2")
        if self.gravity_compensation is not None:
            legacy_mode = "gravity_comp" if bool(self.gravity_compensation) else "raw"
            if self.gravity_mode not in ("raw", "gravity_comp"):
                raise ValueError(f"gravity_mode must be 'raw' or 'gravity_comp'; got {self.gravity_mode!r}")
            if self.gravity_mode not in ("raw", legacy_mode):
                raise ValueError(
                    "gravity_mode conflicts with legacy gravity_compensation flag: "
                    f"gravity_mode={self.gravity_mode!r}, gravity_compensation={self.gravity_compensation!r}"
                )
            self.gravity_mode = legacy_mode
        if self.gravity_mode not in ("raw", "gravity_comp"):
            raise ValueError(f"gravity_mode must be 'raw' or 'gravity_comp'; got {self.gravity_mode!r}")
        if self.gravity_source not in ("mujoco_qfrc", "pinocchio"):
            raise ValueError(
                f"gravity_source must be 'mujoco_qfrc' or 'pinocchio'; got {self.gravity_source!r}"
            )
        if self.gravity_feedforward_model not in ("live", "nominal"):
            raise ValueError(
                f"gravity_feedforward_model must be 'live' or 'nominal'; got {self.gravity_feedforward_model!r}"
            )


def load_model(scene_xml: str | Path) -> tuple[mujoco.MjModel, mujoco.MjData, int, list[int], list[int]]:
    """Load and validate a torque-actuated UR5e scene."""
    scene_xml = Path(scene_xml).expanduser().resolve()
    validate_ur5e_torque_xml_source_tree(scene_xml)
    model = mujoco.MjModel.from_xml_path(str(scene_xml))
    joint_ids, actuator_ids, site_id = validate_compiled_ur5e_torque_model(model, site_name="attachment_site")
    data = mujoco.MjData(model)
    return model, data, site_id, joint_ids, actuator_ids


def build_safety_config(ctrl_cfg: dict[str, Any]) -> ImpedanceSafetyConfig:
    """Build an ImpedanceSafetyConfig from the YAML `controller: safety:` section.

    Falls back to the same values MujocoUR5eTorqueAdapter previously hardcoded
    when no safety_cfg was passed, for any key not present in the YAML --
    existing configs with no `safety:` block (or a partial one) behave exactly
    as before this function existed.

    ``guard_profile`` (default ``workspace``) and ``workspace_volume`` (default
    none; sim does not require one) are read by ``guard_fields_from_section``.
    """
    safety_section = ctrl_cfg.get("safety", {}) or {}
    return ImpedanceSafetyConfig(
        max_abs_y_drift_m=float(safety_section.get("max_abs_y_drift_m", 0.03)),
        max_abs_z_drift_m=float(safety_section.get("max_abs_z_drift_m", 0.03)),
        max_abs_orthogonal_drift_m=float(safety_section.get("max_abs_orthogonal_drift_m", 0.03)),
        max_orientation_error_rad=float(safety_section.get("max_orientation_error_rad", 0.35)),
        max_joint_velocity_radps=float(safety_section.get("max_joint_velocity_radps", 3.0)),
        **guard_fields_from_section(safety_section),
    )


def make_mujoco_jacobian_fn(
    model: mujoco.MjModel,
    site_id: int,
    joint_ids: Sequence[int],
) -> Callable[[np.ndarray], np.ndarray]:
    """Return ``q -> J(q)`` (6x6, world frame) evaluated on the REAL model.

    Needed by ``CartesianImpedanceConfig.manipulability_cbf``: the barrier's
    gradient is a derivative of the Jacobian w.r.t. ``q``, so it needs ``J`` at
    configurations OTHER than the live one, which the per-cycle state snapshot
    by construction cannot supply.

    Uses one persistent scratch ``MjData`` (never the live ``data``) so
    perturbing ``qpos`` for a finite difference can never disturb the running
    simulation -- the same "own scratch, never the live state" pattern
    ``compute_gravity_torque``/``_coriolis_torque`` already use here. Only
    ``mj_kinematics`` + ``mj_comPos`` are run rather than a full
    ``mj_forward``: those are exactly the stages ``mj_jacSite`` reads, and the
    CBF calls this 14 times per control cycle.
    """
    scratch = mujoco.MjData(model)
    qadr = [int(model.jnt_qposadr[jid]) for jid in joint_ids]
    jacp = np.zeros((3, model.nv), dtype=np.float64)
    jacr = np.zeros((3, model.nv), dtype=np.float64)

    def jacobian_fn(q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64).reshape(-1)
        scratch.qpos[:] = 0.0
        for idx, adr in enumerate(qadr):
            scratch.qpos[adr] = float(q[idx])
        scratch.qvel[:] = 0.0
        mujoco.mj_kinematics(model, scratch)
        mujoco.mj_comPos(model, scratch)
        mujoco.mj_jacSite(model, scratch, jacp, jacr, int(site_id))
        return np.vstack([jacp[:, :6], jacr[:, :6]]).astype(np.float64)

    return jacobian_fn


def build_controller(
    kind: ControllerKind,
    ctrl_cfg: dict[str, Any],
    *,
    jacobian_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> Any:
    """Instantiate one of the reusable controller_core torque laws.

    ``jacobian_fn`` is keyword-only and optional; it is forwarded only to the
    impedance controller, which is the only family with a mechanism
    (``manipulability_cbf``) that needs a kinematic model rather than a
    per-cycle state snapshot. Every pre-existing call site is unaffected.
    """
    if kind == "torque_qp":
        return TorqueTaskQPController(TorqueTaskQPConfig.from_controller_yaml_section(ctrl_cfg))
    if kind == "hard_constraint_qp":
        return HardYConstraintQPController(HardYConstraintQPConfig.from_controller_yaml_section(ctrl_cfg))
    if kind == "x_task_yz_corridor_qp":
        return XTaskYZCorridorQPController(
            XTaskYZCorridorQPConfig.from_controller_yaml_section(ctrl_cfg),
            jacobian_fn=jacobian_fn,
        )
    if kind == "impedance":
        return XAxisCartesianImpedanceController(
            CartesianImpedanceConfig.from_controller_yaml_section(ctrl_cfg),
            jacobian_fn=jacobian_fn,
        )
    if kind == "zero_torque":
        return ZeroTorqueController()
    raise ValueError(f"Unsupported controller kind: {kind!r}")


def compute_joint_limit_proximity(model: mujoco.MjModel, q: np.ndarray, joint_ids: Sequence[int]) -> dict[str, float]:
    q = np.asarray(q, dtype=np.float64).reshape(6)
    proximity: dict[str, float] = {}
    for idx, jid in enumerate(joint_ids):
        qmin = float(model.jnt_range[jid, 0])
        qmax = float(model.jnt_range[jid, 1])
        if not np.isfinite(qmin) or not np.isfinite(qmax) or qmax <= qmin:
            continue
        dist = min(float(q[idx] - qmin), float(qmax - q[idx]))
        proximity[UR5E_JOINT_ORDER[idx]] = float(dist / max(qmax - qmin, 1e-12))
    return proximity


def build_mujoco_state(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    site_id: int,
    joint_ids: Sequence[int],
    time_s: float,
    dt_s: float,
    target_x: float,
    target_x_vel: float = 0.0,
    target_x_accel: float = 0.0,
    target_axis: float | None = None,
    target_axis_vel: float | None = None,
    target_ee_pos: np.ndarray | None = None,
    target_ee_vel: np.ndarray | None = None,
    reference_quat: np.ndarray | None = None,
    hold_current_pose: bool = False,
    transport_axis_index: int = 0,
    gravity_compensation: bool = True,
    gravity_scratch_data: mujoco.MjData | None = None,
    gravity_model: mujoco.MjModel | None = None,
    line_frame: Any = None,
    mass_model: mujoco.MjModel | None = None,
    mass_scratch_data: mujoco.MjData | None = None,
) -> MujocoUR5eState:
    # ``mass_model`` (default None = historical): take the controller-facing joint-space mass matrix from THIS
    # model (a NOMINAL copy of the plant) evaluated at the plant's current qpos, instead of from ``model``. Used
    # by simulation.arm_model_overlay when extra armature is added to the plant only (the real controller's
    # mass matrix is a nominal local model). ``mass_scratch_data`` (optional) is a reusable MjData of ``mass_model``.
    # ``line_frame`` (default None = historical): a ``controller_core.line_frame.LineFrame``; the
    # Cartesian parts of the state are then expressed in it (targets are the caller's, in the same frame).
    # ``gravity_model`` (default None = historical): evaluate the gravity feedforward on THIS model
    # (the nominal one) instead of ``model`` (the plant). Same joint/hinge positions, so a payload
    # perturbation applied to the plant only is NOT seen by the feedforward. ``gravity_scratch_data``
    # must then be an MjData of ``gravity_model``.
    q = np.zeros(6, dtype=np.float64)
    qd = np.zeros(6, dtype=np.float64)
    for idx, jid in enumerate(joint_ids):
        qadr = int(model.jnt_qposadr[jid])
        vadr = int(model.jnt_dofadr[jid])
        q[idx] = float(data.qpos[qadr])
        qd[idx] = float(data.qvel[vadr])

    mujoco.mj_forward(model, data)
    ee_pos = np.asarray(data.site_xpos[site_id], dtype=np.float64).copy()
    ee_rot = np.asarray(data.site_xmat[site_id], dtype=np.float64).reshape(3, 3).copy()
    ee_quat = rotmat_to_quat(ee_rot)
    jacp = np.zeros((3, model.nv), dtype=np.float64)
    jacr = np.zeros((3, model.nv), dtype=np.float64)
    mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
    jacobian = np.vstack([jacp[:, :6], jacr[:, :6]]).astype(np.float64)
    ee_lin_vel = jacp[:, :6] @ qd
    ee_ang_vel = jacr[:, :6] @ qd
    ee_pos_base = None
    if line_frame is not None:
        ee_pos_base = ee_pos.copy()
        ee_pos = line_frame.pos_to_line(ee_pos)
        ee_quat = line_frame.quat_to_line(ee_quat)
        jacobian = line_frame.jacobian_to_line(jacobian)
        ee_lin_vel = line_frame.vec_to_line(ee_lin_vel)
        ee_ang_vel = line_frame.vec_to_line(ee_ang_vel)
    # gravity_scratch_data lets a hot-loop caller (e.g. GainSchedulingEnv,
    # called twice per RL training step, or the single-run experiment
    # engine's per-step loop) reuse one persistent scratch MjData instead of
    # compute_gravity_torque allocating (and mj_forward/mj_inverse-ing) a
    # brand new mujoco.MjData every call -- measured ~11-12x per-call speedup
    # (~0.70ms -> ~0.06ms on this model), see
    # docs/status/performance_audit_2026-07-29.md. Default None preserves the
    # exact previous behavior (a fresh scratch allocated inside
    # compute_gravity_torque every call) for any caller that doesn't opt in.
    gravity_torque = (
        compute_gravity_torque(model if gravity_model is None else gravity_model, data, joint_ids,
                               scratch_data=gravity_scratch_data)
        if gravity_compensation
        else None
    )
    if mass_model is None:
        mass_full = expand_mass_matrix(model, data)
    else:
        _md = mass_scratch_data if mass_scratch_data is not None else mujoco.MjData(mass_model)
        _md.qpos[:] = data.qpos
        mujoco.mj_forward(mass_model, _md)
        mass_full = expand_mass_matrix(mass_model, _md)
    mass_matrix = mass_full[:6, :6].copy()
    return MujocoUR5eState(
        time_s=float(time_s),
        dt_s=float(dt_s),
        q=q,
        qd=qd,
        ee_pos=ee_pos,
        ee_quat=ee_quat,
        ee_lin_vel=ee_lin_vel,
        ee_ang_vel=ee_ang_vel,
        jacobian=jacobian,
        gravity_torque=gravity_torque,
        gravity_model_kind="live" if gravity_model is None else "nominal",
        mass_matrix=mass_matrix,
        target_x=float(target_x),
        target_x_vel=float(target_x_vel),
        target_x_accel=float(target_x_accel),
        target_axis=None if target_axis is None else float(target_axis),
        target_axis_vel=None if target_axis_vel is None else float(target_axis_vel),
        target_ee_pos=None if target_ee_pos is None else np.asarray(target_ee_pos, dtype=np.float64).reshape(3),
        target_ee_vel=None if target_ee_vel is None else np.asarray(target_ee_vel, dtype=np.float64).reshape(3),
        reference_quat=None if reference_quat is None else np.asarray(reference_quat, dtype=np.float64).reshape(4),
        hold_current_pose=bool(hold_current_pose),
        transport_axis_index=int(transport_axis_index),
        ee_pos_base=ee_pos_base,
    )


class MujocoUR5eTorqueAdapter:
    """Adapter that turns MuJoCo state into clipped torque commands.

    The adapter is intentionally thin:
    - it constructs the canonical controller_core state dict,
    - calls a reusable controller_core controller,
    - low-pass filters / slew-rate limits the raw torque,
    - saturates to the configured torque limits,
    - and computes safety diagnostics.
    """

    def __init__(
        self,
        *,
        model: mujoco.MjModel,
        site_id: int,
        joint_ids: Sequence[int],
        controller: Any,
        config: MujocoUR5eTorqueAdapterConfig,
        safety_cfg: ImpedanceSafetyConfig | None = None,
    ) -> None:
        self.model = model
        self.site_id = int(site_id)
        self.joint_ids = list(joint_ids)
        self.controller = controller
        self.cfg = config
        self.cfg.validate()
        self.torque_limit_nm = np.asarray(self.cfg.torque_limit_nm, dtype=np.float64).reshape(6)
        self.rate_limit_nm_per_sec = np.asarray(self.cfg.rate_limit_nm_per_sec, dtype=np.float64).reshape(6)
        self.torque_filter = TorqueCommandFilter(6, self.cfg.lowpass_alpha, self.rate_limit_nm_per_sec)
        self.safety_monitor = ImpedanceSafetyMonitor(
            safety_cfg
            or ImpedanceSafetyConfig(
                max_abs_y_drift_m=0.03,
                max_abs_z_drift_m=0.03,
                max_abs_orthogonal_drift_m=0.03,
                max_orientation_error_rad=0.35,
                max_joint_velocity_radps=3.0,
            )
        )
        self._gravity_scratch = mujoco.MjData(model)
        self._pin_dynamics = None
        self._initialized = False
        self._initial_pos: np.ndarray | None = None
        self._initial_quat: np.ndarray | None = None
        self._prev_tau: np.ndarray | None = None
        # Opt-in actuation delay (control steps) on the CONTROLLER torque only;
        # gravity/coriolis terms stay live (real directTorque: PolyScope adds
        # gravity itself). 0 = byte-identical legacy behavior.
        self.actuation_delay_steps: int = 0
        self._delay_fifo: list[np.ndarray] = []
        # Opt-in extra workspace-volume points (e.g. the pendulum tip). Called as
        # ``fn(state) -> (points: dict[name, xyz], radii: dict[name, float] | None)``
        # each cycle and handed to ``ImpedanceSafetyMonitor.check``. None = legacy
        # behavior (TCP only), byte-identical.
        self.extra_points_fn = None
        # Opt-in FK body/tool point set (controller_core.workspace_points.WorkspacePointModel
        # .point_set) REPLACING the default TCP point: ``fn(state) -> WorkspacePointSet``. The same
        # point code the real loops use. Mutually exclusive with extra_points_fn. None = legacy.
        self.workspace_points_fn = None
        # Task-frame drift checking. All three default to None, which is the
        # historical world-frame guard behavior, byte-for-byte.
        self._task_rotation: np.ndarray | None = None
        self._tracked_axes: Sequence[int] | None = None
        self._task_rotation_fn: Callable[[MujocoUR5eState], np.ndarray] | None = None
        # Line frame (set by build_initial_state_and_adapter when controller.line_frame is enabled);
        # callers building later states pass ``line_frame=adapter.line_frame``. None = off.
        self.line_frame: Any = None
        self.line_frame_record: dict[str, Any] | None = None

    def configure_task_frame(
        self,
        *,
        task_rotation: np.ndarray | None = None,
        tracked_axes: Sequence[int] | None = None,
        task_rotation_fn: Callable[[MujocoUR5eState], np.ndarray] | None = None,
    ) -> None:
        """Resolve the drift guard in a task frame instead of world axes.

        ``task_rotation`` is a fixed 3x3 whose columns are the task axes in
        world; ``task_rotation_fn`` instead returns that matrix per cycle, for
        a LIVE frame that follows the tool as it rotates. Supplying the live
        form is sound because ``ImpedanceSafetyMonitor`` keeps its origin in
        WORLD and rotates the displacement (``R.T @ (p - p0)``) rather than
        storing a rotated origin -- so R may change between cycles without
        ever comparing two different projections. Rotating the *state* before
        handing it to the monitor does NOT have that property and manufactures
        spurious drift as the frame turns.

        ``tracked_axes`` names every axis the controller actively commands;
        those are exempt from the drift check. It must contain the move axis
        and cannot name all three (that would disable the guard outright) --
        both rejected loudly by ``validated_tracked_axes``.

        Call before ``reset()``. Must not be used to widen what the guard
        checks: the threshold and the number of checked components are
        unchanged, only the axes they resolve onto.
        """
        if task_rotation is not None and task_rotation_fn is not None:
            raise ValueError(
                "pass task_rotation OR task_rotation_fn, not both -- a fixed and "
                "a live frame cannot both define the guard's axes"
            )
        self._task_rotation = (
            None if task_rotation is None else validated_task_rotation(task_rotation)
        )
        self._tracked_axes = tracked_axes
        self._task_rotation_fn = task_rotation_fn

    def reset(self, state: MujocoUR5eState) -> None:
        self.torque_filter.reset()
        robot_state = state.as_robot_state()
        if hasattr(self.controller, "reset_from_state"):
            self.controller.reset_from_state(robot_state)
        self.safety_monitor.reset()
        rot0 = (
            self._task_rotation_fn(state)
            if self._task_rotation_fn is not None
            else self._task_rotation
        )
        self.safety_monitor.set_initial_position(
            np.asarray(state.ee_pos, dtype=np.float64).reshape(3),
            self.cfg.transport_axis_index,
            task_rotation=rot0,
            tracked_axes=self._tracked_axes,
        )
        self._initial_pos = np.asarray(state.ee_pos, dtype=np.float64).reshape(3).copy()
        self._initial_quat = np.asarray(state.ee_quat, dtype=np.float64).reshape(4).copy()
        self._prev_tau = np.zeros(6, dtype=np.float64)
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized

    def _controller_step(self, state: MujocoUR5eState) -> tuple[np.ndarray, dict[str, Any]]:
        robot_state = state.as_robot_state()
        if not self._initialized:
            self.reset(state)
        output = self.controller.compute(robot_state)
        tau = np.asarray(getattr(output, "tau"), dtype=np.float64).reshape(6)
        controller_diag = {
            "controller_kind": type(self.controller).__name__,
            "controller_output": output.as_dict() if hasattr(output, "as_dict") else dict(vars(output)),
        }
        return tau, controller_diag

    def shape_torque(
        self,
        tau_raw: np.ndarray,
        *,
        dt_s: float,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        tau_raw = np.asarray(tau_raw, dtype=np.float64).reshape(6)
        tau_filtered, filter_diag = self.torque_filter.apply_with_diagnostics(tau_raw, dt_s)
        tau_clipped = np.clip(tau_filtered, -self.torque_limit_nm, +self.torque_limit_nm)
        saturated = np.abs(tau_clipped - tau_filtered) > 1e-9
        diag = {
            "tau_raw": tau_raw.tolist(),
            "tau_filtered": tau_filtered.tolist(),
            "tau_clipped": tau_clipped.tolist(),
            "tau_saturated": saturated.tolist(),
            "torque_saturation_fraction": float(np.mean(np.abs(tau_clipped) / np.maximum(self.torque_limit_nm, 1e-12))),
            "torque_clip_fraction": float(np.mean(saturated.astype(np.float64))),
            "filter": filter_diag,
        }
        return tau_clipped, diag

    def _gravity_torque(self, state: MujocoUR5eState) -> np.ndarray:
        if self.cfg.gravity_mode != "gravity_comp":
            return np.zeros(6, dtype=np.float64)
        if (self.cfg.gravity_feedforward_model == "nominal"
                and getattr(state, "gravity_model_kind", "live") != "nominal"):
            raise ValueError(
                "gravity_feedforward_model='nominal' but the state's gravity_torque was not built from a "
                "nominal model (pass gravity_model= to build_mujoco_state); refusing to fall back to live")
        if state.gravity_torque is not None:
            return np.asarray(state.gravity_torque, dtype=np.float64).reshape(6)
        q = np.asarray(state.q, dtype=np.float64).reshape(6)
        if self.cfg.gravity_source == "pinocchio":
            return self._pinocchio_dynamics().gravity(q)
        return compute_gravity_torque(self.model, q, self.joint_ids, scratch_data=self._gravity_scratch)

    def _pinocchio_dynamics(self):
        if self._pin_dynamics is None:
            from controller_core.model_dynamics import PinocchioUR5eDynamics

            self._pin_dynamics = PinocchioUR5eDynamics()
        return self._pin_dynamics

    def _coriolis_torque(self, state: MujocoUR5eState) -> np.ndarray:
        if not self.cfg.coriolis_feedforward or self.cfg.gravity_mode != "gravity_comp":
            return np.zeros(6, dtype=np.float64)
        q = np.asarray(state.q, dtype=np.float64).reshape(6)
        qd = np.asarray(state.qd, dtype=np.float64).reshape(6)
        if self.cfg.gravity_source == "pinocchio":
            return self._pinocchio_dynamics().coriolis(q, qd)
        # MuJoCo-native: C(q,qd)qd = qfrc_bias(q,qd) - qfrc_bias(q,0), on scratch data.
        scratch = self._gravity_scratch
        scratch.qpos[:] = 0.0
        scratch.qpos[: q.shape[0]] = q
        scratch.qvel[:] = 0.0
        scratch.qvel[: qd.shape[0]] = qd
        mujoco.mj_forward(self.model, scratch)
        bias_live = np.asarray(scratch.qfrc_bias, dtype=np.float64)[:6].copy()
        scratch.qvel[:] = 0.0
        mujoco.mj_forward(self.model, scratch)
        bias_static = np.asarray(scratch.qfrc_bias, dtype=np.float64)[:6].copy()
        return bias_live - bias_static

    def apply_torque_components(
        self,
        *,
        state: MujocoUR5eState,
        tau_controller: np.ndarray,
        controller_diag: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if not self._initialized:
            self.reset(state)
        tau_controller = np.asarray(tau_controller, dtype=np.float64).reshape(6)
        tau_controller_clipped = np.clip(tau_controller, -self.torque_limit_nm, +self.torque_limit_nm)
        controller_saturated = np.abs(tau_controller_clipped - tau_controller) > 1e-9
        tau_gravity = self._gravity_torque(state)
        tau_coriolis = self._coriolis_torque(state)
        tau_applied = tau_controller + tau_gravity + tau_coriolis
        tau, torque_diag = self.shape_torque(tau_applied, dt_s=state.dt_s)
        axis_idx = int(np.clip(self.cfg.transport_axis_index, 0, 2))
        axis_err = float(state.target_x - state.ee_pos[axis_idx]) if axis_idx == 0 else (
            float((state.target_axis if state.target_axis is not None else state.target_x) - state.ee_pos[axis_idx])
        )
        axis_target_vel = float(state.target_x_vel) if axis_idx == 0 else (
            float(state.target_axis_vel if state.target_axis_vel is not None else state.target_x_vel)
        )
        orient_err_vec = orientation_error_vec_wxyz(self._initial_quat if self._initial_quat is not None else state.ee_quat, state.ee_quat)
        extra_points, point_radii = (
            self.extra_points_fn(state) if self.extra_points_fn is not None else (None, None)
        )
        safety = self.safety_monitor.check(
            state.as_robot_state(),
            axis_error=axis_err,
            orientation_error_norm=float(np.linalg.norm(orient_err_vec)),
            axis_target_moving=bool(abs(axis_target_vel) > 1e-9),
            # Live frame only when one was configured; None reuses whatever
            # set_initial_position captured (a fixed frame, or world).
            task_rotation=(
                self._task_rotation_fn(state)
                if self._task_rotation_fn is not None
                else None
            ),
            extra_points=extra_points,
            point_radii=point_radii,
            workspace_points=(self.workspace_points_fn(state) if self.workspace_points_fn is not None else None),
        )
        diag = {
            **(controller_diag or {}),
            **torque_diag,
            "gravity_mode": self.cfg.gravity_mode,
            "gravity_mode_used": self.cfg.gravity_mode,
            "gravity_source": self.cfg.gravity_source,
            "gravity_compensation_active": bool(self.cfg.gravity_mode == "gravity_comp"),
            "raw_mode_used": bool(self.cfg.gravity_mode == "raw"),
            "tau_controller": tau_controller.tolist(),
            "tau_controller_clipped": tau_controller_clipped.tolist(),
            "tau_controller_saturated": controller_saturated.tolist(),
            "tau_controller_clip_fraction": float(np.mean(controller_saturated.astype(np.float64))),
            "controller_torque_clip_fraction": float(np.mean(controller_saturated.astype(np.float64))),
            "tau_gravity": tau_gravity.tolist(),
            "tau_coriolis": tau_coriolis.tolist(),
            "coriolis_feedforward_active": bool(self.cfg.coriolis_feedforward and self.cfg.gravity_mode == "gravity_comp"),
            "tau_applied": tau_applied.tolist(),
            "tau_applied_clipped": tau.tolist(),
            "tau_raw": tau_controller.tolist(),
            "tau_filtered": torque_diag["tau_filtered"],
            "tau_clipped": torque_diag["tau_clipped"],
            "tau": tau.tolist(),
            "safety_ok": bool(safety.ok),
            "safety_reason": safety.reason,
            "safety_advisory_reason": safety.advisory_reason,
            "guard_profile": safety.guard_profile,
            "workspace_min_clearance_m": safety.workspace_min_clearance_m,
            "axis_error": float(axis_err),
            "orientation_error_norm": float(np.linalg.norm(orient_err_vec)),
            "tau_applied_clip_fraction": float(torque_diag["torque_clip_fraction"]),
            "applied_torque_clip_fraction": float(torque_diag["torque_clip_fraction"]),
        }
        self._prev_tau = tau.copy()
        return tau, diag

    def step(
        self,
        *,
        state: MujocoUR5eState,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if not self._initialized:
            self.reset(state)
        tau_controller, controller_diag = self._controller_step(state)
        n_delay = int(self.actuation_delay_steps)
        if n_delay > 0:
            # FIFO: torque computed at step k is applied at step k+N; zeros
            # (i.e. gravity-only hold) for the first N steps.
            if not self._delay_fifo:
                self._delay_fifo = [np.zeros(6, dtype=np.float64) for _ in range(n_delay)]
            self._delay_fifo.append(np.asarray(tau_controller, dtype=np.float64).reshape(6).copy())
            tau_applied_ctrl = self._delay_fifo.pop(0)
            tau, diag = self.apply_torque_components(state=state, tau_controller=tau_applied_ctrl, controller_diag=controller_diag)
            diag["tau_controller_commanded"] = np.asarray(tau_controller, dtype=np.float64).reshape(6).tolist()
            diag["actuation_delay_steps"] = n_delay
            return tau, diag
        return self.apply_torque_components(state=state, tau_controller=tau_controller, controller_diag=controller_diag)


def compute_reward_terms(
    *,
    state: MujocoUR5eState,
    tau: np.ndarray,
    tau_prev: np.ndarray | None,
    reward_cfg: dict[str, Any],
    axis_idx: int = 0,
) -> dict[str, float]:
    tau = np.asarray(tau, dtype=np.float64).reshape(6)
    tau_prev = np.zeros(6, dtype=np.float64) if tau_prev is None else np.asarray(tau_prev, dtype=np.float64).reshape(6)
    ee = np.asarray(state.ee_pos, dtype=np.float64).reshape(3)
    ee_vel = np.asarray(state.ee_lin_vel, dtype=np.float64).reshape(3)
    quat = np.asarray(state.ee_quat, dtype=np.float64).reshape(4)
    quat_ref = np.asarray(state.reference_quat, dtype=np.float64).reshape(4) if state.reference_quat is not None else quat
    orient_err = float(np.linalg.norm(orientation_error_vec_wxyz(quat_ref, quat)))
    axis_idx = int(np.clip(axis_idx, 0, 2))
    target_ee = (
        np.asarray(state.target_ee_pos, dtype=np.float64).reshape(3)
        if state.target_ee_pos is not None
        else np.array(
            [
                float(state.target_x),
                float(ee[1]),
                float(ee[2]),
            ],
            dtype=np.float64,
        )
    )
    target_axis = float(target_ee[axis_idx])
    axis_err = abs(float(target_axis - ee[axis_idx]))
    reward = float(reward_cfg.get("alive_bonus", 0.0))
    reward -= float(reward_cfg.get("x_hold_weight", 0.0)) * abs(float(target_ee[0] - ee[0]))
    reward -= float(reward_cfg.get("y_hold_weight", 0.0)) * abs(float(target_ee[1] - ee[1]))
    reward -= float(reward_cfg.get("z_hold_weight", 0.0)) * abs(float(target_ee[2] - ee[2]))
    reward -= float(reward_cfg.get("orientation_weight", 0.0)) * orient_err
    reward -= float(reward_cfg.get("torque_smooth_weight", 0.0)) * float(np.sum((tau - tau_prev) ** 2))
    return {
        "reward": reward,
        "axis_error": axis_err,
        "orientation_error_norm": orient_err,
        "abs_tau_sum": float(np.sum(np.abs(tau))),
        "tau_delta_norm": float(np.linalg.norm(tau - tau_prev)),
        "ee_speed_norm": float(np.linalg.norm(ee_vel)),
    }


def write_trace_plot(trace_rows: Sequence[dict[str, Any]], output_path: str | Path) -> Path:
    """Write a simple multi-panel plot for q, qd, and torque traces."""
    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not trace_rows:
        raise ValueError("trace_rows is empty")

    t = np.array([float(r["time_s"]) for r in trace_rows], dtype=np.float64)
    q = np.array([r["q"] for r in trace_rows], dtype=np.float64)
    qd = np.array([r["qd"] for r in trace_rows], dtype=np.float64)
    tau_raw = np.array([r["tau_raw"] for r in trace_rows], dtype=np.float64)
    tau = np.array([r["tau"] for r in trace_rows], dtype=np.float64)
    axis_err = np.array([float(r.get("axis_error", 0.0)) for r in trace_rows], dtype=np.float64)

    fig, axes = plt.subplots(5, 1, figsize=(12, 14), sharex=True)
    for i in range(6):
        axes[0].plot(t, q[:, i], label=UR5E_JOINT_ORDER[i])
    axes[0].set_ylabel("q [rad]")
    axes[0].legend(ncol=3, fontsize=8)

    for i in range(6):
        axes[1].plot(t, qd[:, i], label=UR5E_JOINT_ORDER[i])
    axes[1].set_ylabel("qd [rad/s]")

    for i in range(6):
        axes[2].plot(t, tau_raw[:, i], label=f"raw {UR5E_JOINT_ORDER[i]}")
    axes[2].set_ylabel("tau raw [Nm]")

    for i in range(6):
        axes[3].plot(t, tau[:, i], label=f"clipped {UR5E_JOINT_ORDER[i]}")
    axes[3].set_ylabel("tau clipped [Nm]")

    axes[4].plot(t, axis_err, color="tab:red")
    axes[4].set_ylabel("axis error [m]")
    axes[4].set_xlabel("time [s]")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


# ---------------------------------------------------------------------------
# Shared rollout-construction helpers.
#
# Moved verbatim (behavior-preserving, see
# tests/mujoco/test_ur5e_mujoco_torque_experiments_refactor_parity.py) from
# tools/ur5e_mujoco_torque_experiments.py so a second in-process consumer (the
# RL gain-scheduling Gymnasium env under rl_gain_scheduling/) can build an
# initial rollout state without subprocessing that CLI script. That script
# remains the sole owner of the actual per-step loop / trace-row schema /
# diagnostic-mode branching -- only the pure trajectory-target math and the
# initial-state/adapter/start-pose construction moved here.
# ---------------------------------------------------------------------------


def accel_duration_displacement(profile: str, target_accel_mps2: float, move_duration_s: float) -> float:
    """Closed-form total displacement for the accel/duration-driven profiles
    below, for callers that need to know the resulting delta upfront (e.g.
    to log/score it as `target_x_delta_m` alongside the existing
    dx-driven profiles, even though dx is an OUTPUT here, not an input)."""
    a = float(target_accel_mps2)
    t = max(float(move_duration_s), 1.0e-9)
    if profile == "accel_duration_triangular":
        return a * t * t / 4.0
    if profile == "accel_duration_scurve":
        return a * t * t / (2.0 * np.pi)
    raise ValueError(f"Unsupported accel/duration profile: {profile!r}")


OSC_MAX_AMPLITUDE_M = 0.30
OSC_MIN_PERIOD_S = 0.4
OSC_MIN_CYCLES = 2
OSC_MAX_CYCLES = 10
OSC_MIN_HOLD_AFTER_S = 0.5
OSC_CYLINDER_MARGIN_M = 0.05


def validate_oscillate_params(
    amplitude_m: float | None,
    period_s: float | None,
    cycles: int | None,
    duration_s: float | None = None,
) -> tuple[float, float, int]:
    """Validate the ``oscillate`` profile parameters (raises ``ValueError``); returns (A, T, N)."""
    if amplitude_m is None or period_s is None or cycles is None:
        raise ValueError("oscillate requires osc_amplitude_m, osc_period_s and osc_cycles")
    a, t = float(amplitude_m), float(period_s)
    if isinstance(cycles, bool) or float(cycles) != int(cycles):
        raise ValueError(f"osc_cycles must be an integer; got {cycles!r}")
    n = int(cycles)
    if not np.isfinite(a) or not (0.0 < a <= OSC_MAX_AMPLITUDE_M):
        raise ValueError(f"osc_amplitude_m must be in (0, {OSC_MAX_AMPLITUDE_M}]; got {amplitude_m!r}")
    if not np.isfinite(t) or t < OSC_MIN_PERIOD_S:
        raise ValueError(f"osc_period_s must be >= {OSC_MIN_PERIOD_S}; got {period_s!r}")
    if not (OSC_MIN_CYCLES <= n <= OSC_MAX_CYCLES):
        raise ValueError(f"osc_cycles must be an integer in [{OSC_MIN_CYCLES}, {OSC_MAX_CYCLES}]; got {cycles!r}")
    if duration_s is not None and float(duration_s) < n * t + OSC_MIN_HOLD_AFTER_S - 1.0e-9:
        raise ValueError(
            f"oscillate needs duration >= osc_cycles*osc_period_s + {OSC_MIN_HOLD_AFTER_S} s "
            f"= {n * t + OSC_MIN_HOLD_AFTER_S:.3f} s; got {float(duration_s):.3f} s"
        )
    return a, t, n


def _osc_envelope(t_s: float, period_s: float, cycles: int) -> tuple[float, float, float]:
    """Raised-cosine envelope w(t) and its first/second derivatives: 0->1 over the first period,
    1->0 over the last; w and w' are continuous (w'(0)=w'(N*T)=0). Zero outside [0, N*T]."""
    t_end = cycles * period_s
    if t_s <= 0.0 or t_s >= t_end:
        return 0.0, 0.0, 0.0
    u = np.pi / period_s
    if t_s < period_s:
        c, s = np.cos(u * t_s), np.sin(u * t_s)
        return 0.5 * (1.0 - c), 0.5 * u * s, 0.5 * u * u * c
    if t_s > t_end - period_s:
        tau = t_s - (t_end - period_s)
        c, s = np.cos(u * tau), np.sin(u * tau)
        return 0.5 * (1.0 + c), -0.5 * u * s, -0.5 * u * u * c
    return 1.0, 0.0, 0.0


def oscillate_state(t_s: float, amplitude_m: float, period_s: float, cycles: int) -> tuple[float, float, float]:
    """(x - x0, xdot, xddot) of x - x0 = A*w(t)*sin(2*pi*t/T) on [0, N*T]; zero after."""
    t_s = float(t_s)
    if t_s <= 0.0 or t_s >= cycles * period_s:
        return 0.0, 0.0, 0.0
    om = 2.0 * np.pi / period_s
    w, w1, w2 = _osc_envelope(t_s, period_s, cycles)
    s, c = np.sin(om * t_s), np.cos(om * t_s)
    x = amplitude_m * w * s
    v = amplitude_m * (w1 * s + w * om * c)
    a = amplitude_m * (w2 * s + 2.0 * w1 * om * c - w * om * om * s)
    return float(x), float(v), float(a)


def oscillate_plan(amplitude_m: float, period_s: float, cycles: int, samples_per_s: float = 2000.0) -> dict[str, float]:
    """Peak commanded |x|, |v|, |a| (including the envelope) by dense sampling of the analytic profile."""
    ts = np.arange(0.0, cycles * period_s, 1.0 / samples_per_s)
    st = np.array([oscillate_state(t, amplitude_m, period_s, cycles) for t in ts])
    om = 2.0 * np.pi / period_s
    return {
        "amplitude_m": float(amplitude_m),
        "period_s": float(period_s),
        "cycles": int(cycles),
        "peak_abs_x_m": float(np.max(np.abs(st[:, 0]))),
        "peak_abs_v_mps": float(np.max(np.abs(st[:, 1]))),
        "peak_abs_a_mps2": float(np.max(np.abs(st[:, 2]))),
        "nominal_peak_speed_mps": float(amplitude_m * om),
        "active_duration_s": float(cycles * period_s),
    }


def check_oscillate_plan_against_limits(
    plan: dict[str, float],
    *,
    max_tcp_speed_mps: float,
    max_tcp_accel_mps2: float,
    cylinder_half_length_m: float | None = None,
) -> None:
    """Refuse (``ValueError``) a plan whose peak speed exceeds max_tcp_speed/1.5, whose peak accel
    exceeds max_tcp_accel, or whose amplitude exceeds the X-line cylinder half length - 5 cm."""
    if plan["peak_abs_v_mps"] > float(max_tcp_speed_mps) / 1.5:
        raise ValueError(
            f"oscillate refused: planned peak speed {plan['peak_abs_v_mps']:.4f} m/s > "
            f"max_tcp_speed {float(max_tcp_speed_mps):.4f} / 1.5 = {float(max_tcp_speed_mps) / 1.5:.4f} m/s"
        )
    if plan["peak_abs_a_mps2"] > float(max_tcp_accel_mps2):
        raise ValueError(
            f"oscillate refused: planned peak accel {plan['peak_abs_a_mps2']:.4f} m/s^2 > "
            f"max_tcp_accel {float(max_tcp_accel_mps2):.4f} m/s^2"
        )
    if cylinder_half_length_m is not None:
        lim = float(cylinder_half_length_m) - OSC_CYLINDER_MARGIN_M
        if plan["peak_abs_x_m"] > lim:
            raise ValueError(
                f"oscillate refused: amplitude {plan['peak_abs_x_m']:.4f} m exceeds the X-line cylinder half "
                f"length {float(cylinder_half_length_m):.3f} m minus {OSC_CYLINDER_MARGIN_M} m = {lim:.3f} m"
            )


def summarize_oscillation_trace(
    rows: Sequence[Mapping[str, Any]], x0: float, axis_index: int, plan: dict[str, float]
) -> dict[str, Any]:
    """Planned parameters/peaks plus achieved peak excursion each side of x0 (trace ``ee_pos`` axis)."""
    xs = np.asarray([float(r["ee_pos"][axis_index]) - float(x0) for r in rows], dtype=np.float64)
    out: dict[str, Any] = {
        "osc_amplitude_m": plan["amplitude_m"],
        "osc_period_s": plan["period_s"],
        "osc_cycles": plan["cycles"],
        "osc_commanded_peak_abs_x_m": plan["peak_abs_x_m"],
        "osc_commanded_peak_abs_v_mps": plan["peak_abs_v_mps"],
        "osc_commanded_peak_abs_a_mps2": plan["peak_abs_a_mps2"],
    }
    if xs.size:
        out["osc_achieved_peak_plus_m"] = float(max(np.max(xs), 0.0))
        out["osc_achieved_peak_minus_m"] = float(max(-np.min(xs), 0.0))
    return out


def x_profile_target(
    profile: str,
    x0: float,
    target_x_delta: float,
    t_s: float,
    duration_s: float,
    move_duration_s: float | None = None,
    target_accel_mps2: float | None = None,
    osc_amplitude_m: float | None = None,
    osc_period_s: float | None = None,
    osc_cycles: int | None = None,
    table: LineTable | None = None,
) -> tuple[float, float]:
    duration_s = max(float(duration_s), 1.0e-9)
    a = float(np.clip(float(t_s) / duration_s, 0.0, 1.0))
    if profile == "table":
        if table is None:
            raise ValueError("table profile requires a validated LineTable")
        x_rel, x_vel, _ = table.state(t_s)
        return float(x0 + x_rel), x_vel
    if profile == "oscillate":
        amp, per, n = validate_oscillate_params(osc_amplitude_m, osc_period_s, osc_cycles)
        x_rel, x_vel, _ = oscillate_state(t_s, amp, per, n)
        return float(x0 + x_rel), x_vel
    if profile == "step":
        return float(x0 + target_x_delta), 0.0
    if profile == "ramp":
        return float(x0 + target_x_delta * a), float(target_x_delta / duration_s if t_s < duration_s else 0.0)
    if profile == "min_jerk":
        s = 10.0 * a**3 - 15.0 * a**4 + 6.0 * a**5
        ds_da = 30.0 * a**2 - 60.0 * a**3 + 30.0 * a**4
        x_vel = float(target_x_delta * ds_da / duration_s if 0.0 <= t_s < duration_s else 0.0)
        return float(x0 + target_x_delta * s), x_vel
    if profile == "min_jerk_move_hold":
        if move_duration_s is None:
            raise ValueError("min_jerk_move_hold requires move_duration_s")
        move_duration_s = max(float(move_duration_s), 1.0e-9)
        if move_duration_s > duration_s:
            raise ValueError("move_duration_s must not exceed duration_s for min_jerk_move_hold")
        if t_s <= move_duration_s:
            move_a = float(np.clip(float(t_s) / move_duration_s, 0.0, 1.0))
            s = 10.0 * move_a**3 - 15.0 * move_a**4 + 6.0 * move_a**5
            ds_da = 30.0 * move_a**2 - 60.0 * move_a**3 + 30.0 * move_a**4
            x_vel = float(target_x_delta * ds_da / move_duration_s if 0.0 <= t_s < move_duration_s else 0.0)
            return float(x0 + target_x_delta * s), x_vel
        return float(x0 + target_x_delta), 0.0
    if profile in ("accel_duration_triangular", "accel_duration_scurve"):
        # "High-level controller" entry point: caller supplies a peak
        # acceleration and a duration instead of a displacement -- the
        # low-level OSC controller is driven by the resulting x_target/
        # x_target_vel trajectory exactly as with the dx-driven profiles
        # above. Displacement is an OUTPUT (see accel_duration_displacement),
        # not an input; both variants start and end at rest (v=0 at t=0 and
        # t=move_duration_s), matching min_jerk_move_hold's move-then-hold
        # shape and calling convention (move_duration_s = the accel-active
        # window, duration_s = total run including the post-move hold).
        if target_accel_mps2 is None:
            raise ValueError(f"{profile} requires target_accel_mps2")
        if move_duration_s is None:
            raise ValueError(f"{profile} requires move_duration_s")
        move_duration_s = max(float(move_duration_s), 1.0e-9)
        if move_duration_s > duration_s:
            raise ValueError(f"move_duration_s must not exceed duration_s for {profile}")
        accel = float(target_accel_mps2)
        total_delta = accel_duration_displacement(profile, accel, move_duration_s)
        if t_s > move_duration_s:
            return float(x0 + total_delta), 0.0
        t_clamped = float(np.clip(t_s, 0.0, move_duration_s))
        if profile == "accel_duration_triangular":
            half_t = move_duration_s / 2.0
            if t_clamped <= half_t:
                x_rel = 0.5 * accel * t_clamped * t_clamped
                x_vel = accel * t_clamped
            else:
                tau = t_clamped - half_t
                x_rel = accel * move_duration_s**2 / 8.0 + accel * half_t * tau - 0.5 * accel * tau * tau
                x_vel = accel * half_t - accel * tau
            return float(x0 + x_rel), float(x_vel)
        # accel_duration_scurve: a(t) = accel * sin(2*pi*t/T) -- jerk-continuous
        # (no instantaneous acceleration jumps, unlike the triangular variant
        # above), still parameterized by only (accel, duration). Chosen
        # specifically to avoid the real TCP-acceleration-spike failure mode a
        # bang-bang accel profile risks reproducing (see AGENTS.md's 2026-07-31
        # -45deg/friction entries for real examples of that failure signature).
        omega = 2.0 * np.pi / move_duration_s
        coeff = accel * move_duration_s / (2.0 * np.pi)
        x_rel = coeff * (t_clamped - (move_duration_s / (2.0 * np.pi)) * np.sin(omega * t_clamped))
        x_vel = accel * (1.0 - np.cos(omega * t_clamped))
        return float(x0 + x_rel), float(x_vel)
    raise ValueError(f"Unsupported trajectory profile: {profile!r}")


def x_profile_accel(
    profile: str,
    target_x_delta: float,
    t_s: float,
    duration_s: float,
    move_duration_s: float | None = None,
    target_accel_mps2: float | None = None,
    osc_amplitude_m: float | None = None,
    osc_period_s: float | None = None,
    osc_cycles: int | None = None,
    table: LineTable | None = None,
) -> float:
    """Closed-form reference X acceleration for the same trajectory family as
    ``x_profile_target`` above -- added 2026-08-01 for
    ``controller_core.x_axis_cartesian_impedance.CartesianImpedanceConfig``'s
    ``acceleration_feedforward`` flag (see
    docs/status/acceleration_feedforward_2026-08-01.md).

    Deliberately a SEPARATE function rather than a third return value on
    ``x_profile_target`` itself: that function has ~15 existing call sites
    (this repo's sim experiment engine, ``hardware/position_transport.py``,
    ``rl_gain_scheduling/gain_scheduling_env.py``, three test files) that all
    unpack exactly ``x, v = x_profile_target(...)`` -- widening that tuple
    would force an unrelated edit at every one of them for a feature only two
    call sites (the sim experiment engine, ``hardware/direct_torque_transport.py``)
    actually need today. Same argument order as ``x_profile_target`` minus
    ``x0`` (acceleration has no position offset).

    Defined as the exact time-derivative of the VELOCITY ``x_profile_target``
    returns, not a fresh re-derivation from the position formula -- for
    ``min_jerk``/``min_jerk_move_hold`` those are the same thing (the shipped
    position/velocity closed forms are self-consistent). For
    ``accel_duration_scurve`` they are NOT: the shipped ``x_vel`` there is
    ``accel*(1-cos(omega*t))`` (omega = 2*pi/move_duration_s), whose own
    closed-form time-derivative is ``accel*omega*sin(omega*t)`` -- not the
    literal ``accel*sin(2*pi*t/T)`` this repo's other comments describe (that
    simpler form is the derivative of a DIFFERENT, un-shipped velocity
    profile; it differs from the one actually driving ``kd_x`` by a constant
    factor of ``move_duration_s/(2*pi)``). This function returns the
    derivative of the velocity the controller actually tracks, since that is
    what a feedforward term must be consistent with -- not the docstring
    paraphrase, and not the position formula's own (also inconsistent with
    ``x_vel`` by the same factor) true derivative. Nothing about
    ``x_profile_target`` itself is changed here.
    """
    duration_s = max(float(duration_s), 1.0e-9)
    t_s = float(t_s)
    target_x_delta = float(target_x_delta)
    if profile == "table":
        if table is None:
            raise ValueError("table profile requires a validated LineTable")
        return table.state(t_s)[2]
    if profile == "oscillate":
        amp, per, n = validate_oscillate_params(osc_amplitude_m, osc_period_s, osc_cycles)
        return oscillate_state(t_s, amp, per, n)[2]
    if profile in ("step", "ramp"):
        return 0.0
    if profile == "min_jerk":
        if not (0.0 <= t_s < duration_s):
            return 0.0
        a = float(np.clip(t_s / duration_s, 0.0, 1.0))
        d2s_da2 = 60.0 * a - 180.0 * a**2 + 120.0 * a**3
        return float(target_x_delta * d2s_da2 / (duration_s * duration_s))
    if profile == "min_jerk_move_hold":
        if move_duration_s is None:
            raise ValueError("min_jerk_move_hold requires move_duration_s")
        move_duration_s = max(float(move_duration_s), 1.0e-9)
        if move_duration_s > duration_s:
            raise ValueError("move_duration_s must not exceed duration_s for min_jerk_move_hold")
        if not (0.0 <= t_s < move_duration_s):
            return 0.0
        move_a = float(np.clip(t_s / move_duration_s, 0.0, 1.0))
        d2s_da2 = 60.0 * move_a - 180.0 * move_a**2 + 120.0 * move_a**3
        return float(target_x_delta * d2s_da2 / (move_duration_s * move_duration_s))
    if profile in ("accel_duration_triangular", "accel_duration_scurve"):
        if target_accel_mps2 is None:
            raise ValueError(f"{profile} requires target_accel_mps2")
        if move_duration_s is None:
            raise ValueError(f"{profile} requires move_duration_s")
        move_duration_s = max(float(move_duration_s), 1.0e-9)
        if move_duration_s > duration_s:
            raise ValueError(f"move_duration_s must not exceed duration_s for {profile}")
        accel = float(target_accel_mps2)
        if t_s > move_duration_s:
            return 0.0
        t_clamped = float(np.clip(t_s, 0.0, move_duration_s))
        if profile == "accel_duration_triangular":
            half_t = move_duration_s / 2.0
            return float(accel if t_clamped <= half_t else -accel)
        omega = 2.0 * np.pi / move_duration_s
        return float(accel * omega * np.sin(omega * t_clamped))
    raise ValueError(f"Unsupported trajectory profile: {profile!r}")


def coerce_start_q(start_q: Sequence[float], *, source: str) -> np.ndarray:
    arr = np.asarray(start_q, dtype=np.float64).reshape(-1)
    if arr.shape[0] != 6:
        raise ValueError(f"{source} must have 6 joint values; got {arr.shape[0]}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{source} must contain finite values")
    return arr


def resolve_start_q(mujoco_cfg: dict[str, Any], explicit: Sequence[float] | None) -> tuple[np.ndarray | None, str]:
    if explicit is not None:
        return coerce_start_q(explicit, source="--start-q-rad"), "cli"
    if mujoco_cfg.get("start_q") is not None:
        return coerce_start_q(mujoco_cfg["start_q"], source="mujoco.start_q"), "config:start_q"
    if bool(mujoco_cfg.get("use_home_qpos_as_start", False)) and mujoco_cfg.get("home_qpos") is not None:
        return coerce_start_q(mujoco_cfg["home_qpos"], source="mujoco.home_qpos"), "config:home_qpos"
    return None, "model_default"


def apply_start_q(model: mujoco.MjModel, data: mujoco.MjData, start_q: Sequence[float]) -> np.ndarray:
    q_start = coerce_start_q(start_q, source="start_q")
    data.qpos[:] = 0.0
    data.qvel[:] = 0.0
    if hasattr(data, "qacc"):
        data.qacc[:] = 0.0
    if hasattr(data, "ctrl"):
        data.ctrl[:] = 0.0
    if hasattr(data, "qfrc_applied"):
        data.qfrc_applied[:] = 0.0
    if hasattr(data, "xfrc_applied"):
        data.xfrc_applied[:] = 0.0
    data.qpos[: q_start.shape[0]] = q_start
    mujoco.mj_forward(model, data)
    return q_start


def build_initial_state_and_adapter(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    site_id: int,
    joint_ids: list[int],
    *,
    controller_cfg: dict[str, Any],
    transport_axis_index: int,
    target_x_delta: float,
    controller_kind: str,
    force_hold_current_pose: bool,
    gravity_mode: str,
    gravity_source: str = "mujoco_qfrc",
    coriolis_feedforward: bool = False,
    torque_limit_scale: float,
    gravity_scratch_data: mujoco.MjData | None = None,
    gravity_feedforward_model: str = "live",
    gravity_model: mujoco.MjModel | None = None,
    allow_line_frame: bool = False,
    time_varying_target: bool = False,
    mass_model: mujoco.MjModel | None = None,
    mass_scratch_data: mujoco.MjData | None = None,
) -> tuple["MujocoUR5eState", "MujocoUR5eTorqueAdapter"]:
    # ``allow_line_frame`` is an explicit opt-in: a caller that builds its own later states with
    # build_mujoco_state() must pass ``line_frame=adapter.line_frame`` there too, else its states would
    # silently be base-frame against line-frame references. Only callers that do (the transport rollout
    # in tools/ur5e_mujoco_torque_experiments.py) pass True; every other caller raises if the config
    # enables the line frame.
    if not allow_line_frame:
        _lf_section = (controller_cfg or {}).get("line_frame")
        if line_frame_from_section(_lf_section, (0.0, 1.0, 0.0), (1.0, 0.0))[0] is not None:
            raise ValueError(
                "controller.line_frame is enabled in the config but this caller did not opt in "
                "(allow_line_frame=True); refusing, since its later states would be base-frame against "
                "line-frame references"
            )
    mujoco.mj_forward(model, data)
    ee_pos = np.asarray(data.site_xpos[site_id], dtype=np.float64).copy()
    ee_rot = np.asarray(data.site_xmat[site_id], dtype=np.float64).reshape(3, 3).copy()
    reference_quat = rotmat_to_quat(ee_rot)
    # LINE FRAME (controller.line_frame, default off = everything below is the unchanged code path):
    # the heading comes from the START q (reach direction = cross(z, shoulder_lift axis), +X outward).
    # The state the controller sees, its targets and the drift guards are then in the line frame; the
    # workspace volume points stay in the base frame (see the adapter wiring at the end).
    line_frame, line_frame_record = line_frame_from_section(
        controller_cfg.get("line_frame"),
        np.asarray(data.xaxis[int(joint_ids[1])], dtype=np.float64).copy(),
        ee_pos[:2],
    )
    if line_frame is not None and controller_cfg.get("task_rotation") is not None:
        raise ValueError("controller.line_frame and controller.task_rotation are mutually exclusive")
    ee_pos_base0 = ee_pos.copy()
    if line_frame is not None:
        ee_pos = line_frame.pos_to_line(ee_pos)
        reference_quat = line_frame.quat_to_line(reference_quat)
    # target_x_delta is a displacement along the SELECTED transport axis, so it
    # belongs in that component -- not unconditionally in component 0. For the
    # default transport_axis_index=0 this is bit-identical to the previous
    # `target_ee_pos[0] = ee_pos[0] + target_x_delta` / `target_x=target_ee_pos[0]`.
    # For axis 1/2 the old form left the selected component at its start value,
    # so `target_axis` below (which reads that component) reported "no move".
    axis_index = int(transport_axis_index)
    target_ee_pos = ee_pos.copy()
    target_ee_pos[axis_index] = float(ee_pos[axis_index] + target_x_delta)
    state = build_mujoco_state(
        model,
        data,
        site_id=site_id,
        joint_ids=joint_ids,
        time_s=float(data.time),
        dt_s=float(model.opt.timestep),
        target_x=float(target_ee_pos[axis_index]),
        target_x_vel=0.0,
        target_axis=float(target_ee_pos[transport_axis_index]),
        target_axis_vel=0.0,
        target_ee_pos=target_ee_pos,
        target_ee_vel=np.zeros(3, dtype=np.float64),
        reference_quat=reference_quat,
        hold_current_pose=bool(
            force_hold_current_pose
            or (controller_kind == "impedance" and abs(target_x_delta) < 1e-12 and not time_varying_target)
        ),
        transport_axis_index=transport_axis_index,
        gravity_compensation=bool(gravity_mode == "gravity_comp"),
        gravity_scratch_data=gravity_scratch_data,
        gravity_model=gravity_model,
        line_frame=line_frame,
        mass_model=mass_model,
        mass_scratch_data=mass_scratch_data,
    )
    # jacobian_fn is built unconditionally (one scratch MjData; nothing is
    # evaluated unless manipulability_cbf is actually on) so that enabling the
    # flag in a YAML config is all a caller has to do -- the alternative,
    # gating construction on the flag here, would mean reading and
    # re-interpreting the controller section in two places.
    controller = build_controller(
        controller_kind,
        controller_cfg,
        jacobian_fn=make_mujoco_jacobian_fn(model, site_id, joint_ids),
    )
    adapter = MujocoUR5eTorqueAdapter(
        model=model,
        site_id=site_id,
        joint_ids=joint_ids,
        controller=controller,
        safety_cfg=build_safety_config(controller_cfg),
        config=MujocoUR5eTorqueAdapterConfig(
            controller_kind=controller_kind,
            torque_limit_nm=torque_limit_vector() * float(torque_limit_scale),
            torque_limit_scale=float(torque_limit_scale),
            rate_limit_nm_per_sec=np.array([800.0, 800.0, 800.0, 160.0, 160.0, 160.0], dtype=np.float64),
            lowpass_alpha=1.0,
            gravity_mode=str(gravity_mode),
            gravity_source=str(gravity_source),
            gravity_feedforward_model=str(gravity_feedforward_model),
            coriolis_feedforward=bool(coriolis_feedforward),
            transport_axis_index=transport_axis_index,
        ),
    )
    # DRIVE-AXIS BASIS. When a config carries controller.task_rotation, the
    # safety monitor must resolve drift in THAT basis, not in world axes --
    # otherwise the on-axis travel the run is supposed to make is counted as
    # lateral drift and the guard caps the run for doing its job. Measured at
    # ARM_Q0/wrist_2=-90: the in-plane drive axis is [0.702 0.713 0], so 0.713
    # of every metre travelled lands in world Y; against the 0.06 m world-Y
    # guard that caps useful travel at 0.084 m, and an LQR catch from the
    # swing-up's own arrival needs more than that -- measured to fail at
    # dX=0.070/dY=0.059 identically for a_max in {9.6, 14, 20, 30}, i.e. the
    # guard, not the actuation, was the constraint.
    #
    # This lives HERE, in the shared builder, because all three pendulum tools
    # (energy shaping, two-phase, LQR cascade) construct their adapter through
    # it. Wiring it at one call site only is how the two-phase tool ended up
    # able to drive world X and nothing else.
    #
    # Absent from a config => rotation is None => byte-identical behavior.
    _task_rot = controller_cfg.get("task_rotation")
    if _task_rot is not None:
        adapter.configure_task_frame(
            task_rotation=np.asarray(_task_rot, dtype=np.float64).reshape(3, 3),
            tracked_axes=controller_cfg.get("safety_tracked_axes"),
        )
    adapter.reset(state)
    # Workspace volume. adapter.reset() cleared any x_line_cylinder anchor, so anchor it NOW on the
    # measured start tool point (BASE frame), with the line heading when the line frame is on. Without
    # this the sim refused an x_line_cylinder ("not anchored") that the real loops anchor at start.
    # Lab planes are never rotated. With the line frame on, the points the volume checks stay base-frame.
    _volume = getattr(adapter.safety_monitor.cfg, "workspace_volume", None)
    if isinstance(_volume, XLineCylinderVolume):
        anchor_volume_from_points(
            _volume, {"tcp": ee_pos_base0}, force=True,
            heading_rad=None if line_frame is None else line_frame.heading_rad,
        )
    if line_frame is not None:
        adapter.line_frame = line_frame
        adapter.line_frame_record = line_frame_record
        adapter.workspace_points_fn = lambda st: {"tcp": st.ee_pos_base if st.ee_pos_base is not None else st.ee_pos}
    if _task_rot is not None and getattr(adapter.safety_monitor, "task_rotation", None) is None:
        # configure_task_frame's contract is "call before reset()", and reset()
        # is what hands the basis to set_initial_position. Assert the monitor
        # actually took it: a silent no-op here reproduces the unrotated numbers
        # exactly, which is indistinguishable from "the rotation did not help".
        raise RuntimeError(
            "controller.task_rotation is set but the safety monitor is still "
            "resolving drift in WORLD axes."
        )
    return state, adapter
