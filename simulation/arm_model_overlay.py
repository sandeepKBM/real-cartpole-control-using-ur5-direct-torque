"""Opt-in, named arm-model overlay for the MuJoCo torque sim (sim-to-real fit of the ARM).

SIM ONLY. Nothing here touches hardware.

An overlay changes the PLANT (``MjModel``) after it is loaded -- never the XML on disk, never an
existing config -- so every default code path is byte-identical when no overlay is passed:

* ``frictionloss_scale`` / ``damping_scale`` : per-joint multipliers of ``dof_frictionloss`` /
  ``dof_damping`` (joint name -> scale, joints not named stay at 1.0);
* ``armature_add`` : per-joint ADDITION to ``dof_armature`` in kg m^2 (reflected rotor inertia);
* ``actuation_delay_steps`` : pure delay (control steps) on the CONTROLLER torque, applied by the
  existing ``MujocoUR5eTorqueAdapter`` FIFO (gravity/coriolis terms stay live, like real
  ``directTorque`` where PolyScope adds gravity itself).

Armature note: the controller is given the NOMINAL mass matrix (the model as loaded, before the
overlay) whenever any ``armature_add`` is non-zero -- the real controller's mass matrix is a local
nominal model that cannot know the plant's extra reflected inertia. ``needs_nominal_mass()`` tells the
caller. Delay and friction/damping changes never touch forward kinematics, so an overlay is allowed
together with ``controller.line_frame`` (the FK-perturbing ``--noise-level`` proxy is still refused).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import mujoco
import numpy as np

#: Arm joints an overlay may address (the MJCF joint names of assets/ur5e_torque/ur5e_torque.xml).
ARM_JOINT_NAMES = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)
MAX_DELAY_STEPS = 50  # ASSUMED sanity ceiling (0.1 s at 2 ms); the fit searches 0-10.
_SCALE_KEYS = ("frictionloss_scale", "damping_scale")
_ALLOWED_KEYS = _SCALE_KEYS + ("armature_add", "actuation_delay_steps", "provenance", "name")


@dataclass(frozen=True)
class ArmModelOverlay:
    frictionloss_scale: dict[str, float] = field(default_factory=dict)
    damping_scale: dict[str, float] = field(default_factory=dict)
    armature_add: dict[str, float] = field(default_factory=dict)
    actuation_delay_steps: int = 0
    name: str = "unnamed"

    def needs_nominal_mass(self) -> bool:
        return any(abs(float(v)) > 0.0 for v in self.armature_add.values())

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "frictionloss_scale": dict(self.frictionloss_scale),
            "damping_scale": dict(self.damping_scale),
            "armature_add": dict(self.armature_add),
            "actuation_delay_steps": int(self.actuation_delay_steps),
        }


def _checked_joint_map(section: Any, key: str, *, positive: bool) -> dict[str, float]:
    if section is None:
        return {}
    if not isinstance(section, Mapping):
        raise ValueError(f"overlay[{key!r}] must be a mapping joint name -> number")
    out: dict[str, float] = {}
    for jn, val in section.items():
        if jn not in ARM_JOINT_NAMES:
            raise ValueError(f"overlay[{key!r}]: unknown joint {jn!r}; allowed {ARM_JOINT_NAMES}")
        v = float(val)
        if not np.isfinite(v):
            raise ValueError(f"overlay[{key!r}][{jn!r}] is not finite")
        if positive and v <= 0.0:
            raise ValueError(f"overlay[{key!r}][{jn!r}]={v} must be > 0")
        if not positive and v < 0.0:
            raise ValueError(f"overlay[{key!r}][{jn!r}]={v} must be >= 0 (armature is only ADDED)")
        out[str(jn)] = v
    return out


def overlay_from_dict(d: Mapping[str, Any]) -> ArmModelOverlay:
    """Strictly parse an overlay mapping (unknown keys raise: a typo must not silently do nothing)."""
    unknown = set(d) - set(_ALLOWED_KEYS)
    if unknown:
        raise ValueError(f"unknown overlay keys {sorted(unknown)}; allowed {list(_ALLOWED_KEYS)}")
    delay = d.get("actuation_delay_steps", 0)
    if int(delay) != delay or not (0 <= int(delay) <= MAX_DELAY_STEPS):
        raise ValueError(f"actuation_delay_steps must be an integer in [0, {MAX_DELAY_STEPS}], got {delay!r}")
    return ArmModelOverlay(
        frictionloss_scale=_checked_joint_map(d.get("frictionloss_scale"), "frictionloss_scale", positive=True),
        damping_scale=_checked_joint_map(d.get("damping_scale"), "damping_scale", positive=True),
        armature_add=_checked_joint_map(d.get("armature_add"), "armature_add", positive=False),
        actuation_delay_steps=int(delay),
        name=str(d.get("name", "unnamed")),
    )


def load_overlay(path: str | Path) -> ArmModelOverlay:
    return overlay_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _dof_of(model: mujoco.MjModel, joint_name: str) -> int:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if jid < 0:
        raise ValueError(f"joint {joint_name!r} not found in the compiled model")
    return int(model.jnt_dofadr[jid])


def apply_overlay(model: mujoco.MjModel, overlay: ArmModelOverlay) -> dict[str, Any]:
    """Apply the plant part of ``overlay`` to ``model`` in place; return a record of before/after values.

    The delay part is NOT applied here (it lives on the adapter); the caller reads
    ``overlay.actuation_delay_steps``.
    """
    rec: dict[str, Any] = {"name": overlay.name, "joints": {}}
    names = set(overlay.frictionloss_scale) | set(overlay.damping_scale) | set(overlay.armature_add)
    for jn in ARM_JOINT_NAMES:
        if jn not in names:
            continue
        d = _dof_of(model, jn)
        before = {
            "frictionloss": float(model.dof_frictionloss[d]),
            "damping": float(model.dof_damping[d]),
            "armature": float(model.dof_armature[d]),
        }
        model.dof_frictionloss[d] = before["frictionloss"] * overlay.frictionloss_scale.get(jn, 1.0)
        model.dof_damping[d] = before["damping"] * overlay.damping_scale.get(jn, 1.0)
        model.dof_armature[d] = before["armature"] + overlay.armature_add.get(jn, 0.0)
        rec["joints"][jn] = {
            "before": before,
            "after": {
                "frictionloss": float(model.dof_frictionloss[d]),
                "damping": float(model.dof_damping[d]),
                "armature": float(model.dof_armature[d]),
            },
        }
    if overlay.needs_nominal_mass():
        # dof_invweight0 (used for the friction/limit constraint softness) is derived from M0 incl. armature.
        mujoco.mj_setConst(model, mujoco.MjData(model))
    rec["actuation_delay_steps"] = int(overlay.actuation_delay_steps)
    rec["controller_mass"] = "nominal" if overlay.needs_nominal_mass() else "plant"
    return rec
