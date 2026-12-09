"""Start-of-run line-frame resolution shared by the real loops (torque, cart-pole stage, velocity).

The heading comes from the START ``q`` via FK of the shoulder_lift joint axis (reach direction =
cross(z, lift axis), +X outward), so it is fixed for the whole run. Default (key absent or
``enabled: false``) returns ``(None, record)`` and every caller keeps its unchanged code path.
"""

from __future__ import annotations

import difflib
from typing import Any, Mapping

import numpy as np

from controller_core.line_frame import LineFrame, line_frame_from_section
from controller_core.workspace_volume import XLineCylinderVolume


def line_frame_section_from_cfg(cfg: Mapping[str, Any] | None) -> Any:
    """``controller.line_frame`` of a loaded YAML config dict (None when absent)."""
    ctrl = (cfg or {}).get("controller", {}) or {}
    return ctrl.get("line_frame")


def resolve_line_frame(
    section: Any,
    q0: Any,
    tcp_pose0: Any,
    *,
    dyn: Any = None,
) -> tuple[LineFrame | None, dict[str, Any]]:
    """Parse ``section`` and, when enabled, derive the heading from ``q0`` (start joint angles).

    ``dyn``: any dynamics object with ``joint_axis_world(q, name)`` (``LocalMujocoDynamics``); a
    fresh ``LocalMujocoDynamics`` is built when it has none (the Pinocchio-fast provider has no such
    method). ``tcp_pose0`` supplies the XY used to choose the outward sign.
    """
    # Parse first without a lift axis so an off / malformed section never builds a MuJoCo model.
    probe, record = line_frame_from_section(section, lift_axis_world=(0.0, 1.0, 0.0), outward_hint_xy=(1.0, 0.0))
    if probe is None:
        return None, record
    axis_source = dyn if hasattr(dyn, "joint_axis_world") else None
    if axis_source is None:
        from .local_dynamics import LocalMujocoDynamics

        axis_source = LocalMujocoDynamics()
    q = np.asarray(q0, dtype=np.float64).reshape(-1)[:6]
    lift_axis = axis_source.joint_axis_world(q, "shoulder_lift_joint")
    hint = np.asarray(tcp_pose0, dtype=np.float64).reshape(-1)[:2]
    frame, record = line_frame_from_section(section, lift_axis, hint)
    return frame, record


def check_line_frame_misspelling(cfg: Mapping[str, Any] | None) -> None:
    """Refuse a ``controller`` sibling key that looks like a misspelling of ``line_frame``
    (``lineframe``, ``line_frames``, ``linefrm``...): it would be ignored and the run would silently
    stay on base X."""
    ctrl = (cfg or {}).get("controller", {}) or {}
    if not isinstance(ctrl, Mapping):
        return
    for key in ctrl:
        if key == "line_frame" or not isinstance(key, str):
            continue
        norm = key.lower().replace("_", "").replace("-", "")
        if difflib.get_close_matches(norm, ["lineframe"], n=1, cutoff=0.8):
            raise ValueError(
                f"controller.{key} looks like a misspelling of controller.line_frame and would be silently "
                f"ignored (the run would stay on base X); rename it to 'line_frame' or remove it"
            )


def validate_line_frame_config(config_path: Any) -> bool:
    """Syntax-only check of ``controller.line_frame`` of the YAML at ``config_path`` (types, unknown
    keys, misspelled sibling keys); raises ``ValueError``. Heading resolution needs the start q and is
    NOT done here. Safe to call before any connection. Returns whether the frame is enabled."""
    from .workspace_guard import load_config_dict

    cfg = load_config_dict(config_path)
    cfg = cfg if isinstance(cfg, dict) else None
    check_line_frame_misspelling(cfg)
    section = line_frame_section_from_cfg(cfg)
    frame, record = line_frame_from_section(section, lift_axis_world=(0.0, 1.0, 0.0), outward_hint_xy=(1.0, 0.0))
    return bool(record["enabled"])


def line_frame_enabled_in_config(config_path: Any) -> bool:
    """True when the YAML at ``config_path`` enables ``controller.line_frame``. The section is validated
    through ``line_frame_from_section`` (types, unknown keys) and for misspelled sibling keys, so a
    malformed one raises here."""
    from .workspace_guard import load_config_dict

    cfg = load_config_dict(config_path)
    check_line_frame_misspelling(cfg if isinstance(cfg, dict) else None)
    section = line_frame_section_from_cfg(cfg if isinstance(cfg, dict) else None)
    frame, record = line_frame_from_section(section, lift_axis_world=(0.0, 1.0, 0.0), outward_hint_xy=(1.0, 0.0))
    return bool(record["enabled"])


def refuse_line_frame(config_path: Any, *, where: str, reason: str | None = None) -> None:
    """Raise ``ValueError`` (before any connection) when ``config_path`` enables the line frame and the
    entry point ``where`` does not implement it."""
    if line_frame_enabled_in_config(config_path):
        raise ValueError(
            f"controller.line_frame is enabled in {config_path} but {where} does not implement it"
            + (f": {reason}" if reason else "")
            + "; refusing to run on base X silently"
        )


def apply_heading_to_volume(volume: Any, frame: LineFrame | None) -> None:
    """Give an ``x_line_cylinder`` the line heading (before it is anchored / closed-checked).
    No-op for ``frame is None`` or any other volume kind (lab planes are never rotated)."""
    if frame is not None and isinstance(volume, XLineCylinderVolume):
        volume.heading_rad = float(frame.heading_rad)
