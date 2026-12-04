"""Config copies with a chosen guard profile / workspace volume, for the mocked transport tests.

Under the default ``workspace`` guard profile every live-torque entry point refuses to start
without ``controller.safety.workspace_volume``. Tests that exercise loop mechanics against the
shipped configs run on a copy pinned to ``legacy_tube`` (the tube trips exactly as before guard
profiles existed, which keeps golden traces and trip-reason assertions meaningful), or on a copy
that carries a volume.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import yaml

_OUT_DIR = Path(tempfile.mkdtemp(prefix="guard_profile_cfg_"))

#: A volume larger than any mocked pose: every plane 1.1 m from the base origin (closed, and
#: inside MAX_WORKSPACE_VOLUME_RADIUS_M: corners at 1.91 m).
WIDE_WORKSPACE_VOLUME: dict[str, Any] = {
    "margin_m": 0.0,
    "planes": [
        {"name": "x_max", "normal": [1.0, 0.0, 0.0], "offset_m": 1.1},
        {"name": "x_min", "normal": [-1.0, 0.0, 0.0], "offset_m": 1.1},
        {"name": "y_max", "normal": [0.0, 1.0, 0.0], "offset_m": 1.1},
        {"name": "y_min", "normal": [0.0, -1.0, 0.0], "offset_m": 1.1},
        {"name": "z_max", "normal": [0.0, 0.0, 1.0], "offset_m": 1.1},
        {"name": "floor", "normal": [0.0, 0.0, -1.0], "offset_m": 1.1},
    ],
}


def config_copy_with_safety(src: Path, tag: str, **safety_updates: Any) -> Path:
    """Copy ``src`` with ``controller.safety`` updated; ``None`` values delete the key."""
    cfg = yaml.safe_load(Path(src).read_text(encoding="utf-8")) or {}
    ctrl = cfg.setdefault("controller", {}) or {}
    cfg["controller"] = ctrl
    safety = dict(ctrl.get("safety") or {})
    for key, value in safety_updates.items():
        if value is None:
            safety.pop(key, None)
        else:
            safety[key] = value
    ctrl["safety"] = safety
    out = _OUT_DIR / f"{Path(src).stem}__{tag}.yaml"
    out.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return out


def legacy_tube_copy(src: Path) -> Path:
    return config_copy_with_safety(src, "legacy_tube", guard_profile="legacy_tube")


def wide_volume_copy(src: Path) -> Path:
    return config_copy_with_safety(
        src, "wide_volume", guard_profile="workspace", workspace_volume=WIDE_WORKSPACE_VOLUME
    )
