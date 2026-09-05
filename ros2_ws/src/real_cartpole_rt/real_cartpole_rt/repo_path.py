"""Make the repo's plain-Python libraries (controller_core/, hardware/) importable.

The design keeps controller_core and hardware as libraries the ROS node imports,
NOT as ROS packages. In development they are reached via PYTHONPATH; in deployment
via `pip install -e .` of the repo or the REAL_CARTPOLE_REPO env var. This helper
makes the node robust to all three without hard-coding a path.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _looks_like_repo_root(p: Path) -> bool:
    return (p / "controller_core").is_dir() and (p / "hardware").is_dir()


def find_repo_root(explicit: str | None = None) -> Path | None:
    """Return the repo root containing controller_core/ and hardware/, or None.

    Resolution order: explicit arg -> REAL_CARTPOLE_REPO env -> walk up from this
    file (works for a source/symlink colcon install) -> None (assume already on path).
    """
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    env = os.environ.get("REAL_CARTPOLE_REPO")
    if env:
        candidates.append(Path(env).expanduser())
    here = Path(__file__).resolve()
    candidates.extend(here.parents)  # walk up: works when running from ros2_ws/src/...
    for c in candidates:
        try:
            if _looks_like_repo_root(c):
                return c
        except OSError:
            continue
    return None


def ensure_repo_on_path(explicit: str | None = None) -> Path | None:
    """Locate the repo root and prepend it to sys.path if found. Idempotent.

    Returns the root (or None if controller_core is already importable without it,
    or could not be located -- the caller's subsequent import will surface any error).
    """
    try:  # already importable? nothing to do.
        import controller_core  # noqa: F401
        return None
    except Exception:
        pass
    root = find_repo_root(explicit)
    if root is not None:
        s = str(root)
        if s not in sys.path:
            sys.path.insert(0, s)
    return root
