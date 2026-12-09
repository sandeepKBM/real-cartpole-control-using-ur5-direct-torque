"""Shared pytest setup: put the repo root on sys.path once, apply dir markers."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_DIR_MARKERS = ("unit", "mujoco", "hardware")


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        parts = Path(str(item.fspath)).parts
        for marker in _DIR_MARKERS:
            if marker in parts:
                item.add_marker(getattr(pytest.mark, marker))


@pytest.fixture(autouse=True)
def _pendulum_sidecar_isolation(monkeypatch):
    """No test may ever touch a real serial port: the pendulum sidecar defaults to OFF under pytest and the
    process-wide instance is dropped around every test. Tests that exercise the sidecar install their own
    (with an injected fake serial factory) via ``hardware.pendulum_sidecar.set_sidecar``."""
    monkeypatch.setenv("UR5E_PENDULUM_ENCODER", "off")
    monkeypatch.delenv("UR5E_PENDULUM_ENCODER_PORT", raising=False)
    try:
        from hardware.pendulum_sidecar import set_sidecar
    except Exception:  # noqa: BLE001 - hardware package unimportable in this env: nothing to isolate
        yield
        return
    set_sidecar(None)
    yield
    set_sidecar(None)
