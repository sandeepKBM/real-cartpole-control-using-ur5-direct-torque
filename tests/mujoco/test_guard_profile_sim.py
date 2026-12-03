"""Guard profiles on the MuJoCo path: build_safety_config + tools/ur5e_mujoco_torque_experiments.py.

Runs the real single-run engine as a subprocess (x-transport-minjerk, short) and reads
summary.json / trace.jsonl, so what is asserted is what the run did, not what was passed in.
"""

from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from controller_core.workspace_volume import WorkspaceVolume  # noqa: E402
from simulation.ur5e_mujoco_torque import build_safety_config  # noqa: E402

TRANSPORT_CONFIG = REPO_ROOT / "config" / "ur5e_mujoco_torque_transport.yaml"
#: Starts at the transport pose (wrist singularity): a short move produces real orientation error.
OSC_TUNED_CONFIG = REPO_ROOT / "config" / "ur5e_mujoco_torque_osc_tuned.yaml"
LEGACY_PROFILE = REPO_ROOT / "config" / "safety_profiles" / "legacy_tube.yaml"


def _run(tmp_path: Path, config: Path, *extra: str, delta: str = "0.005") -> tuple[int, dict, list[dict]]:
    out = tmp_path / "run"
    completed = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "tools" / "ur5e_mujoco_torque_experiments.py"),
            "--mode", "x-transport-minjerk", "--duration", "0.3", "--move-duration", "0.15",
            "--target-x-delta", delta, "--config", str(config), "--no-plot", "--output-dir", str(out), *extra,
        ],
        cwd=str(REPO_ROOT), check=False, text=True, capture_output=True,
    )
    summaries = glob.glob(str(out / "**" / "summary.json"), recursive=True)
    assert summaries, completed.stderr
    summary_path = Path(max(summaries, key=os.path.getmtime))
    summary = json.loads(summary_path.read_text())
    rows = [json.loads(line) for line in (summary_path.parent / "trace.jsonl").read_text().splitlines()]
    return completed.returncode, summary, rows


def _config_with_safety(tmp_path: Path, name: str, src: Path = OSC_TUNED_CONFIG, **safety) -> Path:
    cfg = yaml.safe_load(src.read_text())
    cfg["controller"]["safety"] = {**(cfg["controller"].get("safety") or {}), **safety}
    p = tmp_path / f"{name}.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


def test_build_safety_config_reads_guard_keys():
    ctrl = yaml.safe_load(TRANSPORT_CONFIG.read_text())["controller"]
    shipped = build_safety_config(ctrl)
    assert shipped.guard_profile == "workspace" and shipped.workspace_volume is None
    vol = {"planes": [{"name": "x_max", "normal": [1, 0, 0], "offset_m": 1.0}]}
    cfg = build_safety_config({**ctrl, "safety": {**(ctrl.get("safety") or {}), "guard_profile": "legacy_tube",
                                                  "workspace_volume": vol}})
    assert cfg.guard_profile == "legacy_tube"
    assert isinstance(cfg.workspace_volume, WorkspaceVolume) and cfg.workspace_volume.planes[0].name == "x_max"
    assert cfg.max_orientation_error_rad == shipped.max_orientation_error_rad  # numbers untouched


@pytest.mark.parametrize("profile", ["workspace", "legacy_tube"])
def test_smoke_each_profile_recorded_in_summary(tmp_path, profile):
    rc, summary, rows = _run(tmp_path, TRANSPORT_CONFIG, "--guard-profile", profile)
    assert rc == 0 and summary["success"] is True
    assert summary["guard_profile"] == profile and summary["guard_profile_source"] == "cli"
    assert summary["workspace_volume"] is None and rows


def test_default_profile_is_workspace_from_config_absence(tmp_path):
    rc, summary, _ = _run(tmp_path, TRANSPORT_CONFIG)
    assert rc == 0 and summary["guard_profile"] == "workspace" and summary["guard_profile_source"] == "default"


def test_tube_trips_only_under_legacy(tmp_path):
    # This move peaks at ~2.3e-3 rad orientation error; a 1e-3 rad tube: legacy trips, workspace logs it.
    cfg = _config_with_safety(tmp_path, "tight", max_orientation_error_rad=1.0e-3)
    rc_l, legacy, legacy_rows = _run(tmp_path / "l", cfg, "--guard-profile", "legacy_tube")
    assert rc_l == 1 and legacy["success"] is False
    assert "||orientation error|| > 0.001 rad" in legacy["termination_reason"]
    rc_w, ws, ws_rows = _run(tmp_path / "w", cfg, "--guard-profile", "workspace")
    assert rc_w == 0 and ws["success"] is True and ws["termination_reason"] == "duration_complete"
    assert len(ws_rows) > len(legacy_rows)
    assert ws["tube_advisory_count"] > 0
    assert "||orientation error|| > 0.001 rad" in ws["tube_advisory_first_reason"]
    assert ws_rows[len(legacy_rows) - 1]["tube_advisory"] == legacy_rows[-1]["safety_reason"]
    # the named profile file selects the same legacy behaviour (same reason, same step)
    rc_p, prof, prof_rows = _run(tmp_path / "p", cfg, "--safety-profile", str(LEGACY_PROFILE))
    assert rc_p == 1 and prof["guard_profile"] == "legacy_tube"
    assert prof["termination_reason"] == legacy["termination_reason"]
    assert len(prof_rows) == len(legacy_rows)


def test_workspace_volume_trips_in_sim(tmp_path):
    # A plane 0.5 mm ahead of the start TCP along +X; this move travels ~1.6 mm in 0.3 s.
    rc0, _, base_rows = _run(tmp_path / "probe", OSC_TUNED_CONFIG)
    assert rc0 == 0
    x0 = float(base_rows[0]["ee_pos"][0])
    vol = {"planes": [{"name": "x_max", "normal": [1, 0, 0], "offset_m": x0 + 0.0005}]}
    cfg = _config_with_safety(tmp_path, "vol", workspace_volume=vol)
    rc, summary, rows = _run(tmp_path / "v", cfg)
    assert rc == 1 and summary["success"] is False
    assert summary["termination_reason"].startswith("workspace: tcp crossed x_max by ")
    assert summary["workspace_volume"]["planes"][0]["name"] == "x_max"
    assert rows[-1]["workspace_min_clearance_m"] < 0.0
