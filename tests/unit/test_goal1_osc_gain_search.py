import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "diagnostics"))

import goal1_osc_gain_search as gs  # noqa: E402
from controller_core.x_axis_cartesian_impedance import CartesianImpedanceConfig  # noqa: E402


def _cell(dx, ok=True, **kw):
    c = dict(dx=dx, ok=ok, termination_reason="duration_complete" if ok else "||orientation error|| > 0.25 rad",
             final_x_error_m=0.0, max_abs_x_error_m=0.0, max_abs_y_drift_m=0.0, max_abs_z_drift_m=0.0,
             max_abs_orientation_error_rad=0.0)
    c.update(kw)
    return c


def test_cell_cost_terms_and_guard_penalty():
    assert gs.cell_cost(0.05, _cell(0.05)) == 0.0
    assert gs.cell_cost(0.05, _cell(0.05, final_x_error_m=0.005)) == pytest.approx(3.0 * 0.1)
    assert gs.cell_cost(-0.02, _cell(-0.02, max_abs_x_error_m=-0.01)) == pytest.approx(1.5 * 0.5)
    assert gs.cell_cost(0.05, _cell(0.05, max_abs_z_drift_m=0.005)) == pytest.approx(1.0)
    # orientation: linear below 0.15 rad, steep penalty above it
    assert gs.cell_cost(0.05, _cell(0.05, max_abs_orientation_error_rad=0.1)) == pytest.approx(1.0)
    assert gs.cell_cost(0.05, _cell(0.05, max_abs_orientation_error_rad=0.2)) == pytest.approx(2.0 + 20 * 0.5)
    assert gs.cell_cost(0.05, _cell(0.05, ok=False)) == gs.FAIL_PENALTY


def test_rescore_averages_cells():
    rec = {"cells": [_cell(0.05, max_abs_z_drift_m=0.005), _cell(-0.05, ok=False)]}
    assert gs.rescore(rec) == pytest.approx((1.0 + gs.FAIL_PENALTY) / 2)


def test_trial_config_reaches_controller(tmp_path):
    """Verify the effect (CLAUDE.md §7): every searched gain and flag re-parses into the controller."""
    base = yaml.safe_load(gs.BASE_CONFIG.read_text())
    gains = {k: (lo + hi) / 2 for k, (lo, hi, _) in gs.SPACE.items()}
    gains["wrist_orientation_task"] = True
    p = tmp_path / "c.yaml"
    gs.write_trial_config(base, gains, diag=True, path=p)
    cfg = CartesianImpedanceConfig.from_controller_yaml_section(yaml.safe_load(p.read_text())["controller"])
    for k in gs.SPACE:
        assert getattr(cfg, k) == pytest.approx(gains[k]), k
    assert cfg.wrist_orientation_task and cfg.lambda_diagonal_shaping and not cfg.friction_feedforward
    # safety section untouched
    assert yaml.safe_load(p.read_text())["controller"]["safety"] == base["controller"]["safety"]


def test_hf_oscillation_metric_separates_smooth_from_40hz(tmp_path):
    import json as _json

    import numpy as np

    t = np.arange(0, 2.0, 0.002)
    smooth = 0.05 * np.sin(2 * np.pi * 0.5 * t)
    osc = smooth + 0.02 * np.sin(2 * np.pi * 40 * t)
    for name, sig, lo, hi in (("s", smooth, 0.0, 1e-4), ("o", osc, 0.010, 0.016)):
        p = tmp_path / f"{name}.jsonl"
        p.write_text("\n".join(_json.dumps({"qd": [float(v), 0, 0, 0, 0, 0]}) for v in sig))
        assert lo <= gs.hf_osc_rms(p) <= hi, name
    assert gs.cell_cost(0.05, _cell(0.05, hf_qd_rms=0.02)) == pytest.approx(4.0 + 50.0)
