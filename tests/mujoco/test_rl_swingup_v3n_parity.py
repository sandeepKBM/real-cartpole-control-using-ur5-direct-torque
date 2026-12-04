"""v3n parity: with the noisy search's own worlds (each carries ``world["noise"]``) and the v3n parameter set,
``law_mode="harness"`` at decimation 1 reproduces ``goal1_osc_gain_search.run_world`` on V1 seeds 70000..70004."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("pinocchio")
pytest.importorskip("gymnasium")

from rl_swingup import worlds as W  # noqa: E402
from rl_swingup.env import Goal1SwingupEnv  # noqa: E402


def test_v3n_params_file_loads():
    p = W.load_params("v3n")
    assert p["swingup"]["k_e"] == pytest.approx(139.5389878947167)
    assert len(p["K"]) == 4 and p["diag"] is False


@pytest.mark.slow
@pytest.mark.parametrize("idx", range(5))
def test_env_matches_run_world_noisy_v1(tmp_path, idx):
    gs = W.gs_module()
    p = W.load_params("v3n")
    w = W.noisy_validation_worlds("V1", 50)[idx]
    assert w["seed"] == 70000 + idx and w["noise"]["level"] == "realistic"
    ref = gs.run_world(p, w, cfg_dir=Path(tmp_path))
    env = Goal1SwingupEnv(params=p, decimation=1, law_mode="harness", online_rate_guard=False,
                          online_tip_guard=False, abort_on_fall=False, record_series=True,
                          cfg_dir=str(tmp_path))
    try:
        env.reset(seed=w["seed"], options={"world": w})
        while True:
            _, _, term, trunc, info = env.step(np.zeros(1, np.float32))
            if term or trunc:
                break
    finally:
        env.close()
    off = info["official"]
    assert off["success"] == ref["success"]
    assert off["flip_and_hold"] == ref["flip_and_hold"]
    if ref["switch"] is not None:
        assert info["switch"]["t_s"] == pytest.approx(ref["switch"]["t_s"], abs=1e-9)
        assert info["switch"]["unstable_mode_s"] == pytest.approx(ref["switch"]["s_true"], abs=1e-9)
        assert info["hold_info"]["final_abs_phi_rad"] == pytest.approx(ref["final_abs_phi_rad"], abs=1e-9)
    else:
        assert info["switch"] is None


def test_noisy_suite_summary_applies_noisy_pass_rules():
    """Regression: summarising NV1/NV2/NV3 once raised KeyError (rules are keyed 'V1'.. in the noisy search)."""
    from rl_swingup import evaluate as E
    rec = {"success": True, "flip_and_hold": True, "switch": {"s_true": 0.5}, "sq_err_sum": 0.0, "n_swing_steps": 1}
    for su, n_ok, ok in (("NV1", 46, True), ("NV1", 44, False), ("NV2", 40, True), ("NV3", 6, False)):
        recs = [dict(rec) for _ in range(n_ok)] + [dict(rec, success=False, flip_and_hold=False) for _ in range(50 - n_ok)]
        s = E.summarize(recs, su)
        assert s["pass"] is ok, (su, n_ok, s["rule"])
    assert E.NOISY_SUITES == {"NV1": "V1", "NV2": "V2", "NV3": "V3"}
