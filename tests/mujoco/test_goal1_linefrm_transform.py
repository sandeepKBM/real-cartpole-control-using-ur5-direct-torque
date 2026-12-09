"""Model-side line-frame transform at Goal 1, the cascade sim's opt-in line mode, and the eval script."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

mujoco = pytest.importorskip("mujoco")

from simulation.line_transform_model import compute_line_transform  # noqa: E402
from tools.diagnostics import goal1_linefrm_transform_eval as ev  # noqa: E402
from tools.diagnostics import pendulum_goal1_cascade_sim as g1sim  # noqa: E402


@pytest.fixture(scope="module")
def rig():
    return g1sim.make_rig()


def test_k_measured_from_the_model_at_goal1(rig):
    tr = compute_line_transform(rig["model"], rig["arm_q"], rig["hanging_angle"])
    assert tr.c_x == pytest.approx(-0.001993, abs=2e-6)
    assert tr.c_l == pytest.approx(0.002840, abs=2e-6)
    assert tr.k == tr.c_x / tr.c_l
    assert -0.72 < tr.k < -0.68
    assert tr.heading_rad == pytest.approx(-2.3688, abs=1e-6)     # the start reach heading = the pan angle


def test_transform_is_measured_not_hardcoded(rig):
    """The static k is measured, not hardcoded. With the reference coupling taken at the pose the law was
    fitted at (``ref_arm_q``), a pan offset does NOT change k beyond tolerance (c_L follows the reach direction);
    taking c_X at the measured pose (no ref) WOULD shift it (the bug the reference pose avoids); and the
    identification refuses a large pan offset outright."""
    from simulation.line_transform_model import check_reference_pose, start_reach_heading_rad

    q2 = rig["arm_q"].copy()
    q2[0] += 0.3
    hang2, _ = g1sim.resolve_equilibria(rig["model"], q2)
    k_ref0 = compute_line_transform(rig["model"], rig["arm_q"], rig["hanging_angle"]).k
    k_ref2 = compute_line_transform(rig["model"], q2, hang2, ref_arm_q=rig["arm_q"]).k
    k_noref2 = compute_line_transform(rig["model"], q2, hang2).k
    assert abs(k_ref0 - k_ref2) < 0.02
    assert abs(k_ref0 - k_noref2) > 0.05
    h0 = start_reach_heading_rad(rig["model"], rig["arm_q"])
    h2 = start_reach_heading_rad(rig["model"], q2)
    with pytest.raises(ValueError, match="fitted"):
        check_reference_pose(q2, rig["arm_q"], h2, h0)


def _run(rig, arm: str, **kw):
    b = json.loads(ev.BUNDLE.read_text())
    cc = {k: float(b["constants"][k]) for k in ("omega", "i_pivot", "mgr", "e_top")}
    return g1sim.run_goal1_cascade_sim(
        rig["model"], mode="flip_hold",
        swingup={k: float(v) for k, v in b["swingup"].items() if isinstance(v, (int, float))},
        K=list(b["lqr"]["K"]), lqr_a_max=float(b["lqr"]["a_max"]), hanging_angle=rig["hanging_angle"],
        inverted_angle=rig["inverted_angle"], constants=rig["constants"],
        config_path=ev.LINE_CONFIG if arm == "line" else ev.BASE_CONFIG, arm_q=rig["arm_q"],
        duration_s=0.5, hold_s=1.0, s_switch=1.2, phi_switch_max_rad=0.25, v_max=1.0, seed=0,
        guard_profile="workspace", cascade_constants=cc, line_frame=(arm == "line"), **kw)


def test_sim_line_mode_records_the_transform_and_default_is_unchanged(rig):
    base = _run(rig, "base")
    assert "line_frame" not in base                     # default path: legacy result dict
    line = _run(rig, "line")
    tr = line["line_frame"]["transform"]
    assert -0.95 <= tr["k"] <= -0.76                      # IDENTIFIED (closed loop) by default, not -0.7017
    assert tr["method"] == "closed_loop_effective_coupling" and tr["identification"]["k_static"] == pytest.approx(-0.7017, abs=1e-3)
    assert line["line_frame"]["enabled"] is True
    # the swing-up law drove the cart (travel is along LINE X, scaled by |k| ~ 0.70 vs base X)
    assert 0.0 < line["envelope"]["max_abs_x_dev_m"] < base["envelope"]["max_abs_x_dev_m"]


def test_sim_requires_an_explicit_opt_in_and_a_matching_config(rig):
    b = json.loads(ev.BUNDLE.read_text())
    common = dict(mode="flip_hold", swingup={k: float(v) for k, v in b["swingup"].items() if isinstance(v, (int, float))},
                  K=list(b["lqr"]["K"]), lqr_a_max=6.0, hanging_angle=rig["hanging_angle"],
                  inverted_angle=rig["inverted_angle"], constants=rig["constants"], arm_q=rig["arm_q"],
                  duration_s=0.05)
    with pytest.raises(ValueError):    # line-frame config, no opt-in
        g1sim.run_goal1_cascade_sim(rig["model"], config_path=ev.LINE_CONFIG, **common)
    with pytest.raises(ValueError, match="does not enable"):    # opt-in, base config
        g1sim.run_goal1_cascade_sim(rig["model"], config_path=ev.BASE_CONFIG, line_frame=True, **common)


# ------------------------------------------------------------------ eval script: pure helpers
def test_classify_guard_and_quantiles_and_pass_rule():
    assert ev.classify_guard(None) is None
    assert ev.classify_guard("rate_guard: TCP accel 20 > 17.5") == "tcp_rate"
    assert ev.classify_guard("workspace volume: cylinder radius exceeded") == "workspace"
    assert ev.classify_guard("|qd| > 3.0") == "qd_gt_3"
    q = ev.quantiles([1.0, 2.0, 3.0, 4.0, 5.0])
    assert (q["p50"], q["max"]) == (3.0, 5.0) and q["p95"] == pytest.approx(4.8)

    def rec(hold, guards=(), travel=0.1):
        return {"flip": True, "catch": True, "hold": hold, "time_upright_s": 2.0, "max_abs_line_travel_m": travel,
                "max_abs_sideways_m": 0.01, "guards": list(guards), "min_tip_z_m": 0.2}

    base = ev.summarize_arm([rec(True)] * 90 + [rec(False, ["tcp_rate"])] * 10)
    good = ev.summarize_arm([rec(True)] * 88 + [rec(False, ["tcp_rate"])] * 12)
    assert ev.evaluate_pass_rule(base, good)["overall_pass"]
    worse = ev.summarize_arm([rec(True)] * 40 + [rec(False, ["tcp_rate"])] * 60)
    r = ev.evaluate_pass_rule(base, worse)
    assert not r["success_not_lower"] and not r["overall_pass"]
    new = ev.summarize_arm([rec(True)] * 90 + [rec(False, ["workspace"])] * 10)
    assert ev.evaluate_pass_rule(base, new)["new_guard_types"] == ["workspace"]
    far = ev.summarize_arm([rec(True, travel=0.45)] * 100)
    assert not ev.evaluate_pass_rule(base, far)["travel_within_cylinder"]


# ------------------------------------------------------------------ eval script: tiny smoke
def test_eval_smoke_two_episodes_per_arm_sharded_and_resumable(tmp_path):
    common = ["--out-dir", str(tmp_path), "--n", "2", "--duration-s", "0.6", "--hold-s", "0.2"]
    assert ev.main(["run", *common, "--shard", "0/2"]) == 0      # tasks 0 and 2
    assert ev.main(["run", *common, "--shard", "1/2"]) == 0      # tasks 1 and 3
    files = sorted((tmp_path / "episodes").glob("*/*.jsonl"))
    assert len(files) == 4
    mtimes = {f: f.stat().st_mtime_ns for f in files}
    assert ev.main(["run", *common, "--shard", "0/1"]) == 0      # resume: nothing recomputed, summary written
    assert {f: f.stat().st_mtime_ns for f in files} == mtimes
    assert not list((tmp_path / "episodes").glob("*/.*.tmp"))
    for f in files:
        rec = json.loads(f.read_text())
        for key in ("flip", "catch", "hold", "time_upright_s", "max_abs_line_travel_m", "max_abs_sideways_m",
                    "guards", "min_tip_z_m"):
            assert key in rec
        assert rec["arm"] in ("base", "line") and rec["min_tip_z_m"] is not None
        if rec["arm"] == "line":
            assert -0.95 <= rec["line_transform"]["k"] <= -0.76 and "identification" in rec["line_transform"]
    summ = json.loads((tmp_path / "summary.json").read_text())
    assert summ["n_common_worlds"] == 2 and summ["base"]["n"] == 2 and summ["line"]["n"] == 2
    assert set(summ["pass_rule"]) >= {"success_not_lower", "no_new_guard_type", "travel_within_cylinder", "overall_pass"}
    assert "PRE-REGISTERED PASS RULE" in (tmp_path / "summary.txt").read_text()
    # same worlds for both arms
    wids = {a: sorted(json.loads(f.read_text())["wid"] for f in files if f.parent.name == a) for a in ev.ARMS}
    assert wids["base"] == wids["line"]
