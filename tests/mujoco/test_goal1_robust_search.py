"""Robust-search harness: scoring, DE+process-pool+resume machinery (at the pool size
production uses), the MuJoCo-measured predictor sign, the predictor in the closed loop,
and bit-identity of the additive sim kwargs."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

pytest.importorskip("mujoco")

from tools.diagnostics import pendulum_goal1_robust_search as rs  # noqa: E402
from tools.diagnostics.pendulum_goal1_cascade_sim import (  # noqa: E402
    REALISTIC_ENCODER, make_predictor, make_rig, run_goal1_cascade_sim,
)
from tools.diagnostics.pendulum_swingup_energy_shaping import measure_pivot_coupling  # noqa: E402


@pytest.fixture(scope="module")
def rig():
    return make_rig()


def test_decode_and_bounds():
    c = rs.decode(rs.OLD_X0)
    assert c["swingup"]["k_e"] == pytest.approx(277.74847428550635)
    assert c["predictor"] == {"enabled": True, "assumed_latency_s": pytest.approx(0.003)}
    assert c["estimator"] == {"n": 8, "order": 2}
    assert rs.decode(rs.OLD_X0[:6] + [0.0, 8, 2])["predictor"]["enabled"] is False
    for v, (lo, hi) in zip(rs.OLD_X0, rs.BOUNDS):
        assert lo <= v <= hi
    assert rs.bound_report([lo for lo, _ in rs.BOUNDS]).keys() == set(rs.PARAM_NAMES)


def _fake(flip, guard, dist, peak, qd=1.0, x=0.1, tip=0.2):
    return {"tag": "t", "flip_and_hold": flip, "guard_fired": guard, "guard_reason": None,
            "guard_t_s": None, "min_theta_dist_from_inverted_rad": dist, "final_abs_phi_deg": 0.1,
            "switch": {"unstable_mode_s": -0.5, "t_s": 2.0},
            "envelope": {"max_orientation_error_rad": peak, "max_abs_qd_radps": [qd] * 6,
                         "max_abs_x_dev_m": x, "min_tip_z_m": tip}}


def test_scoring_hard_penalty_and_ordering():
    ok = rs.rollout_metrics(_fake(True, False, 0.0, 0.12))
    assert ok["score"] == 1.0 and not ok["any_viol"]
    for kw in ({"peak": 0.19}, {"qd": 2.5}, {"x": 0.21}, {"tip": 0.05}):
        base = dict(flip=True, guard=False, dist=0.0, peak=0.12)
        base.update(kw)
        m = rs.rollout_metrics(_fake(base["flip"], base["guard"], base["dist"], base["peak"],
                                     qd=kw.get("qd", 1.0), x=kw.get("x", 0.1), tip=kw.get("tip", 0.2)))
        assert m["any_viol"] and m["score"] == 0.5 and m["success"]
    fail_guard = rs.rollout_metrics(_fake(False, True, 1.0, 0.25))
    fail_close = rs.rollout_metrics(_fake(False, False, 0.1, 0.1))
    assert fail_close["score"] > fail_guard["score"] and fail_close["score"] <= 0.3
    # tie-break: same score, lower peak -> lower cost
    lo = rs._cost([rs.rollout_metrics(_fake(True, False, 0.0, 0.10))], 1)
    hi = rs._cost([rs.rollout_metrics(_fake(True, False, 0.0, 0.17))], 1)
    assert lo < hi


def test_clopper_pearson():
    lo, hi = rs.clopper_pearson(50, 50)
    assert hi == 1.0 and lo == pytest.approx(0.9289, abs=1e-3)
    lo, hi = rs.clopper_pearson(0, 50)
    assert lo == 0.0 and hi == pytest.approx(0.0711, abs=1e-3)


def test_scenario_set_is_24_and_fresh_validation_disjoint():
    assert len(rs.scenarios()) == 24
    cand = rs.decode(rs.OLD_X0)
    jobs = rs.fresh_validation_jobs(cand, rs.STOCK_CONFIG)
    assert len(jobs) == 50
    assert min(j["seed"] for j in jobs) >= 1000
    assert sum(j["encoder"] is None for j in jobs) == 5
    assert {j["encoder"]["latency_ms"] for j in jobs if j["encoder"]} == {1.0, 2.0, 4.0, 6.0, 8.0}


def _de(out, workers, resume=False, maxiter=2):
    return rs.run_search(rs.STOCK_CONFIG, out, workers=workers, popsize=2, maxiter=maxiter,
                         seed=3, max_hours=1.0, resume=resume, evaluator=rs.stub_evaluator)


def test_process_pool_gives_real_speedup_and_resume_is_a_cache_replay(tmp_path):
    # production runs use many workers; the stub sleeps 0.3 s per candidate, so a thread /
    # serial implementation cannot beat ~N*0.3 s while a process pool must.
    t = time.time(); w1 = _de(tmp_path / "w4", workers=4); wall4 = time.time() - t
    n = len((tmp_path / "w4" / "evaluations.jsonl").read_text().splitlines())
    assert n >= 20
    assert wall4 < 0.6 * (n * 0.3), (wall4, n)
    # resume: identical seed replays and appends NOTHING new
    w2 = _de(tmp_path / "w4", workers=4, resume=True)
    n2 = len((tmp_path / "w4" / "evaluations.jsonl").read_text().splitlines())
    assert n2 == n and w2["x"] == w1["x"]
    # worker count does not change the search trajectory (deterministic)
    w3 = _de(tmp_path / "w2", workers=2)
    assert w3["x"] == w1["x"]
    assert (tmp_path / "w4" / "generations.jsonl").exists()
    with pytest.raises(SystemExit):
        _de(tmp_path / "w4", workers=2, resume=False)


def test_measured_cart_coupling_sign_matches_predictor_constant(rig):
    c = measure_pivot_coupling(rig["model"], rig["arm_q"], rig["hanging_angle"], [1, 0, 0])
    assert c < 0.0 and c == pytest.approx(-0.0019932239, rel=1e-6)
    pred = make_predictor(rig["model"], rig["arm_q"], rig["hanging_angle"], rig["constants"])
    assert pred.c_cart == pytest.approx(c)
    # cos(phi) angular dependence (the form the predictor assumes)
    for ph in (-2.0, 0.7, 2.5):
        q = measure_pivot_coupling(rig["model"], rig["arm_q"], rig["hanging_angle"] + ph, [1, 0, 0])
        assert q == pytest.approx(c * np.cos(ph), abs=1e-5)


KW = lambda rig: dict(hanging_angle=rig["hanging_angle"], inverted_angle=rig["inverted_angle"],
                      constants=rig["constants"], arm_q=rig["arm_q"], hold_s=1.0, duration_s=3.0)


def test_predictor_disabled_or_zero_is_bit_identical(rig):
    enc = dict(REALISTIC_ENCODER, ls_n=8, ls_order=2)
    base = run_goal1_cascade_sim(rig["model"], encoder=enc, seed=0, **KW(rig))
    for pr in ({"enabled": False, "assumed_latency_s": 0.004}, {"enabled": True, "assumed_latency_s": 0.0}):
        r = run_goal1_cascade_sim(rig["model"], encoder=enc, seed=0, predictor=pr, **KW(rig))
        assert r["envelope"]["max_orientation_error_rad"] == base["envelope"]["max_orientation_error_rad"]
        assert r["min_theta_dist_from_inverted_rad"] == base["min_theta_dist_from_inverted_rad"]


@pytest.mark.slow
def test_predictor_rescues_2ms_latency_guard_trip(rig):
    """Measured 2026-11-30 under the tube guards (guard_profile legacy_tube): with true latency
    2 ms, n=8/order 2, seed 0, the stock swing-up trips the orientation guard at ~0.96 s; the
    predictor (assumed 3 ms) flips and holds."""
    enc = dict(REALISTIC_ENCODER, latency_ms=2.0, ls_n=8, ls_order=2)
    kw = KW(rig); kw.update(hold_s=2.0, duration_s=10.0, guard_profile="legacy_tube")
    off = run_goal1_cascade_sim(rig["model"], encoder=enc, seed=0, **kw)
    on = run_goal1_cascade_sim(rig["model"], encoder=enc, seed=0,
                               predictor={"enabled": True, "assumed_latency_s": 0.003}, **kw)
    assert off["guard_fired"] and not off["flip_and_hold"]
    assert on["flip_and_hold"] and not on["guard_fired"]


def test_evaluate_candidate_screens_and_scores_for_real():
    rec = rs.evaluate_candidate((rs.OLD_X0, str(rs.STOCK_CONFIG), {"screen_only": True}))
    assert rec["stage"] == 1 and rec["n_rollouts"] == 4
    assert len(rec["metrics"]) == 4 and np.isfinite(rec["cost"])
