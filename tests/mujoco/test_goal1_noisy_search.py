"""Tests for the noise-aware Goal 1 search (tools/diagnostics/goal1_noisy_search.py) and the westeros watcher.

Pure-logic checks only (no rollouts): the gate verdict / qd-band analysis on synthetic traces (calibration-style),
the world builders (and that the noise OVERRIDES actually reach the drawn episode -- verify the effect, not the
invocation), the gated population evaluation through a fake backend (a gate failure must cost the constant and must
NOT launch any pendulum rollout), the worker-count rule, and SIGTERM drain of a real worker process.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from simulation.real_arm_noise import episode_from_spec  # noqa: E402
from tools.diagnostics import goal1_noisy_search as ns  # noqa: E402
from tools.diagnostics import goal1_osc_gain_search as gos  # noqa: E402
from tools.diagnostics import westeros_worker_watcher as ww  # noqa: E402


# ------------------------------------------------------------------ qd band analysis / gate verdict

def _t(n=3000):
    return np.arange(n) * ns.CTRL_DT


def test_band_analysis_flags_growing_30hz():
    t = _t()
    qd = (0.0005 * np.exp(1.5 * t) * np.sin(2 * np.pi * 30 * t))[:, None]
    b = ns.qd_band_analysis(qd)
    assert b["growth_ratio"] > 5.0 and b["last_rms"] > ns.GATE_GROWTH_FLOOR_RADPS


def test_band_analysis_ignores_slow_motion_and_white_noise():
    t = _t()
    rng = np.random.default_rng(0)
    slow = np.stack([0.1 * np.sin(2 * np.pi * 0.3 * t)] * 6, axis=1)          # the transport itself
    b = ns.qd_band_analysis(slow + 1e-4 * rng.standard_normal(slow.shape))
    assert b["last_rms"] < ns.GATE_GROWTH_FLOOR_RADPS
    assert not (b["growth_ratio"] >= ns.GATE_GROWTH_RATIO and b["last_rms"] >= ns.GATE_GROWTH_FLOOR_RADPS)


def test_band_analysis_decaying_oscillation_is_not_growth():
    t = _t()
    qd = (0.02 * np.exp(-2.0 * t) * np.sin(2 * np.pi * 35 * t))[:, None]
    b = ns.qd_band_analysis(qd)
    assert b["growth_ratio"] < 1.0


def test_band_analysis_short_trace():
    assert ns.qd_band_analysis(np.zeros((100, 6)))["n_windows"] == 0


def _good_cell(**kw):
    c = {"ok": True, "termination_reason": "duration_complete", "rate_guard_trip": None,
         "max_abs_y_drift_m": 0.002, "max_abs_z_drift_m": 0.003, "hf_qd_rms": 0.0004,
         "band": {"n_windows": 6, "growth_ratio": 0.8, "last_rms": 0.0001}}
    c.update(kw)
    return c


def test_gate_verdict_pass_and_each_failure_mode():
    assert ns.gate_cell_verdict(_good_cell()) == []
    assert any(r.startswith("Y") for r in ns.gate_cell_verdict(_good_cell(max_abs_y_drift_m=0.0061)))
    assert any(r.startswith("Z") for r in ns.gate_cell_verdict(_good_cell(max_abs_z_drift_m=-0.0188)))
    assert any(r.startswith("hf") for r in ns.gate_cell_verdict(_good_cell(hf_qd_rms=0.0492)))
    assert any(r.startswith("rate_guard") for r in ns.gate_cell_verdict(
        _good_cell(ok=False, rate_guard_trip={"t_s": 0.4, "reason": "oscillation"})))
    assert any(r.startswith("guard:") for r in ns.gate_cell_verdict(_good_cell(ok=False, termination_reason="x")))
    assert any(r.startswith("growing") for r in ns.gate_cell_verdict(
        _good_cell(band={"n_windows": 6, "growth_ratio": 9.0, "last_rms": 0.02})))
    assert ns.gate_cell_verdict({"error": "boom"})[0].startswith("error")
    assert ns.gate_cell_verdict(_good_cell(max_abs_y_drift_m=None))[0] == "no_drift_metrics"


def test_gate_boundary_is_5mm_inclusive():
    assert ns.gate_cell_verdict(_good_cell(max_abs_y_drift_m=0.005, max_abs_z_drift_m=0.005)) == []
    assert ns.gate_cell_verdict(_good_cell(max_abs_z_drift_m=0.005001)) != []


def test_accel_guard_is_not_a_gate():
    # a cell that only differs by the reporting-only accel-guard fields passes
    assert ns.gate_cell_verdict(_good_cell(accel_guard_0p5_ended_cell=True,
                                           accel_guard_termination="tcp_accel_guard")) == []


def test_gate_order_is_12_cells_margin_condition_first():
    order = ns.gate_order()
    assert len(order) == 12
    assert order[0][0] == "iii_off_d5_g1_wf0"
    assert {(dx, m) for _, dx, m in order} == {(0.05, 1.0), (-0.05, 1.0), (0.05, 3.0), (-0.05, 3.0)}


# ------------------------------------------------------------------ the noise overrides reach the episode

def test_gate_conditions_reach_the_drawn_episode():
    iii = episode_from_spec(ns.GATE_CONDITIONS["iii_off_d5_g1_wf0"])
    assert iii.delay_steps == 5
    assert np.allclose(iii.wrist_gain[3:], 1.0)
    assert np.all(iii.friction_scale_joints[3:] == 0.0) and np.all(iii.friction_scale_joints[:3] == 1.0)
    assert iii.friction_scale == 1.0
    assert not np.any(iii.q_std_rad) and not np.any(iii.q_quant_step_rad)      # observation noise OFF
    assert iii.stale_fraction == 0.0
    ii = episode_from_spec(ns.GATE_CONDITIONS["ii_worst_wf0_d4"])
    assert ii.level == "worst" and ii.delay_steps == 4 and np.all(ii.friction_scale_joints[3:] == 0.0)
    i = episode_from_spec(ns.GATE_CONDITIONS["i_realistic"])
    assert i.level == "realistic" and i.delay_steps == 3 and np.any(i.q_std_rad)


def test_world_kinds_reach_the_drawn_episode():
    w = ns.make_noisy_world("t", 5, "worst_d5", 4.0, 1.0)
    assert episode_from_spec(w["noise"]).delay_steps == 5
    w = ns.make_noisy_world("t", 5, "worst_wf0", 4.0, 1.0)
    assert np.all(episode_from_spec(w["noise"]).friction_scale_joints[3:] == 0.0)
    w = ns.make_noisy_world("t", 5, "real", 4.0, 1.0)
    e = episode_from_spec(w["noise"])
    assert e.level == "realistic" and e.delay_steps == 3
    w = ns.make_noisy_world("t", 5, "worst", 4.0, 1.0)
    assert episode_from_spec(w["noise"]).level == "worst"


# ------------------------------------------------------------------ world builders

def test_search_worlds_composition_and_seeds():
    ws = ns.search_worlds()
    assert len(ws) == 16
    kinds = [w["kind"] for w in ws]
    assert {k: kinds.count(k) for k in set(kinds)} == {"real": 8, "worst": 4, "worst_wf0": 2, "worst_d5": 2}
    assert [w["kind"] for w in ws[:4]] == ["real", "real", "worst", "worst_d5"]      # racing stage
    seeds = [w["seed"] for w in ws]
    assert len(set(seeds)) == 16 and min(seeds) >= ns.SEARCH_SEED_BASE and max(seeds) < ns.SEARCH_SEED_BASE + 16
    for w in ws:
        assert w["ff"] is False and w["delay"] == 0 and w["fs"] == 1.0
        assert 2.0 <= w["latency_ms"] <= 8.0 and float(w["latency_ms"]).is_integer()
        assert 0.95 <= w["rod_scale"] <= 1.05
        assert w["noise"]["seed"] == w["seed"]
    assert ws == ns.search_worlds()                                                   # deterministic


def test_validation_suites_disjoint_from_search_and_each_other():
    suites = ns.validation_suites(50)
    assert set(suites) == {"V1", "V2", "V3", "V4"}
    search = {w["seed"] for w in ns.search_worlds()}
    allv = []
    for name, ws in suites.items():
        assert len(ws) == 50
        s = [w["seed"] for w in ws]
        assert len(set(s)) == 50
        allv += s
        assert not (set(s) & search)
    assert len(set(allv)) == 200
    # nothing overlaps arm B's validation (50000..56049) or search (1000..1099) seeds
    assert min(allv) > 56049
    assert {w["kind"] for w in suites["V1"]} == {"real"} and {w["kind"] for w in suites["V2"]} == {"worst_d5"}
    assert {w["kind"] for w in suites["V4"]} == {"worst_wf0"}


# ------------------------------------------------------------------ gated population evaluation (fake backend)

class FakeBackend:
    """Gate passes iff kp_x >= 300; every pendulum rollout 'succeeds'. Records every task kind it was handed."""

    def __init__(self):
        self.kinds = []

    def run(self, tasks):
        out = {}
        for t in tasks:
            self.kinds.append(t.get("kind", "world"))
            if t.get("kind") == "gate":
                ok = t["params"]["kp_x"] >= 300.0
                out[t["task_id"]] = {"task_id": t["task_id"], "pass": ok, "first_fail": None if ok else ["c", 0.05, 1.0, ["Y"]]}
            else:
                out[t["task_id"]] = {"task_id": t["task_id"], "success": True, "error": "fake", "cost": 1.25}
        return out


def test_gate_failure_costs_constant_and_launches_no_rollout(tmp_path):
    base = gos.encode(gos.named_params("tuned_v2_oldK"))
    bad = base.copy()
    bad[0] = np.log10(160.0)           # kp_x = 160 -> gate fails in the fake
    fb = FakeBackend()
    costs = ns.evaluate_population_gated([bad], backend=fb, worlds=ns.search_worlds(), cfg_dir=tmp_path,
                                         hold_s=10.0, log_path=tmp_path / "e.jsonl")
    assert costs == [ns.GATE_FAIL_COST]
    assert set(fb.kinds) == {"gate"}
    rec = json.loads((tmp_path / "e.jsonl").read_text())
    assert rec["gate_pass"] is False and rec["n_worlds"] == 0


def test_gate_pass_runs_all_16_worlds_with_racing(tmp_path):
    base = gos.encode(gos.named_params("tuned_v2_oldK"))
    fb = FakeBackend()
    costs = ns.evaluate_population_gated([base], backend=fb, worlds=ns.search_worlds(), cfg_dir=tmp_path, hold_s=10.0)
    assert costs == [pytest.approx(1.25)]
    assert fb.kinds.count("gate") == 1 and fb.kinds.count("world") == 16


# ------------------------------------------------------------------ worker-count rule / watcher

def test_target_workers_rule():
    assert ns is not None
    assert ww.target_workers(80.0) == 0                 # westeros at load ~80/72
    assert ww.target_workers(0.0) == 62                 # floor(64.8 - 0 - 2)
    assert ww.target_workers(50.0) == 12
    assert ww.target_workers(62.8) == 0                 # floor(64.8-62.8-2) = 0
    assert ww.target_workers(61.0) == 1
    assert ww.target_workers(1000.0) == 0               # never negative
    assert ww.target_workers(10.0, ncpu=16) == 2        # floor(14.4-10-2)


def test_decide_does_not_shrink_for_its_own_load_and_stops_when_load_rises():
    # 10 own workers, load 30 (they are part of it): the load WITHOUT them is 20 -> 42 total allowed
    assert ww.decide(30.0, 10) == ww.target_workers(20.0) - 10 > 0
    # other users arrive: load 90 with 10 own workers -> others 80 -> target 0 -> stop all 10
    assert ww.decide(90.0, 10) == -10
    assert ww.decide(80.0, 0) == 0
    assert ww.decide(0.0, 0, cap=5) == 5                # cap respected
    assert ww.decide(0.0, 8, cap=5) == -3


def test_worker_drains_on_sigterm(tmp_path):
    q = tmp_path / "q"
    for d in ("todo", "claimed", "done"):
        (q / d).mkdir(parents=True)
    p = subprocess.Popen([sys.executable, str(REPO / "tools" / "diagnostics" / "goal1_noisy_search.py"), "worker",
                          "--queue", str(q), "--procs", "1"], cwd=REPO, env=dict(os.environ, OMP_NUM_THREADS="1"),
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(6.0)
    assert p.poll() is None and ww.alive(p.pid)
    p.send_signal(signal.SIGTERM)
    p.wait(timeout=30)
    assert p.returncode == 0
