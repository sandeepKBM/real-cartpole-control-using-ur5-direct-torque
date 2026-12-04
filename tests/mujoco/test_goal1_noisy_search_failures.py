"""Failure-class and selection-rule tests for tools/diagnostics/goal1_noisy_search.py (pure logic)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.diagnostics import goal1_noisy_search as ns  # noqa: E402


def test_failure_reason_classes_and_precedence():
    assert ns.failure_reason({"success": True}) is None
    assert ns.failure_reason({"success": False, "error": "x"}) == "error"
    mm = {"t_s": 0.18, "reason": "rate_guard: model/measured TCP motion mismatch: |dp|"}
    osc = {"t_s": 3.0, "reason": "rate_guard: joint velocity oscillation: high-frequency"}
    assert ns.failure_reason({"success": False, "rate_trip": mm}) == "mismatch"
    assert ns.failure_reason({"success": False, "rate_trip": osc}) == "oscillation"
    assert ns.failure_reason({"success": False, "rate_trip": {"t_s": 1.0, "reason": "TCP acceleration 19 m/s^2"}}) == "tcp_rate"
    # the EARLIER of rate trip and harness guard wins
    assert ns.failure_reason({"success": False, "rate_trip": mm, "harness_guard": "|qd| > 3.0 rad/s",
                              "harness_guard_t_s": 5.0}) == "mismatch"
    assert ns.failure_reason({"success": False, "rate_trip": osc, "harness_guard": "|qd| > 3.0 rad/s",
                              "harness_guard_t_s": 2.0}) == "qd_gt_3"
    assert ns.failure_reason({"success": False, "switched": False}) == "no_switch"
    assert ns.failure_reason({"success": False, "switched": True, "held": False}) == "hold_failed"
    assert ns.failure_reason({"success": False, "tip_trip": "tip_floor"}) == "tip_floor"
    assert ns.failure_counts([{"success": True}, {"success": False, "switched": True},
                              {"success": False, "switched": True}]) == {"hold_failed": 2}


def test_select_best_rule(tmp_path):
    f = tmp_path / "e.jsonl"
    rows = [{"key": "a", "cost": 1.0, "gate_pass": True, "n_worlds": 4, "gen": 0, "n_success": 1, "params": {}},
            {"key": "b", "cost": 3.0, "gate_pass": True, "n_worlds": 16, "gen": 1, "n_success": 9, "params": {"k": 1}},
            {"key": "c", "cost": 2.5, "gate_pass": True, "n_worlds": 16, "gen": 2, "n_success": 10, "params": {"k": 2}},
            {"key": "d", "cost": 0.1, "gate_pass": False, "n_worlds": 0, "gen": 2, "n_success": 0, "params": {}}]
    f.write_text("\n".join(json.dumps(r) for r in rows))
    assert ns.select_best(f)["key"] == "c"
    f.write_text(json.dumps(rows[0]))
    with pytest.raises(ValueError):
        ns.select_best(f)
