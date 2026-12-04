"""Stage gain schedule at the Goal 1 LQR handoff (WP7 arm A, 2026-12-03), SIM ONLY.

Every test checks the DOWNSTREAM effect (what the live controller / monitor / rollout did), not
that a flag parsed (CLAUDE.md s7):

* every new harness knob at its default reproduces the pre-change harness bit for bit;
* a schedule whose catch set equals the swing-up set changes nothing (gain_interp: bit for bit;
  torque_blend: to float rounding);
* the blend weight is continuous and monotone; a blend lowers the per-tick torque step vs a hard
  switch, and the live controller ends on the catch set;
* the stage rate guard is the production monitor with the modelrate r3_flip_hold limits, and a
  trip ends the rollout;
* controller_overrides reach the controller;
* the fork-shared swing-up used by the search equals a full rollout exactly;
* the catchsched YAML re-parses through the real parser with every intended field.
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

mujoco = pytest.importorskip("mujoco")

import tools.diagnostics.goal1_catchsched_search as cs  # noqa: E402
import tools.diagnostics.pendulum_goal1_cascade_sim as sim  # noqa: E402
from tools.diagnostics.pendulum_goal1_cascade_sim import (  # noqa: E402
    REALISTIC_ENCODER, STOCK_CONFIG, make_rig, run_goal1_cascade_sim,
)

FIXTURE = REPO_ROOT / "tests" / "mujoco" / "fixtures" / "goal1_cascade_sim_head_e6ff0f0.json"
V2 = REPO_ROOT / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v2.yaml"
MODELRATE = REPO_ROOT / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v2_modelrate.yaml"
# A catch set that DIFFERS from the stock (friction_ff) config the FLIP runs use: tuned_v2's
# x/y/z gains with lambda diagonal shaping ON (stock: kp_x 400 ... and shaping OFF).
CATCH_GAINS = {"kp_x": 368.22, "kd_x": 20.636, "kp_y": 2799.701, "kd_y": 18.576,
               "kp_z": 2369.276, "kd_z": 30.608}


@pytest.fixture(scope="module")
def rig():
    return make_rig()


def _run(rig, **kw):
    return run_goal1_cascade_sim(rig["model"], hanging_angle=rig["hanging_angle"],
                                 inverted_angle=rig["inverted_angle"],
                                 constants=rig["constants"], arm_q=rig["arm_q"], **kw)


def _rt(d):
    return json.loads(json.dumps(d, default=float))


# Stock (friction_ff) config, truth sensing: switches at ~2.1 s, so a schedule is exercised fast.
FLIP = dict(encoder=None, hold_s=0.6, duration_s=4.0)


@pytest.fixture(scope="module")
def flip_ref(rig):
    return _rt(_run(rig, track_history=True, **FLIP))


# ------------------------------------------------------------------ defaults
def test_new_knobs_at_default_reproduce_head_bit_for_bit(rig):
    ref = json.loads(FIXTURE.read_text())["enc"]
    new = _rt(_run(rig, encoder=dict(REALISTIC_ENCODER), seed=3, hold_s=0.5, duration_s=3.0,
                   controller_overrides=None, catch_schedule=None, rate_guard=None,
                   extra_metrics=False, switch_hook=None, fall_abort_rad=None))
    new.pop("history"); new.pop("conditions")
    ref = dict(ref); ref.pop("history", None)
    assert "wp7" not in new and "fall_abort" not in new
    assert new == ref, [k for k in ref if new.get(k) != ref[k]]


def test_flip_reference_switches(flip_ref):
    assert flip_ref["switched"] and flip_ref["switch"]["t_s"] < 3.0


# ------------------------------------------------------------------ identity schedules
def _base_gains():
    from controller_core.x_axis_cartesian_impedance import CartesianImpedanceConfig
    c = CartesianImpedanceConfig.from_controller_yaml_section(
        yaml.safe_load(STOCK_CONFIG.read_text())["controller"])
    return {k: float(getattr(c, k)) for k in sim.CATCH_GAIN_FIELDS}, bool(c.lambda_diagonal_shaping)


def test_identity_gain_interp_is_bit_identical(rig, flip_ref):
    g, lds = _base_gains()
    r = _rt(_run(rig, track_history=True, catch_schedule={
        "gains": g, "lambda_diagonal_shaping": lds, "blend_s": 0.1, "method": "gain_interp"}, **FLIP))
    for k in ("history", "max_abs_phi_after_switch_rad", "final_abs_phi_rad", "envelope", "switch"):
        assert r[k] == flip_ref[k], k
    assert r["wp7"]["catch_schedule"]["n_ticks_applied"] > 0      # it really ran


def test_identity_torque_blend_matches_to_rounding(rig, flip_ref):
    g, lds = _base_gains()
    r = _rt(_run(rig, track_history=True, catch_schedule={
        "gains": g, "lambda_diagonal_shaping": lds, "blend_s": 0.1, "method": "torque_blend"},
        **FLIP))
    a = np.array([h["tau_ctrl_applied"] for h in r["history"]])
    b = np.array([h["tau_ctrl_applied"] for h in flip_ref["history"]])
    assert a.shape == b.shape
    assert np.max(np.abs(a - b)) < 1e-6
    assert abs(r["final_abs_phi_rad"] - flip_ref["final_abs_phi_rad"]) < 1e-6


# ------------------------------------------------------------------ blend
def test_blend_weight_continuous_monotone():
    for shape in sim.CATCH_BLEND_SHAPES:
        ts = np.linspace(-0.05, 0.35, 401)
        w = np.array([sim.blend_weight(t, 0.3, shape) for t in ts])
        assert w[0] == 0.0 and w[-1] == 1.0
        assert np.all(np.diff(w) >= -1e-15)
        assert np.max(np.abs(np.diff(w))) < 0.02          # no jump anywhere
    assert sim.blend_weight(0.0, 0.0) == 1.0              # hard switch
    # smoothstep: zero slope at both ends
    e = 1e-4
    assert sim.blend_weight(e, 0.3, "smooth") < 1e-6
    assert 1.0 - sim.blend_weight(0.3 - e, 0.3, "smooth") < 1e-6


@pytest.mark.parametrize("method", ["gain_interp", "torque_blend"])
def test_blend_reaches_catch_set_and_softens_the_step(rig, method):
    sched = {"gains": CATCH_GAINS, "lambda_diagonal_shaping": True, "method": method}
    hard = _run(rig, catch_schedule=dict(sched, blend_s=0.0), extra_metrics=True, **FLIP)
    soft = _run(rig, catch_schedule=dict(sched, blend_s=0.2, blend_shape="smooth"),
                extra_metrics=True, **FLIP)
    for r in (hard, soft):
        c = r["wp7"]["catch_schedule"]
        assert set(c["final_gains"]) == set(sim.CATCH_GAIN_FIELDS)
        assert {k: c["final_gains"][k] for k in CATCH_GAINS} == pytest.approx(CATCH_GAINS)  # catch set live
        assert c["final_lambda_diagonal_shaping"] is True
        assert c["weight_first_last"][1] == 1.0
    assert soft["wp7"]["catch_schedule"]["weight_first_last"][0] == 0.0
    hs = np.asarray(hard["wp7"]["torque_step"]["max_step_dtau_blend_nm"])
    ss = np.asarray(soft["wp7"]["torque_step"]["max_step_dtau_blend_nm"])
    bump = np.asarray(hard["wp7"]["torque_step"]["switch_hard_bump_nm"])
    assert bump.max() > 1.0                       # the two gain sets really differ at the switch
    if method == "torque_blend":
        # the hard switch's per-tick step carries the whole bump; the blend spreads it
        assert ss.max() < 0.5 * hs.max(), (ss, hs)


def test_validated_catch_schedule_rejects_unknown_and_unschedulable():
    with pytest.raises(ValueError):
        sim.validated_catch_schedule({"gains": {}, "blend": 0.1})
    with pytest.raises(ValueError):
        sim.validated_catch_schedule({"gains": {"y_corridor_kp": 1.0}})
    with pytest.raises(ValueError):
        sim.validated_catch_schedule({"gains": {"ki_y": 1.0}})


def test_apply_catch_set_reaches_set_gains_and_cfg_only_fields():
    """kp_rot (set_gains) and kp_rot_wrist (cfg-only, not in set_gains) both land on cfg."""
    import copy
    from controller_core.x_axis_cartesian_impedance import (CartesianImpedanceConfig,
                                                            XAxisCartesianImpedanceController)
    c = CartesianImpedanceConfig.from_controller_yaml_section(yaml.safe_load(V2.read_text())["controller"])
    ctrl = XAxisCartesianImpedanceController(copy.deepcopy(c))
    sched = sim.validated_catch_schedule({"gains": {"kp_rot": 1.5, "kd_rot": 2.5, "kp_rot_wrist": 3.5,
                                                    "kd_rot_wrist": 4.5, "kp_x": 5.5},
                                          "lambda_diagonal_shaping": False})
    sim._apply_catch_set(ctrl, sched)
    for k, v in sched["gains"].items():
        assert getattr(ctrl.cfg, k) == v, k
    assert ctrl.cfg.lambda_diagonal_shaping is False
    assert ctrl.cfg.kd_joint == c.kd_joint and ctrl.cfg.kp_posture == c.kp_posture
    with pytest.raises(ValueError):
        sim.validated_catch_schedule({"gains": {"kd_x": -1.0}})
    with pytest.raises(ValueError):
        sim.validated_catch_schedule({"method": "swap"})


# ------------------------------------------------------------------ rate guard / overrides
def test_stage_rate_limits_are_modelrate_r3_flip_hold():
    lim = sim.stage_rate_limits(MODELRATE, "r3_flip_hold")
    env = yaml.safe_load(MODELRATE.read_text())["envelopes"]["r3_flip_hold"]
    assert lim.tcp_rate_source == "model"
    assert lim.qd_max_radps == env["max_joint_velocity_radps"] == 3.0
    assert lim.max_tcp_speed_mps == env["max_tcp_speed_mps"] == 1.5
    assert lim.max_tcp_accel_mps2 == env["max_tcp_accel_mps2"] == 17.1
    assert lim.accel_gap_cycles == env["accel_gap_cycles"] == 2
    assert lim.max_qd_hf_rms_radps == env["max_qd_hf_rms_radps"] == 0.03
    assert lim.guard_profile == "workspace"


def test_rate_guard_records_and_a_tight_limit_trips(rig, flip_ref):
    lim = sim.stage_rate_limits(MODELRATE, "r3_flip_hold")
    ok = _run(rig, rate_guard={"limits": lim}, **FLIP)
    rg = ok["wp7"]["rate_guard"]
    assert rg["n_checks"] == ok["steps_completed"] and rg["max"]["tcp_speed_mps"] > 0.3
    # the guard observes, it does not steer: trajectory unchanged while it does not trip
    assert ok["final_abs_phi_rad"] == pytest.approx(flip_ref["final_abs_phi_rad"], abs=0)
    tight = replace(lim, max_tcp_speed_mps=0.05, speed_max_consecutive_violations=1)
    tr = _run(rig, rate_guard={"limits": tight}, **FLIP)
    assert tr["guard_fired"] and tr["guard_reason"].startswith("rate_guard:")
    assert "TCP speed" in tr["guard_reason"] and tr["guard_t_s"] < 1.0


def test_controller_overrides_reach_the_controller(rig):
    a = _run(rig, config_path=V2, track_history=True, encoder=None, duration_s=0.2, hold_s=0.1)
    b = _run(rig, config_path=V2, track_history=True, encoder=None, duration_s=0.2, hold_s=0.1,
             controller_overrides={"friction_feedforward": True})
    assert b["conditions"]["controller_overrides"] == {"friction_feedforward": True}
    ta = np.array([h["tau_ctrl_applied"] for h in a["history"]])
    tb = np.array([h["tau_ctrl_applied"] for h in b["history"]])
    assert np.max(np.abs(ta - tb)) > 1e-3


# ------------------------------------------------------------------ search plumbing
def test_box_respects_the_caps():
    from controller_core.x_axis_cartesian_impedance import CartesianImpedanceConfig
    c = CartesianImpedanceConfig.from_controller_yaml_section(yaml.safe_load(V2.read_text())["controller"])
    for k, v in cs.V2_CAPS.items():
        assert float(getattr(c, k)) == pytest.approx(v), k
    hi = dict(zip(cs.PARAM_NAMES, [b[1] for b in cs.BOUNDS]))
    assert hi["kd_x"] <= 84.0
    assert 10 ** hi["log10_kp_y"] == pytest.approx(c.kp_y) and hi["kd_y"] == pytest.approx(c.kd_y)
    assert 10 ** hi["log10_kp_z"] == pytest.approx(c.kp_z) and hi["kd_z"] == pytest.approx(c.kd_z)
    assert hi["kp_rot"] == pytest.approx(c.kp_rot) and hi["kd_rot"] == pytest.approx(c.kd_rot)
    lo = dict(zip(cs.PARAM_NAMES, [b[0] for b in cs.BOUNDS]))
    assert lo["kp_rot"] >= 0.0 and lo["kd_rot"] >= 0.0
    d = cs.decode([b[1] for b in cs.BOUNDS])
    # translational six + task rotation; posture / joint damping / wrist PD stay at tuned_v2
    assert set(d["catch_schedule"]["gains"]) == set(sim.CATCH_XYZ_FIELDS) | {"kp_rot", "kd_rot"}
    # 14-dim records (runs 1-2) still decode, without rotation gains
    assert set(cs.decode(cs.X0[:14])["catch_schedule"]["gains"]) == set(sim.CATCH_XYZ_FIELDS)
    assert len(cs.X0) == len(cs.BOUNDS) == len(cs.PARAM_NAMES) == len(cs.INTEGRALITY)
    for v, (lo, hi_) in zip(cs.X0, cs.BOUNDS):
        assert lo <= v <= hi_


def test_scenarios_seeded_balanced_and_disjoint():
    a, b = cs.search_scenarios(), cs.search_scenarios()
    assert a == b
    v = cs.validation_scenarios()
    assert len(v) == 50 and all(s["delay"] == 3 for s in v)
    assert not ({s["seed"] for s in a} & {s["seed"] for s in v})
    assert sum(s["delay"] == 5 for s in a) == 4
    assert sum(s["fric"] == 0.3 for s in a) == 8 and sum(s["ffw"] for s in a) == 8
    assert sum(s["fric"] == 0.3 for s in v) == 25 and sum(s["ffw"] for s in v) == 25
    lats = {s["latency_ms"] for s in a + v}
    assert lats <= {2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0}
    assert all(0.95 <= s["rod"] <= 1.05 for s in a + v)


def test_fork_shared_swingup_equals_full_rollout():
    """Two candidates forked off one swing-up == the same candidates as full rollouts."""
    scen = cs.search_scenarios()[0]
    xs = [list(cs.X0), [lo + 0.7 * (hi - lo) for lo, hi in cs.BOUNDS]]
    forked = cs.eval_task((scen, xs))
    for x, f in zip(xs, forked):
        full = cs._full_job((scen, cs.decode(x), {}))
        assert "error" not in f, f
        assert f["switched"], "scenario 0 must reach the switch for this test to mean anything"
        for k in ("flip_and_hold", "hold_s", "final_abs_phi", "max_abs_phi_after_switch",
                  "switch_t_s", "abs_s_switch", "rate_max", "torque_step", "y_dev", "z_dev",
                  "tail_1s_max_abs_phi", "cost", "guard_reason"):
            assert _rt(f[k]) == _rt(full[k]), k


def test_catchsched_config_reparses(tmp_path):
    d = cs.decode(cs.X0)
    p = cs.write_catchsched_config(tmp_path / "c.yaml", d, header="# test\n")
    raw = yaml.safe_load(p.read_text())
    assert "hardware" not in raw
    got = cs.load_catch_schedule(p)
    assert set(d["catch_schedule"]["gains"]) >= {"kp_rot", "kd_rot"}
    for k in d["catch_schedule"]["gains"]:      # swing-up = tuned_v2, catch = the catch set
        assert getattr(got["base_cfg"], k) == pytest.approx(cs.V2_CAPS.get(k, getattr(got["base_cfg"], k)))
        assert getattr(got["catch_cfg"], k) == pytest.approx(d["catch_schedule"]["gains"][k])
    assert got["base_cfg"].kp_rot == pytest.approx(40.26) and got["catch_cfg"].kp_rot == pytest.approx(0.0)
    assert got["base_cfg"].kp_x == pytest.approx(368.22) and got["base_cfg"].kd_x == pytest.approx(20.636)
    assert got["base_cfg"].lambda_diagonal_shaping is True
    assert got["catch_cfg"].lambda_diagonal_shaping is False
    # posture / joint damping / wrist PD identical between the two parsed configs
    for k in ("kp_posture", "kd_posture", "kd_joint", "kp_rot_wrist", "kd_rot_wrist"):
        assert getattr(got["catch_cfg"], k) == getattr(got["base_cfg"], k)
    assert got["lqr"]["K"] == pytest.approx(d["K"])
    # same stage rate guards as the modelrate config
    assert sim.stage_rate_limits(p, "r3_flip_hold") == sim.stage_rate_limits(MODELRATE, "r3_flip_hold")


def test_bump_rule():
    ts = {"max_step_dtau_blend_nm": [3.0, 1.0, 1.0, 0.1, 0.1, 0.1],
          "max_step_dtau_pre_switch_500ms_nm": [1.0, 1.0, 1.0, 0.1, 0.1, 0.1]}
    b = cs.bump_check(ts)
    assert b["ok"] is False and b["worst_joint"] == 0 and b["ratio"] == pytest.approx(2.0)
    ts["max_step_dtau_blend_nm"][0] = 1.4
    assert cs.bump_check(ts)["ok"] is True
    assert math.isclose(cs.bump_check(ts)["ratio"], 1.4 / 1.5)   # joint 0 vs max(1.5x1.0, 1.5 Nm)
