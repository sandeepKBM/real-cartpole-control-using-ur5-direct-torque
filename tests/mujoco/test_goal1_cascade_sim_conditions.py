"""Real-arm conditions in the Goal 1 sim harness (WP3, 2026-12-03).

Every test asserts the DOWNSTREAM EFFECT (what the adapter / model / cascade object holds, or what
the rollout did), not that a flag was accepted (CLAUDE.md s7).

(a) defaults reproduce the pre-change harness bit-for-bit (fixture generated from unmodified HEAD e6ff0f0);
(b) actuation delay N shifts the applied controller torque by N steps;
(c) a params bundle reaches the Goal1Cascade object and matches ``cascade_factory_from_params``;
(d) frictionloss / rod scaling change the compiled model and are restored;
(e) guard_profile / workspace_volume reach the safety monitor; a tiny volume trips (TCP and tip);
plus the robust-search plumbing (scenario sets, job kwargs, resume-world pinning).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

mujoco = pytest.importorskip("mujoco")

import tools.diagnostics.pendulum_goal1_cascade_sim as sim  # noqa: E402
import tools.diagnostics.pendulum_goal1_robust_search as rs  # noqa: E402
from tools.diagnostics.pendulum_goal1_cascade_sim import (  # noqa: E402
    REALISTIC_ENCODER, STOCK_CONFIG, make_rig, params_bundle_kwargs, perturbed_model,
    run_goal1_cascade_sim, split_bundle_kwargs,
)

FIXTURE = REPO_ROOT / "tests" / "mujoco" / "fixtures" / "goal1_cascade_sim_head_e6ff0f0.json"
BUNDLE = REPO_ROOT / "config" / "real_pendulum_goal1_params.json"
V2_CONFIG = REPO_ROOT / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v2.yaml"


@pytest.fixture(scope="module")
def rig():
    return make_rig()


def _run(rig, **kw):
    return run_goal1_cascade_sim(rig["model"], hanging_angle=rig["hanging_angle"],
                                 inverted_angle=rig["inverted_angle"],
                                 constants=rig["constants"], arm_q=rig["arm_q"], **kw)


def _roundtrip(d: dict) -> dict:
    return json.loads(json.dumps(d, default=float))


# ----------------------------------------------------------------- (a) bit-for-bit
CASES = {
    "truth": dict(encoder=None, hold_s=0.5, duration_s=14.0),
    "enc": dict(encoder=dict(REALISTIC_ENCODER), seed=3, hold_s=0.5, duration_s=3.0),
}


@pytest.mark.parametrize("case", ["truth", "enc"])
def test_defaults_reproduce_head_bit_for_bit(rig, case):
    ref = json.loads(FIXTURE.read_text())[case]
    for explicit_defaults in (False, True):
        kw = dict(CASES[case])
        if explicit_defaults:  # spelling every new knob at its default must change nothing
            kw.update(actuation_delay_steps=0, guard_profile=None, workspace_volume=None,
                      frictionloss_scale=1.0, rod_scale=1.0, cascade_constants=None)
        new = _roundtrip(_run(rig, **kw))
        new.pop("history")
        new.pop("conditions")          # new, additive block
        ref_c = dict(ref)
        ref_c.pop("history", None)
        assert new == ref_c, [k for k in ref_c if new.get(k) != ref_c[k]]


def test_conditions_block_records_defaults(rig):
    out = _run(rig, duration_s=0.1)
    c = out["conditions"]
    assert c["actuation_delay_steps"] == 0 and c["guard_profile"] == "workspace"
    assert c["workspace_volume"] is None and c["frictionloss_scale"] == 1.0 and c["rod_scale"] == 1.0
    assert c["config_path"] == str(STOCK_CONFIG)
    assert c["lqr_K"] == pytest.approx(sim.LQR_K)


# ----------------------------------------------------------------- (b) delay
@pytest.mark.parametrize("n", [0, 1, 3])
def test_delay_shifts_applied_controller_torque(rig, n):
    out = _run(rig, duration_s=0.4, track_history=True, actuation_delay_steps=n)
    h = out["history"]
    assert out["conditions"]["actuation_delay_steps"] == n
    assert len(h) == 200 and not out["guard_fired"]
    assert any(max(abs(v) for v in r["tau_ctrl_commanded"]) > 1e-6 for r in h), "no torque commanded"
    for k in range(len(h)):
        if k < n:
            assert h[k]["tau_ctrl_applied"] == [0.0] * 6
        else:
            assert h[k]["tau_ctrl_applied"] == h[k - n]["tau_ctrl_commanded"]


def test_delay_changes_the_trajectory(rig):
    a = _run(rig, duration_s=1.0, track_history=True)["history"]
    b = _run(rig, duration_s=1.0, track_history=True, actuation_delay_steps=3)["history"]
    assert max(abs(x["x_dev"] - y["x_dev"]) for x, y in zip(a, b)) > 1e-5


# ----------------------------------------------------------------- (c) bundle -> cascade
def test_bundle_values_reach_the_cascade_object(rig, monkeypatch):
    seen = {}
    real_cls = sim.Goal1Cascade

    class Spy(real_cls):
        def __init__(self, **kw):
            seen.update(kw)
            super().__init__(**kw)

    monkeypatch.setattr(sim, "Goal1Cascade", Spy)
    bundle = json.loads(BUNDLE.read_text())
    # A distinguishable bundle: every consumed number differs from the module defaults.
    b = json.loads(json.dumps(bundle))
    b["swingup"]["k_e"] = 123.5
    b["swingup"]["a_max"] = 5.25
    b["lqr"]["K"] = [-1.0, -2.0, 3.0, 4.0]
    b["lqr"]["a_max"] = 8.5
    b["lqr"]["v_max"] = 0.75
    b["switch"]["s_switch"] = 0.9
    b["switch"]["phi_switch_max_rad"] = 0.2
    b["constants"]["mgr"] = 0.03
    kw, est = split_bundle_kwargs(params_bundle_kwargs(b))
    assert est == {"n": 8, "order": 2}
    _run(rig, duration_s=0.02, **kw)
    assert seen["swingup"]["k_e"] == 123.5 and seen["swingup"]["a_max"] == 5.25
    assert np.asarray(seen["K"]).tolist() == [-1.0, -2.0, 3.0, 4.0]
    assert (seen["lqr_a_max"], seen["v_max"]) == (8.5, 0.75)
    assert (seen["s_switch"], seen["phi_switch_max_rad"]) == (0.9, 0.2)
    assert seen["mgr"] == 0.03 and seen["omega"] == pytest.approx(bundle["constants"]["omega"])
    assert seen["mode"] == "flip_hold"


def test_bundle_matches_hardware_cascade_factory(rig, monkeypatch):
    """Same bundle -> same Goal1Cascade fields as the REAL loop's factory (import only; no I/O)."""
    pot = pytest.importorskip("hardware.pendulum_osc_transport")
    from controller_core.cartpole.real_contracts import PendulumCalibration
    bundle = json.loads(BUNDLE.read_text())
    cal = PendulumCalibration(zero_counts=8000, sign=1,
                              hanging_angle_sim=bundle["hanging_angle_sim"],
                              inverted_angle_sim=bundle["inverted_angle_sim"],
                              asset="sim", arm_q=[0.0] * 6, source="test")
    real = pot.cascade_factory_from_params(bundle, cal)("flip_hold")
    seen = {}
    real_cls = sim.Goal1Cascade

    class Spy(real_cls):
        def __init__(self, **kw):
            seen["obj"] = self
            super().__init__(**kw)

    monkeypatch.setattr(sim, "Goal1Cascade", Spy)
    kw, _ = split_bundle_kwargs(params_bundle_kwargs(BUNDLE))
    out = _run(rig, duration_s=0.02, **kw)
    mine = seen["obj"]
    for f in ("omega", "i_pivot", "mgr", "e_top", "k_e", "a_max", "k_pos", "k_vel",
              "kick_amplitude_m", "kick_duration_s", "lqr_a_max", "v_max", "s_switch",
              "phi_switch_max_rad", "dt"):
        assert getattr(mine, f) == pytest.approx(getattr(real, f), rel=1e-12), f
    assert np.allclose(mine.K, real.K, rtol=0, atol=0)
    # the bundle actually flows through the rollout's recorded conditions + provenance hash
    assert out["conditions"]["params_bundle"]["path"] == str(BUNDLE)
    assert len(out["conditions"]["params_bundle"]["sha256"]) == 64


def test_bundle_schema_errors_are_loud():
    with pytest.raises(ValueError, match="missing sections"):
        params_bundle_kwargs({"constants": {}})


# ----------------------------------------------------------------- (d) model perturbation
def _arm_dofs(model):
    return [int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)])
            for n in sim._JOINTS]


def test_frictionloss_scale_changes_model_and_restores(rig):
    model = rig["model"]
    dofs = _arm_dofs(model)
    base = model.dof_frictionloss.copy()
    assert base[dofs].min() > 0.0
    with perturbed_model(model, frictionloss_scale=1.5):
        assert np.allclose(model.dof_frictionloss[dofs], 1.5 * base[dofs])
        other = [i for i in range(model.nv) if i not in dofs]
        assert np.array_equal(model.dof_frictionloss[other], base[other])  # hinge untouched
    assert np.array_equal(model.dof_frictionloss, base)
    with pytest.raises(RuntimeError):
        with perturbed_model(model, frictionloss_scale=0.7, rod_scale=1.1):
            raise RuntimeError("boom")
    assert np.array_equal(model.dof_frictionloss, base)       # restored on error too


def test_rollout_sees_scaled_friction_then_restores(rig, monkeypatch):
    model = rig["model"]
    dofs = _arm_dofs(model)
    base = model.dof_frictionloss.copy()
    got = {}
    real_build = sim.build_initial_state_and_adapter

    def spy(m, *a, **k):
        got["fric"] = m.dof_frictionloss[dofs].copy()
        return real_build(m, *a, **k)

    monkeypatch.setattr(sim, "build_initial_state_and_adapter", spy)
    out = _run(rig, duration_s=0.05, frictionloss_scale=0.7)
    assert np.allclose(got["fric"], 0.7 * base[dofs])
    assert out["conditions"]["frictionloss_scale"] == 0.7
    assert np.array_equal(model.dof_frictionloss, base)


def test_friction_scale_changes_the_dynamics(rig):
    a = _run(rig, duration_s=1.0, track_history=True)["history"]
    b = _run(rig, duration_s=1.0, track_history=True, frictionloss_scale=1.5)["history"]
    assert max(abs(x["x_dev"] - y["x_dev"]) for x, y in zip(a, b)) > 1e-6


def test_rod_scale_scales_mgr_and_inertia_not_omega(rig):
    from simulation.ur5e_pendulum_compose import derive_pendulum_constants
    model = rig["model"]
    base_mass = model.body_mass.copy()
    base_inertia = model.body_inertia.copy()
    c0 = derive_pendulum_constants(model, rig["arm_q"])
    with perturbed_model(model, rod_scale=1.1):
        c1 = derive_pendulum_constants(model, rig["arm_q"])
    assert c1.mgr_nm / c0.mgr_nm == pytest.approx(1.1, rel=1e-3)
    assert c1.i_pivot_kgm2 / c0.i_pivot_kgm2 == pytest.approx(1.1, rel=1e-3)
    assert c1.omega_natural_radps == pytest.approx(c0.omega_natural_radps, rel=1e-3)
    assert np.array_equal(model.body_mass, base_mass) and np.array_equal(model.body_inertia, base_inertia)
    c2 = derive_pendulum_constants(model, rig["arm_q"])
    assert c2.mgr_nm == c0.mgr_nm


def test_perturbation_rejects_nonpositive_scales(rig):
    with pytest.raises(ValueError):
        with perturbed_model(rig["model"], frictionloss_scale=0.0):
            pass


# ----------------------------------------------------------------- (e) guard profile / volume
def _hang_positions(rig):
    model = rig["model"]
    d = mujoco.MjData(model)
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "/pendulum_hinge")
    d.qpos[:6] = rig["arm_q"]
    d.qpos[model.jnt_qposadr[jid]] = rig["hanging_angle"]
    mujoco.mj_forward(model, d)
    tcp = d.site_xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")].copy()
    tip = d.site_xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "/pendulum_tip_site")].copy()
    return tcp, tip


def test_guard_profile_reaches_the_monitor(rig):
    for prof in ("workspace", "legacy_tube"):
        out = _run(rig, duration_s=0.05, guard_profile=prof)
        assert out["conditions"]["guard_profile"] == prof     # read back from adapter.safety_monitor.cfg
    with pytest.raises(ValueError):
        _run(rig, duration_s=0.05, guard_profile="nonsense")


def test_tuned_v2_config_is_applied_not_the_default(rig):
    out = _run(rig, duration_s=0.05, config_path=V2_CONFIG)
    assert out["conditions"]["config_path"] == str(V2_CONFIG)
    ctrl = yaml.safe_load(V2_CONFIG.read_text())["controller"]
    assert ctrl["lambda_diagonal_shaping"] is True
    # and it is a different controller than the stock one: the rollouts diverge
    a = _run(rig, duration_s=0.6, track_history=True)["history"]
    b = _run(rig, duration_s=0.6, track_history=True, config_path=V2_CONFIG)["history"]
    assert max(abs(x["x_dev"] - y["x_dev"]) for x, y in zip(a, b)) > 1e-6


def test_tiny_volume_trips_on_the_fk_body_points(rig):
    tcp, tip = _hang_positions(rig)
    vol = {"margin_m": 0.0, "planes": [{"name": "ceiling", "normal": [0, 0, 1],
                                        "offset_m": float(tcp[2]) - 0.5}]}   # tcp is 0.5 m above
    out = _run(rig, duration_s=0.2, workspace_volume=vol)
    assert out["guard_fired"] and out["steps_completed"] == 0
    assert "crossed ceiling" in out["guard_reason"] and "tcp crossed" not in out["guard_reason"]
    assert out["conditions"]["workspace_volume"]["planes"][0]["name"] == "ceiling"


def _shared_point_model():
    from controller_core.workspace_points import PendulumGeometry, WorkspacePointModel

    cfg = yaml.safe_load(sim.STOCK_CONFIG.read_text())
    return WorkspacePointModel(pendulum=PendulumGeometry.from_section(cfg.get("pendulum") or {}))


def test_sim_uses_the_shared_fk_point_set_and_its_tip_matches_mujoco(rig):
    """Sim parity: the cascade sim's volume check runs on controller_core.workspace_points (the
    real loops' code), and that code's tip matches the MuJoCo pendulum_tip_site (< 2 mm)."""
    from controller_core.workspace_volume import workspace_volume_from_section

    model = rig["model"]
    pm = _shared_point_model()
    d = mujoco.MjData(model)
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "/pendulum_hinge")
    tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "/pendulum_tip_site")
    for th in np.linspace(-np.pi, np.pi, 25):
        d.qpos[:6] = rig["arm_q"]
        d.qpos[model.jnt_qposadr[jid]] = th
        mujoco.mj_forward(model, d)
        assert np.linalg.norm(pm.point_set(rig["arm_q"], th).get("pendulum_tip") - d.site_xpos[tip_id]) < 2e-3
    # One control step: the monitor's clearance is exactly the shared point set's at (arm_q, theta_start).
    vol = {"margin_m": 0.0, "planes": [
        {"name": "x_max", "normal": [1, 0, 0], "offset_m": 1.0}, {"name": "x_min", "normal": [-1, 0, 0], "offset_m": 1.0},
        {"name": "y_max", "normal": [0, 1, 0], "offset_m": 1.0}, {"name": "y_min", "normal": [0, -1, 0], "offset_m": 1.0},
        {"name": "ceiling", "normal": [0, 0, 1], "offset_m": 1.0}, {"name": "floor", "normal": [0, 0, -1], "offset_m": 0.1}]}
    out = _run(rig, duration_s=sim.CONTROL_DT, workspace_volume=vol)
    expect = workspace_volume_from_section(vol).check(pm.point_set(rig["arm_q"], rig["hanging_angle"]))
    assert out["conditions"]["workspace_min_clearance_m"] == pytest.approx(expect.min_clearance_m, abs=1e-12)
    assert expect.worst_point != "tcp"


def test_pendulum_tip_is_part_of_the_sim_point_set_at_the_seen_angle(rig):
    # At the w2=-90 pose the wrist balls sit below the hanging tip (measured: 4.1 cm over a
    # lift/elbow/wrist_1 grid), so no single plane isolates the tip. The one-step parity test
    # above shows the monitor runs on this point set; here: the tip follows the angle it is given
    # (chord L * 2 sin(dtheta/2)), and an unknown angle becomes the full sweep ball.
    pm = _shared_point_model()
    a = pm.point_set(rig["arm_q"], rig["hanging_angle"]).get("pendulum_tip")
    b = pm.point_set(rig["arm_q"], rig["hanging_angle"] + 0.1).get("pendulum_tip")
    assert np.linalg.norm(b - a) == pytest.approx(2 * 0.12 * np.sin(0.05), rel=1e-9)
    assert "pendulum_tip" in pm.point_set(rig["arm_q"], 0.0).names
    assert "pendulum_sweep" in pm.point_set(rig["arm_q"], None).names


def test_workspace_volume_yaml_loader(tmp_path):
    p = tmp_path / "wv.yaml"
    p.write_text(yaml.safe_dump({"workspace_volume": {"margin_m": 0.01, "planes": [
        {"name": "floor", "normal": [0, 0, -1], "offset_m": -0.05}]}}))
    assert sim.load_workspace_volume_yaml(p)["planes"][0]["name"] == "floor"
    bad = tmp_path / "bad.yaml"
    bad.write_text("foo: 1\n")
    with pytest.raises(ValueError):
        sim.load_workspace_volume_yaml(bad)


# ----------------------------------------------------------------- CLI end-to-end
def test_cli_flags_reach_the_rollout(tmp_path):
    vol = tmp_path / "wv.yaml"
    vol.write_text(yaml.safe_dump({"workspace_volume": {"margin_m": 0.0, "planes": [
        {"name": "floor", "normal": [0, 0, -1], "offset_m": 5.0}]}}))   # z >= -5: never trips
    out = tmp_path / "o.json"
    rc = sim.main(["--config", str(V2_CONFIG), "--params-json", str(BUNDLE),
                   "--actuation-delay-steps", "3", "--guard-profile", "legacy_tube",
                   "--workspace-volume-yaml", str(vol), "--frictionloss-scale", "1.5",
                   "--rod-scale", "0.9", "--duration-s", "0.1", "--output-json", str(out)])
    assert rc == 0
    c = json.loads(out.read_text())["results"][0]["conditions"]
    assert c["config_path"] == str(V2_CONFIG) and c["actuation_delay_steps"] == 3
    assert c["guard_profile"] == "legacy_tube" and c["frictionloss_scale"] == 1.5
    assert c["rod_scale"] == 0.9 and c["workspace_volume"]["planes"][0]["name"] == "floor"
    assert c["params_bundle"]["path"] == str(BUNDLE)


# ----------------------------------------------------------------- robust search plumbing
def test_search_defaults_are_unchanged():
    sc = rs.scenarios()
    assert len(sc) == 24 and {s[3:] for s in sc} == {(0, 1.0, 1.0)}
    assert [s[:3] for s in rs.stage1_scenarios(sc)] == list(rs.STAGE1)
    cand = rs.decode(rs.OLD_X0)
    job = rs.build_job(cand, (2.0, 0.0, 0), rs.STOCK_CONFIG, hold_s=2.0, duration_s=10.0)
    assert job["tag"] == "lat2.0_z+0_s0"           # historical tag, no suffix
    assert (job["actuation_delay_steps"], job["frictionloss_scale"], job["rod_scale"]) == (0, 1.0, 1.0)
    assert rs.old_x0_for() == rs.OLD_X0 or rs.old_x0_for() == pytest.approx(rs.OLD_X0)


def test_search_sets_are_balanced_and_deterministic():
    kw = dict(latencies=(2.0, 4.0, 6.0, 8.0, 10.0), delay_steps=(0, 3, 5),
              fric_scales=(0.7, 1.0, 1.5), rod_scales=(0.9, 1.0, 1.1))
    sc = rs.scenarios(**kw)
    assert sc == rs.scenarios(**kw)
    assert len(sc) == 5 * 3 * 2
    for idx, vals in ((3, {0, 3, 5}), (4, {0.7, 1.0, 1.5}), (5, {0.9, 1.0, 1.1})):
        col = [s[idx] for s in sc]
        assert set(col) == vals
        counts = [col.count(v) for v in vals]
        assert max(counts) - min(counts) <= 1
    assert {s[0] for s in sc} == {2.0, 4.0, 6.0, 8.0, 10.0}
    st1 = rs.stage1_scenarios(sc)      # latency 1.0 not in the grid -> spread fallback
    assert len(st1) == 4 and all(s in sc for s in st1)


def test_opts_from_args_bundle_and_sets():
    a = rs.argparse.Namespace(
        params_json=BUNDLE, guard_profile="workspace", workspace_volume_yaml=None,
        latencies_ms=[2, 4, 6, 8, 10], delay_steps_set=[0, 3], frictionloss_scales=[0.7, 1, 1.5],
        rod_scales=[0.9, 1.0, 1.1])
    opts, x0 = rs.opts_from_args(a)
    je = opts["job_extra"]
    b = json.loads(BUNDLE.read_text())
    assert je["K"] == b["lqr"]["K"] and je["lqr_a_max"] == b["lqr"]["a_max"]
    assert "swingup" not in je and "damp" not in je          # candidate supplies swingup
    assert je["guard_profile"] == "workspace" and je["cascade_constants"]["mgr"] == b["constants"]["mgr"]
    assert x0[0] == pytest.approx(np.log10(b["swingup"]["k_e"])) and x0[7:] == [8, 2]
    assert opts["delay_steps_set"] == [0, 3] and opts["latencies_ms"] == [2, 4, 6, 8, 10]
    json.dumps(opts)                                          # picklable AND JSON-able (opts.json)
    empty = rs.argparse.Namespace(
        params_json=None, guard_profile=None, workspace_volume_yaml=None, latencies_ms=None,
        delay_steps_set=None, frictionloss_scales=None, rod_scales=None)
    assert rs.opts_from_args(empty) == ({}, None)


def test_evaluate_candidate_passes_conditions_to_every_rollout(monkeypatch):
    jobs = []

    def fake_run_job(job):
        jobs.append(job)
        raise StopIteration("captured")

    monkeypatch.setattr(rs, "run_job", fake_run_job)
    a = rs.argparse.Namespace(
        params_json=BUNDLE, guard_profile="workspace", workspace_volume_yaml=None,
        latencies_ms=[2, 4, 6, 8, 10], delay_steps_set=[0, 3], frictionloss_scales=[0.7, 1, 1.5],
        rod_scales=[0.9, 1.0, 1.1])
    opts, x0 = rs.opts_from_args(a)
    scen = rs.scenarios_from_opts(opts)
    for sc in rs.stage1_scenarios(scen):
        jobs.clear()
        cand = rs.decode(x0)
        jb = rs.build_job(cand, sc, V2_CONFIG, hold_s=2.0, duration_s=10.0, job_extra=opts["job_extra"])
        assert jb["actuation_delay_steps"] == sc[3] and jb["frictionloss_scale"] == sc[4]
        assert jb["rod_scale"] == sc[5] and jb["config_path"] == V2_CONFIG
        assert jb["K"] == opts["job_extra"]["K"] and jb["guard_profile"] == "workspace"
        assert jb["swingup"] == cand["swingup"]
        assert jb["encoder"]["latency_ms"] == float(sc[0])
    with pytest.raises(StopIteration):
        rs.evaluate_candidate((x0, str(V2_CONFIG), opts))
    j = jobs[0]
    assert j["config_path"] == V2_CONFIG and j["K"] == opts["job_extra"]["K"]
    assert j["actuation_delay_steps"] in (0, 3) and j["frictionloss_scale"] in (0.7, 1.0, 1.5)
    assert j["cascade_constants"] == opts["job_extra"]["cascade_constants"]


def test_validation_jobs_follow_opts():
    opts = {"latencies_ms": [2.0, 6.0, 10.0], "delay_steps_set": [3], "rod_scales": [0.9, 1.1]}
    jobs = rs.fresh_validation_jobs(rs.decode(rs.OLD_X0), rs.STOCK_CONFIG, opts=opts)
    assert len(jobs) == 3 * 3 * 3 + 5
    assert all(j["actuation_delay_steps"] == 3 for j in jobs)
    assert {j["rod_scale"] for j in jobs} == {0.9, 1.1}
    default = rs.fresh_validation_jobs(rs.decode(rs.OLD_X0), rs.STOCK_CONFIG)
    assert len(default) == 50 and all(j["actuation_delay_steps"] == 0 for j in default)


def test_resume_refuses_a_different_world(tmp_path):
    (tmp_path / "opts.json").write_text(json.dumps({"config_path": "x", "opts": {}}))
    (tmp_path / "evaluations.jsonl").write_text("")
    with pytest.raises(SystemExit, match="refusing to mix"):
        rs.run_search(Path("y"), tmp_path, workers=1, popsize=2, maxiter=1, seed=0,
                      max_hours=0.01, resume=True, opts={"delay_steps_set": [3]})
