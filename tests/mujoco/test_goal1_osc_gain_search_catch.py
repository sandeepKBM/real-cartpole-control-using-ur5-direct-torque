"""End-to-end CATCH objective of tools/diagnostics/goal1_osc_gain_search.py (arm B, 2026-12-03).

The smoke test runs ONE real rollout at the production settings (actuation delay 3 steps,
realistic encoder with 4 ms latency + LS 8/2 from the bundle, guard_profile workspace, controller
friction_feedforward on) THROUGH the file queue and a worker loop -- the same path the sharded
search uses -- and checks what the rollout actually ran with (read back from the harness), not
what was requested. The rest is cheap: search-box constraints, config round trip, world sets,
cost ordering, and that the replayed real-arm rate/vibration guards trip on a synthetic runaway.
"""
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "diagnostics"))
sys.path.insert(0, str(REPO))

import goal1_osc_gain_search as gs  # noqa: E402
from controller_core.x_axis_cartesian_impedance import CartesianImpedanceConfig  # noqa: E402


def test_search_box_respects_real_arm_caps():
    """kp_z/kd_z/rot/kd_joint never above tuned_v2's values, kd_x <= 84 (brief 2026-12-03)."""
    g2 = yaml.safe_load(gs.TUNED_V2.read_text())["controller"]["gains"]
    box = {name: (lo, hi) for name, lo, hi, _ in gs.CATCH_SPACE}
    for k in ("kp_z", "kd_z", "kp_rot", "kd_rot", "kd_joint"):
        assert box[k][1] <= float(g2[k]) + 1e-12, k
    assert box["kd_x"][1] <= 84.0
    for x in (np.array([b[1] for b in gs.de_bounds()]), np.array([b[0] for b in gs.de_bounds()])):
        p = gs.decode(x)
        for k in ("kp_z", "kd_z", "kp_rot", "kd_rot", "kd_joint"):
            assert p[k] <= float(g2[k]) + 1e-9, k
        assert p["kd_x"] <= 84.0 + 1e-9


@pytest.mark.parametrize("name", ["ffgains_gen3", "wp6cand_gen3", "tuned_v2_gen3"])
def test_encode_decode_round_trip(name):
    p = gs.named_params(name)
    q = gs.decode(gs.encode(p))
    for k in gs.INNER_GAIN_KEYS:
        assert q[k] == pytest.approx(p[k], rel=1e-12), k
    assert q["diag"] == p["diag"]
    assert q["K"] == pytest.approx(p["K"]) and q["lqr_a_max"] == pytest.approx(p["lqr_a_max"])
    for k, v in p["swingup"].items():
        assert q["swingup"][k] == pytest.approx(v, rel=1e-12), k


@pytest.mark.parametrize("ff", [False, True])
def test_catch_config_reaches_controller(tmp_path, ff):
    """Verify the effect (CLAUDE.md §7): every searched inner-loop field re-parses into the controller,
    everything else (safety, posture, torque limits) is tuned_v2's, and the hardware section is gone."""
    p = gs.decode(np.array([(lo + hi) / 2 for lo, hi in gs.de_bounds()]))
    p["diag"] = not ff
    path = gs.write_catch_config(p, ff, tmp_path / "c.yaml")
    d = yaml.safe_load(path.read_text())
    c = CartesianImpedanceConfig.from_controller_yaml_section(d["controller"])
    for k in gs.INNER_GAIN_KEYS:
        assert getattr(c, k) == pytest.approx(p[k]), k
    assert c.lambda_diagonal_shaping is (not ff) and c.friction_feedforward is ff
    v2 = yaml.safe_load(gs.TUNED_V2.read_text())
    assert d["controller"]["safety"] == v2["controller"]["safety"]
    for k in ("kp_posture", "kd_posture", "kp_rot_wrist", "kd_rot_wrist"):
        assert d["controller"]["gains"][k] == v2["controller"]["gains"][k]
    assert "hardware" not in d


def test_world_sets_are_disjoint_and_paired():
    s = {w["seed"] for w in gs.search_worlds()}
    v = gs.validation_suites(50)
    vseeds = {w["seed"] for ws in v.values() for w in ws}
    assert not (s & vseeds)
    assert len(gs.search_worlds()) == 16 and {w["delay"] for w in gs.search_worlds()} == {3, 5}
    a, b, c = v["V1_delay3_latU2_8"], v["V2_delay5_latU2_8"], v["V3_K0_delay3_hold4"]
    assert [w["seed"] for w in a] == [w["seed"] for w in b] == [w["seed"] for w in c]
    assert all(w["delay"] == 3 for w in a) and all(w["delay"] == 5 for w in b)
    lats = {w["latency_ms"] for w in a}
    assert lats <= {2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0} and len(lats) >= 5
    assert {w["fs"] for w in a} == {0.3, 1.0} and {w["ff"] for w in a} == {False, True}
    assert all(0.95 <= w["rod_scale"] <= 1.05 for w in a)
    assert {w["latency_ms"] for w in v["L6_delay3"]} == {6.0} and {w["fs"] for w in v["F0.3_delay3"]} == {0.3}


def _rec(**kw):
    r = {"hold_s_target": 10.0, "success": True, "switched": True, "upright_s": 10.0, "rate_trip": None,
         "switch": {"t_s": 2.0, "s_true": 0.3}, "final_abs_phi_rad": 0.01, "settle_s": 1.0,
         "min_abs_s_swingup": 0.1,
         "peaks": {"qd_hf_rms_radps": 0.005, "tcp_accel_mps2": 5.0, "tcp_speed_mps": 0.5, "qd_radps": 1.0},
         "max_abs_y_dev_m": 0.01, "max_abs_z_dev_m": 0.01}
    r.update(kw)
    return r


def test_world_cost_orders_outcomes():
    good = gs.world_cost(_rec())
    fell = gs.world_cost(_rec(success=False, upright_s=3.0, final_abs_phi_rad=3.0, settle_s=None))
    never = gs.world_cost(_rec(success=False, switched=False, switch=None, upright_s=None, settle_s=None))
    assert good < 2.0 < 5.0 < fell < never
    # a rate trip after the switch cuts the credited upright time
    tripped = gs.world_cost(_rec(success=False, rate_trip={"t_s": 3.0, "reason": "x"}))
    assert tripped > 5.0 + 3.0 * 0.8
    # vibration near the 0.03 rad/s limit is penalised before it trips
    assert gs.world_cost(_rec(peaks={**_rec()["peaks"], "qd_hf_rms_radps": 0.027})) > good + 0.5


def test_transport_term_penalises_yz_drift_and_guard():
    ok = {"ok": True, "max_abs_y_drift_m": 0.001, "max_abs_z_drift_m": 0.001, "hf_qd_rms": 0.0}
    assert gs.transport_cell_cost(ok) == pytest.approx(0.0)
    assert gs.transport_cell_cost(dict(ok, max_abs_z_drift_m=0.006)) == pytest.approx(2.0)
    assert gs.transport_cell_cost(dict(ok, max_abs_z_drift_m=0.2)) == pytest.approx(10.0)   # capped
    assert gs.transport_cell_cost(dict(ok, ok=False)) == pytest.approx(1.0)
    assert gs.transport_cell_cost({"ok": False, "max_abs_y_drift_m": None}) == pytest.approx(12.0)
    assert {t["kind"] for t in gs.transport_tasks(gs.named_params("ffgains_gen3"), Path("/tmp"))} == {"transport"}


def test_rate_guard_replay_trips_on_oscillation_and_speed():
    """The replayed r3_flip_hold monitor (model rate source) is quiet on a still arm and trips on a
    40 Hz joint oscillation (vibration guard) and on |qd| > 3.0 rad/s."""
    limits, env = gs.stage_move_limits()
    assert limits.tcp_rate_source == "model" and limits.max_qd_hf_rms_radps == pytest.approx(0.03)
    n = 600
    q0 = np.array(gs.GOAL1_Q)
    jac = np.tile(np.eye(6), (n, 1, 1))
    pos = np.tile([0.4, -0.3, 0.3], (n, 1))
    still = {"q": np.tile(q0, (n, 1)), "qd": np.zeros((n, 6)), "pos": pos, "rotvec": np.zeros((n, 3)), "jac": jac}
    assert gs.replay_rate_guards(still, limits)["trip"] is None
    t = np.arange(n) * gs.CONTROL_DT_S
    qd = np.zeros((n, 6))
    qd[:, 3] = 0.08 * np.sin(2 * np.pi * 40.0 * t)
    osc = dict(still, qd=qd, pos=pos + np.cumsum(qd[:, :3], axis=0) * gs.CONTROL_DT_S)
    r = gs.replay_rate_guards(osc, limits)
    assert r["trip"] is not None and r["peaks"]["qd_hf_rms_radps"] > 0.03
    fast = dict(still, qd=np.tile([0, 0, 0, 0, 0, 3.5], (n, 1)))
    r = gs.replay_rate_guards(fast, limits)
    assert r["trip"] is not None and "qd" in r["trip"]["reason"]


def test_rate_guard_replay_anchors_the_cylinder_per_record():
    """The replay anchors a start-anchored x_line_cylinder at each record's own start tool point, on a
    private copy: a still record does not trip on "not anchored", the caller's volume stays unanchored,
    and a record whose tool point leaves the 10 cm radius trips on the workspace volume."""
    from controller_core.workspace_volume import XLineCylinderVolume

    limits, env = gs.stage_move_limits()
    vol = getattr(limits, "workspace_volume", None)
    if not isinstance(vol, XLineCylinderVolume):
        pytest.skip("stage limits carry no x_line_cylinder")
    n = 300
    q0 = np.array(gs.GOAL1_Q)
    jac = np.tile(np.eye(6), (n, 1, 1))
    pos = np.tile([0.4, -0.3, 0.3], (n, 1))
    still = {"q": np.tile(q0, (n, 1)), "qd": np.zeros((n, 6)), "pos": pos, "rotvec": np.zeros((n, 3)), "jac": jac}
    assert gs.replay_rate_guards(still, limits)["trip"] is None
    assert not vol.anchored
    qd = np.zeros((n, 6))
    qd[:, 1] = 0.25          # jac = I: tool point moves +Y at 0.25 m/s, 0.15 m over the record
    drift = pos.copy()
    drift[:, 1] += np.arange(n) * gs.CONTROL_DT_S * 0.25
    r = gs.replay_rate_guards(dict(still, qd=qd, pos=drift), limits)
    assert r["trip"] is not None and "workspace" in r["trip"]["reason"]


@pytest.mark.slow
def test_end_to_end_smoke_through_queue_at_production_settings(tmp_path):
    """One real flip_hold rollout (delay 3, encoder latency 4 ms, ff on, fs 1.0) through the file queue
    and a worker loop; short hold to keep it cheap. Checks the APPLIED conditions read back from the
    harness and that every metric the objective uses was produced."""
    world = gs.make_world("smoke", 4242, delay=3, latency_ms=4.0, fs=1.0, rod_scale=1.02, ff=True)
    p = gs.named_params("ffgains_gen3")
    qdir = tmp_path / "queue"
    backend = gs.QueueBackend(qdir, poll_s=0.5)
    worker = threading.Thread(target=gs._worker_loop, args=(str(qdir), 0), daemon=True)
    worker.start()
    try:
        t0 = time.time()
        res = backend.run(gs.make_tasks(p, [world], cfg_dir=tmp_path / "cfg", hold_s=1.0, duration_s=12.0))
    finally:
        (qdir / "STOP").write_text("")
    worker.join(timeout=60)
    assert time.time() - t0 < 600
    (r,) = res.values()
    assert "error" not in r, r.get("traceback")
    ap = r["applied"]
    assert ap["delay"] == 3 and ap["latency_ms"] == 4.0 and ap["fs"] == 1.0 and ap["rod_scale"] == 1.02
    assert (ap["ls_n"], ap["ls_order"]) == (8, 2) and ap["guard_profile"] == "workspace"
    assert ap["lqr_K"] == pytest.approx(p["K"])
    cfg = CartesianImpedanceConfig.from_controller_yaml_section(yaml.safe_load(Path(ap["config"]).read_text())["controller"])
    assert cfg.friction_feedforward is True and cfg.kd_x == pytest.approx(p["kd_x"])
    assert r["switched"] and r["switch"] is not None and abs(r["switch"]["s_true"]) <= 2.0
    for k in ("tcp_speed_mps", "tcp_accel_mps2", "qd_hf_rms_radps", "qd_radps"):
        assert r["peaks"][k] > 0.0, k
    assert r["min_body_floor_clearance_m"] > 0.0 and r["min_tip_z_m"] > 0.05
    assert np.isfinite(r["cost"]) and isinstance(r["success"], bool)
    # the done file is the cache: a second run returns it without a worker
    again = backend.run(gs.make_tasks(p, [world], cfg_dir=tmp_path / "cfg", hold_s=1.0, duration_s=12.0))
    assert json.dumps(again, sort_keys=True, default=float) == json.dumps(res, sort_keys=True, default=float)


def test_catch_write_refuses_unvalidated_and_never_overwrites(tmp_path, monkeypatch):
    """catch-write: refuses unless every pre-registered rule passed, writes the config (re-parsed and
    asserted inside) + bundle, and refuses to overwrite either file."""
    cfg, bun = tmp_path / "v3.yaml", tmp_path / "v3.json"
    monkeypatch.setattr(gs, "V3_CONFIG", cfg)
    monkeypatch.setattr(gs, "V3_BUNDLE", bun)
    p = gs.named_params("wp6cand_gen3")
    rep = {"all_pass": False, "params": p, "params_key": gs.params_key(p),
           "suites": {"V1_delay3_latU2_8": {"n": 50, "k_success": 47, "ci95": [0.8, 0.99], "rule": ">= 45/50",
                                            "pass": True}}}
    vpath = tmp_path / "validation.json"
    vpath.write_text(json.dumps(rep))
    argv = ["catch-write", "--validation", str(vpath), "--search-dir", "x", "--base", "modelrate", "--note", "hello"]
    with pytest.raises(SystemExit):
        gs.main(argv)
    assert not cfg.exists() and not bun.exists()
    rep["all_pass"] = True
    vpath.write_text(json.dumps(rep))
    assert gs.main(argv) == 0
    d = yaml.safe_load(cfg.read_text())
    c = CartesianImpedanceConfig.from_controller_yaml_section(d["controller"])
    assert c.kd_x == pytest.approx(p["kd_x"]) and c.kp_z == pytest.approx(p["kp_z"])
    assert c.lambda_diagonal_shaping is False and c.friction_feedforward is False
    src = yaml.safe_load(gs.MODELRATE.read_text())
    assert d["envelopes"] == src["envelopes"] and d["hardware"] == src["hardware"]
    assert d["pendulum"]["params_json"] == str(bun)
    assert "# hello" in cfg.read_text() and "gains.kd_x" in cfg.read_text()
    b = json.loads(bun.read_text())
    assert b["lqr"]["K"] == pytest.approx(p["K"]) and b["swingup"]["k_e"] == pytest.approx(p["swingup"]["k_e"])
    assert b["constants"] == json.loads(gs.BUNDLE.read_text())["constants"]
    with pytest.raises(SystemExit):
        gs.main(argv)
