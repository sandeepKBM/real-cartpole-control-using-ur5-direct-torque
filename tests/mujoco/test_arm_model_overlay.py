"""Arm-model overlay + sim-to-real fit tooling (SIM ONLY, saved data only).

Covers: the compiled-model effect of frictionloss/damping/armature scaling, the exact k-step controller-torque
delay WITH controller.line_frame enabled, the FK-perturbing noise proxy still refused with the line frame,
default-off bit-identity, the nominal-mass hand-off for extra armature, and the fit's cost function on synthetic
data. Runs the production setting (line-frame config, oscillate/min-jerk profiles), not a convenient default.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tools"))
sys.path.insert(0, str(REPO_ROOT / "tools" / "diagnostics"))

from simulation.arm_model_overlay import (  # noqa: E402
    ArmModelOverlay,
    apply_overlay,
    overlay_from_dict,
)
from simulation.ur5e_mujoco_torque import build_mujoco_state, load_model  # noqa: E402
import fit_arm_sim_to_real as fit  # noqa: E402

SCENE = REPO_ROOT / "assets" / "ur5e_torque" / "scene.xml"
LINE_CFG = REPO_ROOT / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v3n_linefrm_wristtask.yaml"
START_Q = ["-2.3688", "-2.1801", "-1.8838", "-0.7962", "-1.5707963", "0.0206"]


def _dof(model, name):
    return int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)])


def _cli(tmp_path: Path, label: str, extra: list[str]):
    out = tmp_path / label
    cmd = [
        sys.executable, str(REPO_ROOT / "tools" / "ur5e_mujoco_torque_experiments.py"),
        "--mode", "x-transport-minjerk", "--controller-kind", "impedance", "--config", str(LINE_CFG),
        "--trajectory-profile", "oscillate", "--osc-amplitude-m", "0.05", "--osc-period-s", "0.8", "--osc-cycles", "2",
        "--duration", "2.2", "--start-q-rad", *START_Q, "--output-dir", str(out), "--seed", "0", "--no-plot", *extra,
    ]
    cp = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    return cp, out


def _rows(out: Path):
    tr = next(out.rglob("trace.jsonl"))
    return [json.loads(ln) for ln in tr.read_text().splitlines()]


def _summary(out: Path):
    return json.loads(next(out.rglob("summary.json")).read_text())


# ------------------------------------------------------------------------------ parsing
def test_overlay_parse_is_strict():
    ov = overlay_from_dict({"frictionloss_scale": {"wrist_1_joint": 4.0}, "actuation_delay_steps": 3})
    assert ov.frictionloss_scale == {"wrist_1_joint": 4.0} and ov.actuation_delay_steps == 3
    for bad in (
        {"frictionloss_scal": {"wrist_1_joint": 2.0}},             # typo key must raise, not silently no-op
        {"frictionloss_scale": {"wrist_9_joint": 2.0}},            # unknown joint
        {"damping_scale": {"elbow_joint": 0.0}},                   # non-positive scale
        {"armature_add": {"elbow_joint": -0.1}},                   # armature is only ADDED
        {"actuation_delay_steps": 2.5},
        {"actuation_delay_steps": -1},
    ):
        with pytest.raises(ValueError):
            overlay_from_dict(bad)


def test_param_vector_overlay_roundtrip():
    x = np.array([0.1, -0.2, 0.3, np.log(4.0), 0.0, 0.5, -0.5, 1.0, 0.7, 1.2, 4.0])
    ov = fit.params_to_overlay(x)
    np.testing.assert_allclose(fit.overlay_to_params(ov), x, atol=1e-12)
    assert len(fit.PARAM_BOUNDS) == len(fit.PARAM_NAMES) == len(x) == len(fit.INTEGRALITY)


# --------------------------------------------------------------------- compiled-model effect
def test_overlay_is_applied_to_the_compiled_model_and_only_there():
    model, *_ = load_model(SCENE)
    names = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")
    fl0 = {n: float(model.dof_frictionloss[_dof(model, n)]) for n in names}
    dp0 = {n: float(model.dof_damping[_dof(model, n)]) for n in names}
    ar0 = {n: float(model.dof_armature[_dof(model, n)]) for n in names}
    ov = overlay_from_dict({
        "frictionloss_scale": {"shoulder_lift_joint": 2.0, "wrist_1_joint": 4.0},
        "damping_scale": {"elbow_joint": 3.0},
        "armature_add": {"shoulder_lift_joint": 0.5, "elbow_joint": 1.25},
    })
    rec = apply_overlay(model, ov)
    for n in names:
        d = _dof(model, n)
        assert model.dof_frictionloss[d] == pytest.approx(fl0[n] * ov.frictionloss_scale.get(n, 1.0))
        assert model.dof_damping[d] == pytest.approx(dp0[n] * ov.damping_scale.get(n, 1.0))
        assert model.dof_armature[d] == pytest.approx(ar0[n] + ov.armature_add.get(n, 0.0))
    assert model.dof_frictionloss[_dof(model, "wrist_1_joint")] == pytest.approx(4.0 * fl0["wrist_1_joint"]) and fl0["wrist_1_joint"] > 0
    assert rec["controller_mass"] == "nominal" and rec["joints"]["elbow_joint"]["after"]["armature"] == pytest.approx(ar0["elbow_joint"] + 1.25)
    # the model on disk is untouched: a fresh load is back to the shipped values
    fresh, *_ = load_model(SCENE)
    assert float(fresh.dof_armature[_dof(fresh, "elbow_joint")]) == pytest.approx(ar0["elbow_joint"])
    # an empty overlay changes nothing
    m2, *_ = load_model(SCENE)
    apply_overlay(m2, ArmModelOverlay())
    np.testing.assert_array_equal(m2.dof_frictionloss, fresh.dof_frictionloss)
    np.testing.assert_array_equal(m2.dof_armature, fresh.dof_armature)


def test_controller_mass_is_nominal_when_armature_is_added():
    plant, data, site_id, joint_ids, _ = load_model(SCENE)
    nominal, *_ = load_model(SCENE)
    apply_overlay(plant, overlay_from_dict({"armature_add": {"shoulder_lift_joint": 2.0}}))
    data.qpos[:6] = [-2.3688, -2.1801, -1.8838, -0.7962, -1.5707963, 0.0206]
    kw = dict(site_id=site_id, joint_ids=joint_ids, time_s=0.0, dt_s=0.002, target_x=0.0, gravity_compensation=False)
    st_plant = build_mujoco_state(plant, data, **kw)
    st_nom = build_mujoco_state(plant, data, mass_model=nominal, **kw)
    st_ref = build_mujoco_state(nominal, mujoco.MjData(nominal), **{**kw})  # shape check only (qpos differs)
    d = _dof(plant, "shoulder_lift_joint")
    assert st_plant.mass_matrix[1, 1] - st_nom.mass_matrix[1, 1] == pytest.approx(2.0, abs=1e-9)
    assert st_nom.mass_matrix.shape == st_ref.mass_matrix.shape == (6, 6) and d == 1
    # the plant itself carries the extra armature
    mujoco.mj_forward(plant, data)
    assert plant.dof_armature[d] == pytest.approx(nominal.dof_armature[d] + 2.0)


# ------------------------------------------- delay + overlay with the LINE FRAME (production setting)
def test_delay_with_line_frame_shifts_commanded_torque_exactly_k_steps(tmp_path):
    n = 3
    ovp = tmp_path / "ov.json"
    ovp.write_text(json.dumps({"actuation_delay_steps": n}))
    cp, out = _cli(tmp_path, "delay", ["--arm-model-overlay", str(ovp)])
    assert cp.returncode in (0, 1), cp.stderr
    summ, rows = _summary(out), _rows(out)
    assert summ["line_frame"]["enabled"] is True            # line frame really on in this run
    assert summ["actuation_delay_steps"] == n and summ["arm_model_overlay"]["actuation_delay_steps"] == n
    for k in range(n):
        assert rows[k]["tau_controller"] == [0.0] * 6
    for k in range(n, len(rows)):
        assert rows[k]["tau_controller"] == rows[k - n]["tau_controller_commanded"]
    assert any(any(abs(v) > 1e-6 for v in r["tau_controller_commanded"]) for r in rows)


def test_overlay_delay_equals_cli_delay_and_conflicts_are_refused(tmp_path):
    ovp = tmp_path / "ov.json"
    ovp.write_text(json.dumps({"actuation_delay_steps": 2}))
    cp1, o1 = _cli(tmp_path, "viaov", ["--arm-model-overlay", str(ovp)])
    cp2, o2 = _cli(tmp_path, "viacli", ["--actuation-delay-steps", "2"])
    assert cp1.returncode in (0, 1) and cp2.returncode in (0, 1)
    for a, b in zip(_rows(o1), _rows(o2)):
        assert a["q"] == b["q"] and a["tau"] == b["tau"]
    cp3, o3 = _cli(tmp_path, "conflict", ["--arm-model-overlay", str(ovp), "--actuation-delay-steps", "5"])
    assert cp3.returncode != 0 and "conflicts" in cp3.stderr and not list(o3.rglob("trace.jsonl"))


def test_friction_overlay_changes_line_frame_run_and_noise_with_line_frame_still_refused(tmp_path):
    base_cp, base = _cli(tmp_path, "base", [])
    ovp = tmp_path / "ov.json"
    ovp.write_text(json.dumps({"frictionloss_scale": {"shoulder_lift_joint": 3.0, "wrist_1_joint": 4.0}}))
    cp, ov = _cli(tmp_path, "fric", ["--arm-model-overlay", str(ovp)])
    assert base_cp.returncode in (0, 1) and cp.returncode in (0, 1), cp.stderr
    a, b = _rows(base), _rows(ov)
    assert any(x["q"] != y["q"] for x, y in zip(a, b)), "the overlay must change the plant response"
    assert _summary(ov)["arm_model_overlay"]["joints"]["wrist_1_joint"]["after"]["frictionloss"] == pytest.approx(
        4.0 * _summary(ov)["arm_model_overlay"]["joints"]["wrist_1_joint"]["before"]["frictionloss"]
    )
    # the FK-perturbing noise proxy is NOT allowed with the line frame, overlay or not
    for label, extra in (("noise", ["--noise-level", "realistic"]),
                         ("noise_ov", ["--noise-level", "realistic", "--arm-model-overlay", str(ovp)])):
        cp_n, o_n = _cli(tmp_path, label, extra)
        assert cp_n.returncode != 0 and "line_frame is not supported together with --noise-level" in cp_n.stderr
        assert not list(o_n.rglob("trace.jsonl"))


def test_default_off_is_bit_identical(tmp_path):
    cp0, o0 = _cli(tmp_path, "none", [])
    ovp = tmp_path / "identity.json"
    ovp.write_text(json.dumps({"name": "identity"}))
    cp1, o1 = _cli(tmp_path, "identity", ["--arm-model-overlay", str(ovp)])
    ovz = tmp_path / "zeros.json"
    ovz.write_text(json.dumps({"frictionloss_scale": {"elbow_joint": 1.0}, "damping_scale": {"wrist_1_joint": 1.0},
                               "armature_add": {"shoulder_lift_joint": 0.0}, "actuation_delay_steps": 0}))
    cp2, o2 = _cli(tmp_path, "zeros", ["--arm-model-overlay", str(ovz)])
    assert all(c.returncode in (0, 1) for c in (cp0, cp1, cp2))
    r0, r1, r2 = _rows(o0), _rows(o1), _rows(o2)
    assert len(r0) == len(r1) == len(r2) > 500
    for a, b, c in zip(r0, r1, r2):
        assert a["q"] == b["q"] == c["q"] and a["tau"] == b["tau"] == c["tau"] and a["line_pos"] == b["line_pos"] == c["line_pos"]
    assert "arm_model_overlay" not in _summary(o0)


# ------------------------------------------------------------------------------------ the fit
def test_inprocess_replay_collector_equals_the_file_trace(tmp_path):
    """The fit's in-memory collector must see exactly what the CLI writes (verify the effect, not the call)."""
    spec = fit.RunSpec(name="t", config="config/ur5e_real_pendulum_goal1_osc_tuned_v3n_linefrm_wristtask.yaml",
                       profile="oscillate", duration_s=2.2, move_duration_s=None, target_x_delta_m=0.0,
                       osc=(0.05, 0.8, 2), axis=0, start_q=[float(v) for v in START_Q])
    ov = {"frictionloss_scale": {"wrist_1_joint": 2.0}, "actuation_delay_steps": 2}
    sig = fit.replay(spec, ov, scratch_root=str(tmp_path))
    ovp = tmp_path / "ov.json"
    ovp.write_text(json.dumps(ov))
    cp, out = _cli(tmp_path, "file", ["--arm-model-overlay", str(ovp)])
    assert cp.returncode in (0, 1), cp.stderr
    rows = _rows(out)
    assert len(rows) == len(sig.t)
    np.testing.assert_array_equal(sig.q, np.array([r["q"] for r in rows]))
    np.testing.assert_array_equal(sig.tau, np.array([r["tau_controller_commanded"] for r in rows]))
    np.testing.assert_array_equal(sig.x, np.array([r["line_pos"] for r in rows]))


def _synthetic_real(n=1500, dt=0.002):
    t = np.arange(n) * dt
    s = np.sin(2 * np.pi * t / 0.9)
    q = np.zeros((n, 6)) + 0.05 * s[:, None] * np.array([0.1, 1.0, 0.8, 0.3, 0.0, 0.0])
    x = np.stack([0.08 * s, 0.002 * s, -0.005 * np.abs(s)], axis=1) + np.array([0.6, -0.1, 0.3])
    tau = 20.0 * s[:, None] * np.array([0.0, 1.0, 1.0, 0.1, 0.0, 0.0])
    return fit.Signals(t=t, q=q + 1.0, qd=np.gradient(q, dt, axis=0), x=x, tau=tau, target_x=0.6 + 0.1 * s, t_tau=t.copy())


def _sim_like(real, *, dt=0.002, x_scale=1.0, tau_scale=1.0, shift=0.0, trunc=None):
    """A sim-style series: rows at (k+1)*dt, torque clock t-dt; values taken from `real` via interpolation."""
    n = len(real.t) if trunc is None else trunc
    ts = (np.arange(n) + 1) * dt
    f = lambda a: np.stack([np.interp(ts - shift, real.t, a[:, j]) for j in range(a.shape[1])], axis=1)
    x0 = real.x[0]
    return fit.Signals(t=ts, q=f(real.q), qd=f(real.qd), x=x0 + x_scale * (f(real.x) - x0), tau=tau_scale * f(real.tau),
                       target_x=np.interp(ts - dt, real.t, real.target_x), t_tau=ts - dt)


def test_cost_is_zero_for_a_matching_sim_and_grows_with_each_error():
    real = _synthetic_real()
    c0 = fit.run_cost_terms(real, _sim_like(real))
    assert c0["cost"] < 0.02 and c0["missing"] == 0.0
    cx = fit.run_cost_terms(real, _sim_like(real, x_scale=0.7))
    assert cx["x"] == pytest.approx(0.3 / np.sqrt(2.0), abs=0.01) and cx["cost"] > c0["cost"]
    ct = fit.run_cost_terms(real, _sim_like(real, tau_scale=0.5))
    assert ct["tau"] == pytest.approx(0.5, abs=0.05) and ct["x"] < 0.02
    csh = fit.run_cost_terms(real, _sim_like(real, shift=0.08))   # an 80 ms lag shows up in x and q
    assert csh["x"] > 0.2 and csh["q"] > 0.1
    # early termination is penalised by the missing fraction of the real run
    ctr = fit.run_cost_terms(real, _sim_like(real, trunc=750))
    assert ctr["missing"] == pytest.approx(0.5, abs=0.01) and ctr["cost"] > c0["cost"] + 2.0
    # sag term: the sim sags 0 where the real sags 5 mm
    flat = _sim_like(real)
    flat.x[:, 2] = flat.x[0, 2]
    assert fit.run_cost_terms(real, flat)["sag"] == pytest.approx(1.0, abs=0.05)


def test_trace_metrics_lag_and_strokes_on_synthetic_move():
    n, dt = 2000, 0.002
    t = np.arange(n) * dt
    tx = 0.2 * np.clip(t / 0.75, 0, 1)
    def mk(delay):
        x = np.interp(t - delay, t, tx)
        return fit.Signals(t=t, q=np.zeros((n, 6)), qd=np.zeros((n, 6)), x=np.stack([x, 0 * x, 0 * x], 1) + 0.5,
                           tau=np.zeros((n, 6)), target_x=tx + 0.5, t_tau=t)
    spec = fit.RunSpec("m", "c", "min_jerk_move_hold", 4.0, 0.75, 0.2, None, 0, [0.0] * 6)
    m = fit.trace_metrics(spec, mk(0.1))
    assert m["lag_ms"] == pytest.approx(100.0, abs=3.0)
    assert m["stroke_plus_cm"] == pytest.approx(20.0, abs=0.1) and m["stroke_minus_cm"] == pytest.approx(0.0, abs=1e-9)


def test_shipped_fitted_overlay_loads_applies_and_is_within_the_fit_bounds():
    path = REPO_ROOT / "config" / "arm_model_overlay_real_fit_2026-12-08.json"
    raw = json.loads(path.read_text())
    ov = overlay_from_dict(raw)  # strict parse: unknown keys / joints raise
    x = fit.overlay_to_params(raw)
    for v, (lo, hi), nm in zip(x, fit.PARAM_BOUNDS, fit.PARAM_NAMES):
        assert lo - 1e-9 <= v <= hi + 1e-9, nm
    model, *_ = load_model(SCENE)
    d = _dof(model, "wrist_1_joint")
    before = float(model.dof_frictionloss[d])
    apply_overlay(model, ov)
    assert model.dof_frictionloss[d] == pytest.approx(before * ov.frictionloss_scale["wrist_1_joint"])
    assert "provenance" in raw and raw["provenance"]["fit_runs"] == list(fit.FIT_RUNS)
