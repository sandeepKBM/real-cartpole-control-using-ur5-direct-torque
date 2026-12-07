"""Opt-in NOMINAL gravity feedforward in the MuJoCo adapter (2026-12-07).

Finding: the adapter adds ``state.gravity_torque`` (live MuJoCo ``qfrc_bias`` of the simulated plant)
and never reaches ``gravity_source``, so ``rod_scale`` worlds changed the feedforward together with
the plant (no mass-identification error). ``gravity_feedforward_model: nominal`` evaluates it on the
unperturbed model instead. Every test asserts the DOWNSTREAM quantity (torque the adapter adds,
what the rollout recorded), not that a flag parsed (CLAUDE.md s7).
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

mujoco = pytest.importorskip("mujoco")

import tools.diagnostics.pendulum_goal1_cascade_sim as g1  # noqa: E402
from mujoco_ur5e_tools import compute_gravity_torque  # noqa: E402
from simulation.ur5e_mujoco_torque import (  # noqa: E402
    MujocoUR5eTorqueAdapterConfig, build_initial_state_and_adapter, build_mujoco_state,
)

NOM_CONFIG = REPO_ROOT / "config" / "ur5e_mujoco_torque_osc_tuned_friction_ff_gravnominal.yaml"
SHOULDER_LIFT = 1
# Measured 2026-12-07 at ARM_Q_W2NEG90, hanging hinge: live-minus-nominal gravity on shoulder_lift for
# rod_scale 1.5 (the rod+hub payload term, linear in rod_scale).
EXPECT_ROD15_SHOULDER_LIFT_NM = 0.286


@pytest.fixture(scope="module")
def rig():
    return g1.make_rig()


def _ids(model):
    jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in g1._JOINTS]
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    pj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "/pendulum_hinge")
    return jids, sid, int(model.jnt_qposadr[pj])


def _placed(model, rig, theta):
    data = mujoco.MjData(model)
    _, _, pq = _ids(model)
    data.qpos[:6] = rig["arm_q"]
    data.qpos[pq] = theta
    mujoco.mj_forward(model, data)
    return data


def _adapter(model, data, *, kind, gravity_model=None):
    jids, sid, _ = _ids(model)
    cfg = g1.load_config(g1.STOCK_CONFIG)
    return build_initial_state_and_adapter(
        model, data, sid, jids, controller_cfg=cfg["controller"], transport_axis_index=0,
        target_x_delta=0.0, controller_kind="impedance", force_hold_current_pose=False,
        gravity_mode="gravity_comp", gravity_source="pinocchio", coriolis_feedforward=False,
        torque_limit_scale=1.0, gravity_feedforward_model=kind, gravity_model=gravity_model,
        gravity_scratch_data=None if gravity_model is None else mujoco.MjData(gravity_model))


def _state(model, data, *, gravity_model=None):
    jids, sid, _ = _ids(model)
    return build_mujoco_state(
        model, data, site_id=sid, joint_ids=jids, time_s=0.0, dt_s=0.002, target_x=0.0,
        gravity_compensation=True, gravity_model=gravity_model,
        gravity_scratch_data=None if gravity_model is None else mujoco.MjData(gravity_model))


def test_config_validation_and_default():
    assert MujocoUR5eTorqueAdapterConfig().gravity_feedforward_model == "live"
    MujocoUR5eTorqueAdapterConfig(gravity_feedforward_model="nominal").validate()
    with pytest.raises(ValueError):
        MujocoUR5eTorqueAdapterConfig(gravity_feedforward_model="pinocchio").validate()


def test_added_config_reparses_with_the_key():
    raw = yaml.safe_load(NOM_CONFIG.read_text())
    assert raw["mujoco"]["gravity_feedforward_model"] == "nominal"
    stock = yaml.safe_load(g1.STOCK_CONFIG.read_text())
    assert raw["mujoco"]["gravity_source"] == stock["mujoco"]["gravity_source"] == "pinocchio"
    assert raw["controller"] == stock["controller"]      # every gain unchanged
    assert g1.load_config(NOM_CONFIG)["mujoco"]["gravity_feedforward_model"] == "nominal"


def test_live_default_adds_qfrc_bias_and_ignores_gravity_source(rig):
    """The finding: with gravity_source=pinocchio the adapter still adds live MuJoCo gravity."""
    model = rig["model"]
    data = _placed(model, rig, rig["hanging_angle"] + 0.7)
    _, adapter = _adapter(model, data, kind="live")
    st = _state(model, data)
    expect = compute_gravity_torque(model, data, _ids(model)[0])
    np.testing.assert_array_equal(adapter._gravity_torque(st), expect)
    pin = adapter._pinocchio_dynamics().gravity(np.asarray(st.q, float))
    assert np.max(np.abs(adapter._gravity_torque(st) - pin)) > 0.1   # pinocchio was NOT what got added


def test_nominal_adds_nominal_model_gravity_and_differs_from_live_by_payload_term(rig):
    model = rig["model"]
    theta = rig["hanging_angle"] + 0.7
    nominal = {}
    with g1.perturbed_model(model, rod_scale=1.5, nominal_out=nominal):
        nom_model = nominal["model"]
        data = _placed(model, rig, theta)
        _, adapter = _adapter(model, data, kind="nominal", gravity_model=nom_model)
        st_nom = _state(model, data, gravity_model=nom_model)
        st_live = _state(model, data)
        added = adapter._gravity_torque(st_nom)
        live = compute_gravity_torque(model, data, _ids(model)[0])
    # nominal = inverse dynamics of the UNPERTURBED model at the same joint + hinge angles
    data_n = _placed(nom_model, rig, theta)
    expect_nom = compute_gravity_torque(nom_model, data_n, _ids(nom_model)[0])
    np.testing.assert_array_equal(added, expect_nom)
    np.testing.assert_array_equal(st_live.gravity_torque, live)
    assert np.max(np.abs(live - added)) > 0.05            # differs from live by the payload term
    assert st_nom.gravity_model_kind == "nominal" and st_live.gravity_model_kind == "live"
    # the diag the adapter publishes carries the nominal vector
    _, diag = adapter.apply_torque_components(state=st_nom, tau_controller=np.zeros(6))
    np.testing.assert_allclose(diag["tau_gravity"], expect_nom, atol=0.0)


def test_rod_scale_1p5_feedforward_error_on_shoulder_lift(rig):
    model = rig["model"]
    nominal = {}
    with g1.perturbed_model(model, rod_scale=1.5, nominal_out=nominal):
        data = _placed(model, rig, rig["hanging_angle"])
        truth = compute_gravity_torque(model, data, _ids(model)[0])
        _, adapter = _adapter(model, data, kind="nominal", gravity_model=nominal["model"])
        ff = adapter._gravity_torque(_state(model, data, gravity_model=nominal["model"]))
    err = truth - ff                              # what the arm is NOT compensating
    assert err[SHOULDER_LIFT] == pytest.approx(EXPECT_ROD15_SHOULDER_LIFT_NM, abs=0.01)
    assert err[0] == pytest.approx(0.0, abs=1e-9)  # pan carries no gravity


def test_nominal_with_unperturbed_rod_equals_live_bitwise(rig):
    model = rig["model"]
    nominal = {}
    with g1.perturbed_model(model, rod_scale=1.0, nominal_out=nominal):
        data = _placed(model, rig, rig["hanging_angle"] + 1.1)
        a = _state(model, data).gravity_torque
        b = _state(model, data, gravity_model=nominal["model"]).gravity_torque
    np.testing.assert_array_equal(a, b)


def test_nominal_without_nominal_state_refuses(rig):
    model = rig["model"]
    data = _placed(model, rig, rig["hanging_angle"])
    _, adapter = _adapter(model, data, kind="nominal", gravity_model=copy.deepcopy(model))
    with pytest.raises(ValueError, match="nominal"):
        adapter._gravity_torque(_state(model, data))   # live-built state under a nominal adapter


def test_perturbed_model_restores_and_nominal_is_independent_copy(rig):
    model = rig["model"]
    bids = g1._pendulum_body_ids(model)
    m0 = [float(model.body_mass[b]) for b in bids]
    nominal = {}
    with g1.perturbed_model(model, rod_scale=1.5, nominal_out=nominal):
        assert [float(model.body_mass[b]) for b in bids] == pytest.approx([1.5 * x for x in m0])
        assert [float(nominal["model"].body_mass[b]) for b in bids] == pytest.approx(m0)
    assert [float(model.body_mass[b]) for b in bids] == pytest.approx(m0)
    assert [float(nominal["model"].body_mass[b]) for b in bids] == pytest.approx(m0)


def _run(rig, **kw):
    return g1.run_goal1_cascade_sim(
        rig["model"], hanging_angle=rig["hanging_angle"], inverted_angle=rig["inverted_angle"],
        constants=rig["constants"], arm_q=rig["arm_q"], duration_s=3.0, hold_s=1.0, **kw)


def test_cascade_rollout_nominal_path_is_exercised(rig):
    """Run the production path (the rollout loop), not just the helpers."""
    live = _run(rig, rod_scale=1.5)
    nom = _run(rig, rod_scale=1.5, gravity_feedforward_model="nominal")
    via_cfg = _run(rig, rod_scale=1.5, config_path=NOM_CONFIG)
    assert "gravity_feedforward_model" not in live["conditions"]       # default dict unchanged
    assert nom["conditions"]["gravity_feedforward_model"] == "nominal"
    assert via_cfg["conditions"]["gravity_feedforward_model"] == "nominal"   # key read from the config
    assert nom["envelope"] != live["envelope"]                          # the feedforward really changed
    assert nom["envelope"] == via_cfg["envelope"]
    # rod_scale 1.0: nominal == live (nothing to mismatch)
    assert _run(rig, gravity_feedforward_model="nominal")["envelope"] == _run(rig)["envelope"]
