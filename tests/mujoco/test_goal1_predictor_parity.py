"""Sim-vs-real parity of the encoder-latency predictor.

The sim harness (``tools/diagnostics/pendulum_goal1_cascade_sim.py``, NOT edited) composes
``PendulumDelayPredictor`` (constants from the compiled model via ``make_predictor``) around a
predictor-free ``Goal1Cascade``. The REAL path is ``Goal1Cascade`` built by
``hardware.pendulum_osc_transport.cascade_factory_from_params`` from the params bundle's
``predictor`` block (constants stored in JSON). Here the harness runs a MuJoCo rollout with the
realistic encoder emulator (2 ms latency, jitter, dropout, 14-bit) and its predictor on; its
inputs are recorded by wrapping the two classes in the harness module's namespace, then replayed
through the real-path cascade. The commanded cart accel must agree to 1e-9 (it is expected to be
bit-identical: JSON round-trips the float constants exactly).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

pytest.importorskip("mujoco")

import tools.diagnostics.pendulum_goal1_cascade_sim as sim  # noqa: E402
from controller_core.cartpole.real_contracts import PendulumCalibration  # noqa: E402
from hardware.pendulum_osc_transport import cascade_factory_from_params, load_params_bundle  # noqa: E402

PRED_BUNDLE = REPO_ROOT / "config" / "real_pendulum_goal1_params_predictor.json"
ASSUMED_TAU_S = 0.003  # harness assumed age (encoder: 2 ms latency + 0-0.5 ms jitter + LS lag)


@pytest.fixture(scope="module")
def rig():
    return sim.make_rig()


@pytest.fixture(scope="module")
def bundle():
    if not PRED_BUNDLE.exists():
        pytest.skip("predictor bundle absent")
    return load_params_bundle(PRED_BUNDLE)


def _record_harness(monkeypatch, rig, bundle, **run_over):
    calls = {"predict": [], "step": [], "record": [], "pred_obj": []}

    class RecPredictor(sim.PendulumDelayPredictor):
        def __init__(self, **kw):
            super().__init__(**kw)
            calls["pred_obj"].append(self)

        def predict(self, t_now, theta, thetadot, tau_s):
            out = super().predict(t_now, theta, thetadot, tau_s)
            calls["predict"].append((t_now, theta, thetadot, tau_s, out))
            return out

        def record_accel(self, t_s, a_cmd):
            calls["record"].append((t_s, a_cmd))
            super().record_accel(t_s, a_cmd)

    class RecCascade(sim.Goal1Cascade):
        def reset(self, x0):
            calls.setdefault("x0", []).append(x0)
            super().reset(x0)

        def step(self, **kw):
            out = super().step(**kw)
            calls["step"].append((dict(kw), out))
            return out

    monkeypatch.setattr(sim, "PendulumDelayPredictor", RecPredictor)
    monkeypatch.setattr(sim, "Goal1Cascade", RecCascade)
    pk = sim.params_bundle_kwargs(bundle)
    run_kw, est = sim.split_bundle_kwargs(pk)
    enc = dict(sim.REALISTIC_ENCODER, ls_n=est["n"], ls_order=est["order"])
    kw = dict(hanging_angle=rig["hanging_angle"], inverted_angle=rig["inverted_angle"],
              constants=rig["constants"], arm_q=rig["arm_q"], encoder=enc, seed=1,
              predictor={"enabled": True, "assumed_latency_s": ASSUMED_TAU_S}, **run_kw)
    kw.update(run_over)
    res = sim.run_goal1_cascade_sim(rig["model"], **kw)
    assert len(calls["pred_obj"]) == 1
    assert len(calls["predict"]) == len(calls["step"]) == len(calls["record"]) > 0
    return res, calls


def _real_cascade(bundle, mode, predictor_over):
    params = dict(bundle, predictor=dict(bundle["predictor"], **predictor_over))
    cal = PendulumCalibration(
        zero_counts=0, sign=1, hanging_angle_sim=params["hanging_angle_sim"],
        inverted_angle_sim=params["inverted_angle_sim"], asset=params["asset"],
        arm_q=list(params["arm_q"]), source="parity")
    return cascade_factory_from_params(params, cal)(mode)


def _replay(cascade, calls, x0, *, measured_age):
    cascade.reset(x0)
    da, dth, dthd, phases = [], [], [], []
    for (t, th_seen, thd_seen, tau, pred_out), (kw, out_sim) in zip(calls["predict"], calls["step"]):
        assert kw["t"] == t
        extra = {"encoder_age_s": tau} if measured_age else {}
        out = cascade.step(t=t, theta=th_seen, thetadot=thd_seen, x_cart=kw["x_cart"], v_cart=kw["v_cart"],
                           **extra)
        lp = cascade.last_prediction
        da.append(abs(out.target_x_accel - out_sim.target_x_accel))
        dth.append(abs(lp[2] - pred_out[0]))
        dthd.append(abs(lp[3] - pred_out[1]))
        phases.append(out.phase == out_sim.phase)
    return np.max(da), np.max(dth), np.max(dthd), all(phases)


def test_bundle_predictor_constants_equal_harness_make_predictor(rig, bundle):
    p = sim.make_predictor(rig["model"], rig["arm_q"], rig["hanging_angle"], rig["constants"])
    blk = bundle["predictor"]
    for k in ("i_pivot", "mgr", "c_cart", "b_visc", "coulomb", "hanging_angle", "coulomb_deadband",
              "max_substep_s", "history_s"):
        assert float(blk[k]) == getattr(p, k), k  # exact: JSON round-trips repr(float)
    assert bundle["hanging_angle_sim"] == rig["hanging_angle"]
    assert bundle["inverted_angle_sim"] == rig["inverted_angle"]


@pytest.mark.slow
@pytest.mark.parametrize("case", [
    dict(mode="flip_hold", duration_s=4.0, hold_s=1.0),
    dict(mode="catch_only", duration_s=1.5, hold_s=1.0,
         start={"phi_up_rad": 0.12, "thetadot": -0.6}),
])
def test_real_path_cascade_matches_harness_predictor(monkeypatch, rig, bundle, case):
    res, calls = _record_harness(monkeypatch, rig, bundle, **case)
    assert len(calls["x0"]) == 1
    x0 = calls["x0"][0]
    taus = {c[3] for c in calls["predict"]}
    assert taus == {ASSUMED_TAU_S}
    phases = {o.phase for _, o in calls["step"]}
    fixed = _real_cascade(bundle, case["mode"], {"latency_mode": "fixed", "assumed_latency_s": ASSUMED_TAU_S})
    measured = _real_cascade(bundle, case["mode"], {})  # bundle: measured_age, max 5 ms (no clamp at 3 ms)
    r_fixed = _replay(fixed, calls, x0, measured_age=False)
    r_meas = _replay(measured, calls, x0, measured_age=True)
    print(f"\n{case['mode']}: steps={len(calls['step'])} phases={sorted(phases)} switched={res['switched']} "
          f"| fixed: max|da|={r_fixed[0]:.3e} max|dth|={r_fixed[1]:.3e} max|dthd|={r_fixed[2]:.3e} "
          f"| measured_age: max|da|={r_meas[0]:.3e} max|dth|={r_meas[1]:.3e} max|dthd|={r_meas[2]:.3e}")
    for r in (r_fixed, r_meas):
        assert r[0] <= 1e-9 and r[1] <= 1e-12 and r[2] <= 1e-9 and r[3]
    # Sensitivity: the same replay WITHOUT the predictor must disagree (the test is not vacuous).
    off = _real_cascade(bundle, case["mode"], {"enabled": False})
    off.reset(x0)
    d_off = max(abs(off.step(t=c[0], theta=c[1], thetadot=c[2], x_cart=kw["x_cart"], v_cart=kw["v_cart"])
                    .target_x_accel - o.target_x_accel)
                for c, (kw, o) in zip(calls["predict"], calls["step"]))
    print(f"   predictor OFF on the same inputs: max|da|={d_off:.3e}")
    assert d_off > 1e-3
    if case["mode"] == "catch_only":
        assert "lqr" in phases
    else:
        assert "swingup" in phases
