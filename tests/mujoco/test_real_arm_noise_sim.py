"""Real-arm noise model wired into the MuJoCo sim path (WP, 2026-12-04).

Every test asserts the DOWNSTREAM effect -- what the guard replay / the adapter / the plant actually received --
not that a flag parsed (CLAUDE.md s7: verify the effect, not the invocation; a test that never exercises the
path is not coverage). The `slow` test reproduces the tuned_v1 transport check (c) at the settings the
production run uses, and asserts only what reproduced (see its docstring).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

mujoco = pytest.importorskip("mujoco")

import simulation.ur5e_mujoco_torque as um  # noqa: E402
import tools.diagnostics.pendulum_goal1_cascade_sim as sim  # noqa: E402
from simulation import real_arm_noise as ran  # noqa: E402
from tools.diagnostics.pendulum_goal1_cascade_sim import make_rig, run_goal1_cascade_sim  # noqa: E402

MODELRATE = REPO_ROOT / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v2_modelrate.yaml"
V1 = REPO_ROOT / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v1.yaml"
GOAL1_Q = [-2.3688, -2.1801, -1.8838, -0.7962, -1.5707963267948966, 0.0206]
JOINTS = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint",
          "wrist_3_joint")


@pytest.fixture(scope="module")
def rig():
    return make_rig()


def _run(rig, **kw):
    return run_goal1_cascade_sim(rig["model"], hanging_angle=rig["hanging_angle"],
                                 inverted_angle=rig["inverted_angle"], constants=rig["constants"],
                                 arm_q=rig["arm_q"], encoder=None, hold_s=0.3, **kw)


def _spec(level="realistic", seed=0, **overrides):
    return {"model": None, "level": level, "seed": seed, "overrides": overrides}


# --------------------------------------------------------------------------------- FK of the noisy q
def test_observed_tcp_is_fk_of_noisy_q_in_the_compiled_model(rig):
    model = rig["model"]
    data = mujoco.MjData(model)
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINTS]
    data.qpos[:6] = np.asarray(rig["arm_q"])
    mujoco.mj_forward(model, data)
    st = um.build_mujoco_state(model, data, site_id=site, joint_ids=jids, time_s=0.0, dt_s=0.002, target_x=0.0)
    fk = ran.make_fk(model, site, jids)
    # FK conventions are exactly those of build_mujoco_state (same site / quaternion / Jacobian rows)
    pos, quat, jac = fk(st.q)
    np.testing.assert_allclose(pos, st.ee_pos, atol=1e-12)
    np.testing.assert_allclose(quat, st.ee_quat, atol=1e-12)
    np.testing.assert_allclose(jac, st.jacobian, atol=1e-12)
    ep = ran.draw_episode(ran.load_noise_model(), "worst", 4, {"disable": ["stale"]})
    rt = ran.RealArmNoise(ep, fk=fk)
    for _ in range(5):
        o = rt.observe(st)
        assert np.max(np.abs(o.q - st.q)) > 1e-6
        # independent reference: put the OBSERVED q into the true data and read the site
        ref = mujoco.MjData(model)
        ref.qpos[:6] = o.q
        mujoco.mj_forward(model, ref)
        np.testing.assert_allclose(o.ee_pos, ref.site_xpos[site], atol=1e-12)
        assert np.linalg.norm(o.ee_pos - st.ee_pos) > 1e-7        # NOT the true TCP


# --------------------------------------------------------------------------------- guard replay reads it
def test_rate_guard_replay_and_adapter_read_the_corrupted_state(rig, monkeypatch):
    truth, guard_seen, adapter_seen = [], [], []
    real_build = sim.build_mujoco_state

    def build_spy(*a, **k):
        st = real_build(*a, **k)
        truth.append(st)
        return st

    real_check = sim.SimRateGuard.check

    def check_spy(self, state, **k):
        guard_seen.append(state)
        return real_check(self, state, **k)

    real_step = um.MujocoUR5eTorqueAdapter.step

    def step_spy(self, *, state):
        adapter_seen.append(state)
        return real_step(self, state=state)

    monkeypatch.setattr(sim, "build_mujoco_state", build_spy)
    monkeypatch.setattr(sim.SimRateGuard, "check", check_spy)
    monkeypatch.setattr(um.MujocoUR5eTorqueAdapter, "step", step_spy)
    lim = sim.stage_rate_limits(MODELRATE, "r1_shadow")

    # ---- noise OFF: the guard and the adapter read exactly the true state
    _run(rig, duration_s=0.2, rate_guard={"limits": lim})
    n = len(guard_seen)
    assert n >= 90 and len(adapter_seen) == n
    for t, g, a in zip(truth, guard_seen, adapter_seen):
        assert g is t or np.array_equal(g.q, t.q)
        np.testing.assert_array_equal(a.q, t.q)
        np.testing.assert_array_equal(g.ee_pos, t.ee_pos)
    truth.clear(); guard_seen.clear(); adapter_seen.clear()

    # ---- noise ON: both read the SAME corrupted sample, FK-consistent, differing from the truth
    out = _run(rig, duration_s=0.2, rate_guard={"limits": lim}, noise=_spec("worst", 3, disable=["late", "stale"]))
    n = len(guard_seen)
    assert n >= 90 and len(adapter_seen) == n and len(truth) >= n
    model = rig["model"]
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, nm) for nm in JOINTS]
    fk = ran.make_fk(model, site, jids)
    dq = []
    for t, g, a in zip(truth, guard_seen, adapter_seen):
        np.testing.assert_array_equal(g.q, a.q)                    # one sample per tick, shared
        np.testing.assert_array_equal(g.qd, a.qd)
        np.testing.assert_allclose(g.ee_pos, fk(g.q)[0], atol=1e-12)   # TCP = FK of the noisy q
        dq.append(np.abs(g.q - t.q).max())
    assert np.mean(dq) > 1e-5 and np.max(dq) < 2e-4               # tens-of-microradian noise, not garbage
    assert out["noise"]["level"] == "worst" and out["noise"]["observed_cycles"] >= n
    # the plant stayed true: the guard's TCP differs from the plant's by the noise, not by a plant change
    assert out["noise"]["actuation_delay_steps"] in (3, 4)


def test_stale_cycles_hand_the_previous_sample_to_guards_and_controller(rig, monkeypatch):
    seen = []
    real_check = sim.SimRateGuard.check

    def check_spy(self, state, **k):
        seen.append((state.q.copy(), state.qd.copy(), state.ee_pos.copy()))
        return real_check(self, state, **k)

    monkeypatch.setattr(sim.SimRateGuard, "check", check_spy)
    lim = sim.stage_rate_limits(MODELRATE, "r1_shadow")
    out = _run(rig, duration_s=0.4, rate_guard={"limits": lim},
               noise=_spec("realistic", 1, stale_p=0.3, disable=["late"]))
    rep = sum(1 for a, b in zip(seen, seen[1:]) if np.array_equal(a[0], b[0]))
    assert rep == out["noise"]["stale_cycles"] > 20
    assert all(np.array_equal(a[2], b[2]) for a, b in zip(seen, seen[1:]) if np.array_equal(a[0], b[0]))


# --------------------------------------------------------------------------------- default off
def test_noise_none_and_noise_off_are_the_plain_run(rig):
    a = _run(rig, duration_s=0.6, track_history=True)
    b = _run(rig, duration_s=0.6, track_history=True, noise=_spec("off", 5))
    c = _run(rig, duration_s=0.6, track_history=True, noise={"level": "off"})
    for r in (a, b, c):
        assert "noise" not in r
    for r in (b, c):
        assert r["history"] == a["history"]
        assert r["envelope"] == a["envelope"] and r["conditions"] == a["conditions"]


# --------------------------------------------------------------------------------- plant conditions
def test_delay_friction_wrist_gain_and_late_hold_reach_the_plant(rig, monkeypatch):
    events = []                      # ("tick", tau, tau_ctrl) per adapter call, ("step", ctrl) per physics step
    real_mj_step = mujoco.mj_step

    def step_spy(model, data, *a, **k):
        events.append(("step", np.array(data.ctrl[:6])))
        return real_mj_step(model, data, *a, **k)

    real_step = um.MujocoUR5eTorqueAdapter.step

    def adapter_spy(self, *, state):
        tau, diag = real_step(self, state=state)
        events.append(("tick", np.array(tau), np.array(diag["tau_controller"])))
        return tau, diag

    monkeypatch.setattr(mujoco, "mj_step", step_spy)
    monkeypatch.setattr(um.MujocoUR5eTorqueAdapter, "step", adapter_spy)
    spec = _spec("realistic", 2, delay_steps=3, wrist_gain=0.5, friction_scale=1.3, late_p_scale=3000.0,
                 disable=["stale"])
    out = _run(rig, duration_s=1.0, noise=spec)
    nz = out["noise"]
    assert out["conditions"]["actuation_delay_steps"] == 3
    assert out["conditions"]["frictionloss_scale"] == pytest.approx(1.3)       # the episode's friction scale reached the model
    assert nz["wrist_gain"] == [1.0, 1.0, 1.0, 0.5, 0.5, 0.5]
    assert nz["late_events"] > 0 and nz["late_extra_steps"] >= nz["late_events"]
    gains = np.array([1, 1, 1, 0.5, 0.5, 0.5])
    n_hold = n_fresh = n_active_wrist = 0
    last_tick = None
    prev_ctrl = None
    for ev in events:
        if ev[0] == "tick":
            last_tick = ev
            continue
        ctrl = ev[1]
        if last_tick is not None:                    # a normal tick: plant torque = tau + (g-1) * tau_controller
            tau, tau_ctrl = last_tick[1], last_tick[2]
            np.testing.assert_allclose(ctrl, tau + (gains - 1.0) * tau_ctrl, atol=1e-12)
            if np.any(np.abs(tau_ctrl[3:]) > 1e-9):
                assert not np.allclose(ctrl[3:], tau[3:], atol=1e-12)     # the gain really changed the wrist torque
                n_active_wrist += 1
            n_fresh += 1
            last_tick = None
        else:                                         # late hold: the previous plant torque, bit-for-bit
            np.testing.assert_array_equal(ctrl, prev_ctrl)
            n_hold += 1
        prev_ctrl = ctrl
    assert n_hold == nz["late_extra_steps"] > 0
    assert n_fresh + n_hold == out["steps_completed"]
    assert n_active_wrist > 20


# --------------------------------------------------------------------------------- the engine path
def _engine(out: Path, *extra, dur="0.5", cfg=V1):
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", MUJOCO_GL="egl")
    cmd = [sys.executable, str(REPO_ROOT / "tools" / "ur5e_mujoco_torque_experiments.py"), "--mode",
           "x-transport-minjerk", "--config", str(cfg), "--start-q-rad", *[str(v) for v in GOAL1_Q],
           "--target-x-delta", "0.05", "--move-duration", "3.0", "--duration", dur, "--seed", "0", "--no-plot",
           "--output-dir", str(out), *extra]
    p = subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=900)
    s = sorted(out.glob("**/summary.json"))
    return p, (json.loads(s[-1].read_text()) if s else None), (s[-1].parent if s else None)


def test_engine_noise_flags_reach_the_loop_and_the_rate_guard_reads_observed(tmp_path):
    p, summ, rd = _engine(tmp_path / "n", "--noise-level", "realistic", "--noise-seed", "2",
                          "--rate-guard-config", str(MODELRATE), "--rate-guard-stage", "r1_shadow")
    assert summ is not None, p.stderr[-500:]
    nz = summ["noise"]
    assert nz["level"] == "realistic" and nz["actuation_delay_steps_effective"] == 3 == summ["actuation_delay_steps"]
    assert nz["wrist_gain"][3] == pytest.approx(0.4326, abs=0.07)       # scene.xml is payload-free: raw measured range
    assert summ["rate_guard"]["n_checks"] >= 240
    rows = [json.loads(line) for line in open(rd / "trace.jsonl")]
    dq = np.array([np.abs(np.array(r["obs_q"]) - np.array(r["q"])).max() for r in rows])
    assert 1e-5 < dq.mean() < 1e-4
    assert all(np.all(np.array(r["obs_qd"])[np.abs(np.array(r["qd"])) < 0.0015] == 0.0) for r in rows)
    # observed TCP is FK of the observed q: the observed-vs-true TCP gap is the q noise through the Jacobian
    gap = np.array([np.linalg.norm(np.array(r["obs_ee_pos"]) - np.array(r["ee_pos"])) for r in rows])
    assert 1e-6 < gap.mean() < 1e-4
    # off == plain, and the noise run differs
    p0, s0, rd0 = _engine(tmp_path / "o")
    rows0 = [json.loads(line) for line in open(rd0 / "trace.jsonl")]
    assert "obs_q" not in rows0[0] and "noise" not in s0
    assert rows0[10]["q"] != rows[10]["q"]


def test_engine_rejects_mixing_new_and_legacy_noise_proxies(tmp_path):
    p, summ, _ = _engine(tmp_path / "x", "--noise-level", "realistic", "--q-noise-std-rad", "1e-5", dur="0.1")
    assert p.returncode != 0 and "conflicts" in (p.stderr + p.stdout)


# --------------------------------------------------------------------------------- (c) tuned_v1, slow
@pytest.mark.slow
def test_tuned_v1_noise_reproduces_a_30hz_mode_that_the_clean_sim_does_not_have(tmp_path):
    """Check (c) of the WP at the settings the production run uses (tuned_v1, +5 cm / 3 s, the engine).

    Asserts ONLY what reproduced: with noise realistic, delay 4 and the measured wrist gain the sim develops a
    growing oscillation in the 25-35 Hz band that noise off / delay 0 does not have. The real arm's growth
    rate (sigma ~ 18 /s) and trip time (0.91-0.97 s) did NOT reproduce (sim sigma ~ 0.4 /s, no trip within
    6 s) -- see the WP report; this test deliberately does not assert them."""
    sys.path.insert(0, str(REPO_ROOT))
    from tools.analysis import fit_real_noise_model as fit

    def osc(rd, key):
        rows = [json.loads(line) for line in open(rd / "trace.jsonl")]
        qd = np.array([r[key] for r in rows])
        best = None
        for j in range(6):
            e = fit.envelope_growth(qd[:, j], 500.0, (25.0, 50.0), t_window=(0.5, float(len(qd) * 0.002)))
            if best is None or e["env_max"] > best["env_max"]:
                best = e
        return best

    _, s_on, rd_on = _engine(tmp_path / "on", "--noise-level", "realistic", "--noise-seed", "0",
                             "--noise-delay-steps", "4", "--noise-wrist-gain", "0.49",
                             "--noise-friction-scale", "1.0", dur="6.0")
    _, s_off, rd_off = _engine(tmp_path / "off", dur="6.0")
    on = osc(rd_on, "obs_qd")
    off = osc(rd_off, "qd")
    assert 25.0 <= on["freq_hz"] <= 35.0 and on["sigma_per_s"] > 0.0
    assert on["env_max"] > 100.0 * max(off["env_max"], 1e-9)
    assert off["sigma_per_s"] < 0.0 or off["env_max"] < 1e-3


# --------------------------------------------------------------------------------- per-joint wrist friction
def test_wrist_friction_scale_matches_the_asset_and_reaches_the_plant(rig, monkeypatch):
    model = rig["model"]
    dof = [int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in JOINTS]
    nominal = model.dof_frictionloss[dof].copy()
    assert nominal[3:] == pytest.approx([ran.WRIST_SIM_FRICTIONLOSS_NM] * 3)    # the MODEL mapping's denominator
    damp0 = model.dof_damping[dof].copy()
    seen = {}
    real_inner = sim._run_goal1_cascade_sim

    def spy(m, **kw):
        seen["fric"] = m.dof_frictionloss[dof].copy()
        seen["damp"] = m.dof_damping[dof].copy()
        return real_inner(m, **kw)

    monkeypatch.setattr(sim, "_run_goal1_cascade_sim", spy)
    nm = ran.load_noise_model()
    ep = ran.draw_episode(nm, "realistic", 4)
    _run(rig, duration_s=0.05, noise=_spec("realistic", 4))
    np.testing.assert_allclose(seen["fric"][3:], ep.friction_scale * ep.friction_scale_joints[3:]
                               * ran.WRIST_SIM_FRICTIONLOSS_NM)                  # measured residual in Nm
    np.testing.assert_allclose(seen["fric"][:3], nominal[:3] * ep.friction_scale)
    _run(rig, duration_s=0.05, noise=_spec("realistic", 4, friction_scale=1.0,
                                           friction_scale_joints=[1, 1, 1, 0, 0.5, 0.25],
                                           damping_scale_joints=[1, 1, 1, 1, 1, 2]))
    np.testing.assert_allclose(seen["fric"], nominal * np.array([1, 1, 1, 0, 0.5, 0.25]))
    np.testing.assert_allclose(seen["damp"], damp0 * np.array([1, 1, 1, 1, 1, 2]))
    # restored after the run: the shared model is not left perturbed
    np.testing.assert_array_equal(model.dof_frictionloss[dof], nominal)
    np.testing.assert_array_equal(model.dof_damping[dof], damp0)
