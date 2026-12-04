"""Unit tests of simulation/real_arm_noise.py (pure numpy; no MuJoCo).

Each test asserts the DOWNSTREAM effect on the produced observation / drawn episode, never that a flag
was accepted (CLAUDE.md s7).
"""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from simulation import real_arm_noise as ran  # noqa: E402


@dataclasses.dataclass
class S:
    q: np.ndarray
    qd: np.ndarray
    ee_pos: np.ndarray
    ee_quat: np.ndarray
    ee_lin_vel: np.ndarray
    ee_ang_vel: np.ndarray
    jacobian: np.ndarray
    time_s: float = 0.0


RNG_J = np.random.default_rng(5)
JAC = RNG_J.normal(size=(6, 6))


def fake_fk(q):
    """A smooth fake FK: position = JAC[:3] @ q, quaternion from a fixed unit vector, Jacobian = JAC."""
    pos = JAC[:3] @ np.asarray(q, float)
    return pos, np.array([1.0, 0.0, 0.0, 0.0]), JAC.copy()


def state(q=None, qd=None):
    q = np.array([-2.3688, -2.1801, -1.8838, -0.7962, -1.5707963, 0.0206]) if q is None else np.asarray(q, float)
    qd = np.zeros(6) if qd is None else np.asarray(qd, float)
    return S(q=q, qd=qd, ee_pos=fake_fk(q)[0], ee_quat=np.array([1.0, 0, 0, 0]), ee_lin_vel=JAC[:3] @ qd,
             ee_ang_vel=JAC[3:] @ qd, jacobian=JAC.copy())


@pytest.fixture(scope="module")
def nm():
    return ran.load_noise_model()


def runtime(nm, level="realistic", seed=0, fk=fake_fk, **ov):
    return ran.RealArmNoise(ran.draw_episode(nm, level, seed, ov), fk=fk)


# ------------------------------------------------------------------------------------ off = identity
def test_level_off_is_identity_object(nm):
    rt = runtime(nm, "off")
    st = state()
    assert rt.observe(st) is st
    assert rt.late_check() == 0
    tau = np.arange(6.0)
    np.testing.assert_array_equal(rt.plant_torque(tau, tau), tau)
    ep = rt.p
    assert ep.delay_steps == 0 and ep.friction_scale == 1.0 and ep.stale_fraction == 0.0
    assert np.all(ep.wrist_gain == 1.0) and np.all(ep.q_std_rad == 0.0)


def test_level_off_with_overrides_still_off(nm):
    # an explicit delay override must not switch an OFF episode on
    ep = ran.draw_episode(nm, "off", 3, {"delay_steps": 4, "wrist_gain": 0.5})
    assert ep.delay_steps == 0 and np.all(ep.wrist_gain == 1.0)


def test_unknown_override_and_level_rejected(nm):
    with pytest.raises(ValueError):
        ran.draw_episode(nm, "realistic", 0, {"not_a_key": 1})
    with pytest.raises(ValueError):
        ran.draw_episode(nm, "extreme", 0)
    with pytest.raises(ValueError):
        ran.draw_episode(nm, "realistic", 0, {"disable": ["nonsense"]})


# ------------------------------------------------------------------------------------ determinism
def test_seeded_episode_and_observation_sequence_reproduce(nm):
    seq = []
    for _ in range(2):
        rt = runtime(nm, "worst", seed=11)
        seq.append((rt.p.as_dict(), np.array([rt.observe(state()).q for _ in range(300)])))
    assert seq[0][0] == seq[1][0]
    np.testing.assert_array_equal(seq[0][1], seq[1][1])
    other = runtime(nm, "worst", seed=12)
    assert not np.array_equal(other.observe(state()).q, seq[0][1][0])


def test_worst_level_draws_vary_per_episode_and_realistic_stale_is_measured(nm):
    p_worst = [ran.draw_episode(nm, "worst", s).stale_fraction for s in range(200)]
    assert min(p_worst) >= 0.0 and max(p_worst) <= 0.25396825396825395 + 1e-12
    assert np.std(p_worst) > 0.03                       # genuinely per-episode U(0, 0.254)
    assert ran.draw_episode(nm, "realistic", 7).stale_fraction == pytest.approx(0.0024184421531844363)
    d = [ran.draw_episode(nm, "worst", s).delay_steps for s in range(200)]
    assert set(d) == {3, 4}
    assert {ran.draw_episode(nm, "realistic", s).delay_steps for s in range(50)} == {3}
    d2 = {ran.draw_episode(nm, "realistic", s, {"delay_range": (2, 5)}).delay_steps for s in range(200)}
    assert d2 == {2, 3, 4, 5}                            # per-episode randomisation over a range


# ------------------------------------------------------------------------------------ q noise + quant
def test_q_noise_std_per_joint_matches_model_and_is_quantised(nm):
    rt = runtime(nm, "realistic", seed=1, disable=["stale"])
    st = state()
    q = np.array([rt.observe(st).q for _ in range(40000)])
    want = np.array([nm["joint_position_noise"]["std_rad"]["realistic"][j] for j in nm["joint_order"]])
    got = (q - st.q).std(0)
    np.testing.assert_allclose(got, want, rtol=0.04)
    # independent across joints
    c = np.corrcoef((q - st.q).T)
    assert np.max(np.abs(c - np.eye(6))) < 0.03
    # quantised on the absolute encoder grid
    step = np.array([nm["joint_position_noise"]["quantization_step_rad"][j] for j in nm["joint_order"]])
    frac = q / step
    np.testing.assert_allclose(frac, np.round(frac), atol=1e-6)
    # white: lag-1 autocorrelation ~ 0
    x = q[:, 0] - q[:, 0].mean()
    assert abs(np.dot(x[:-1], x[1:]) / np.dot(x, x)) < 0.03


def test_q_noise_can_be_scaled_and_quantisation_switched_off(nm):
    rt = runtime(nm, "realistic", seed=1, disable=["stale"], q_std_scale=2.0, quantize=False)
    st = state()
    q = np.array([rt.observe(st).q for _ in range(20000)])
    base = np.array([nm["joint_position_noise"]["std_rad"]["realistic"][j] for j in nm["joint_order"]])
    np.testing.assert_allclose((q - st.q).std(0), 2.0 * base, rtol=0.05)
    step = nm["joint_position_noise"]["quantization_step_rad"]["shoulder_pan"]
    assert np.std(np.round(q[:, 0] / step) - q[:, 0] / step) > 0.1   # NOT on the grid


# ------------------------------------------------------------------------------------ TCP from FK(q_noisy)
def test_tcp_is_fk_of_noisy_q_and_velocity_is_jacobian_times_reported_qd(nm):
    rt = runtime(nm, "worst", seed=2, disable=["stale"])
    st = state(qd=[0.05, -0.03, 0.04, 0.02, 0.1, -0.2])
    for _ in range(20):
        o = rt.observe(st)
        assert not np.array_equal(o.q, st.q)
        np.testing.assert_allclose(o.ee_pos, fake_fk(o.q)[0], atol=1e-15)       # FK of the NOISY q
        assert not np.allclose(o.ee_pos, st.ee_pos, atol=1e-12)                   # not the true TCP
        np.testing.assert_allclose(o.ee_lin_vel, JAC[:3] @ o.qd, atol=1e-15)
        np.testing.assert_allclose(o.ee_ang_vel, JAC[3:] @ o.qd, atol=1e-15)
    assert st.q[0] == -2.3688            # the input state is not mutated


# ------------------------------------------------------------------------------------ qd deadband
def test_qd_zero_at_rest_and_in_deadband_but_truth_above(nm):
    rt = runtime(nm, "realistic", seed=3, disable=["stale"], qd_white_std_radps=0.0)
    db = nm["joint_velocity"]["deadband_radps"]["realistic"]
    assert db == 0.0015
    slow = np.array([0.0, 0.5 * db, -0.9 * db, 0.99 * db, -0.2 * db, 1e-9])
    o = rt.observe(state(qd=slow))
    np.testing.assert_array_equal(o.qd, np.zeros(6))                            # exactly 0
    assert np.all(o.ee_lin_vel == 0.0) and np.all(o.ee_ang_vel == 0.0)
    fast = np.array([0.1, -0.2, 0.3, 1.5 * db, -2.0 * db, 0.01])
    o = rt.observe(state(qd=fast))
    np.testing.assert_array_equal(o.qd, fast)                                    # truth, no lag, no noise at 0 white
    # white part only when moving, never at rest
    rt = runtime(nm, "worst", seed=3, disable=["stale"])
    assert all(np.all(rt.observe(state()).qd == 0.0) for _ in range(200))
    moving = np.array([rt.observe(state(qd=np.full(6, 0.2))).qd for _ in range(2000)])
    assert moving.std(0).min() == pytest.approx(nm["joint_velocity"]["white_std_radps"]["worst"], rel=0.1)


def test_qd_is_not_finite_difference_of_noisy_q(nm):
    rt = runtime(nm, "realistic", seed=4, disable=["stale"])
    st = state()
    obs = [rt.observe(st) for _ in range(500)]
    fd = np.diff(np.array([o.q for o in obs]), axis=0) / 0.002
    assert np.abs(fd).max() > 1e-3                      # noisy q differences are huge (mrad/s) ...
    assert all(np.all(o.qd == 0.0) for o in obs)        # ... and the reported qd ignores them


# ------------------------------------------------------------------------------------ stale reads
def _runs(flags):
    runs, n = [], 0
    for f in flags:
        if f:
            n += 1
        elif n:
            runs.append(n)
            n = 0
    return np.array(runs)


def test_stale_fraction_matches_p_and_a_stale_cycle_repeats_everything(nm):
    p = 0.10
    N = 150000
    rt = runtime(nm, "realistic", seed=5, stale_p=p, qd_white_std_radps=0.0)
    st = state()
    prev = None
    flags = []
    for i in range(N):
        o = rt.observe(st)
        flags.append(rt.last_stale)
        if rt.last_stale:                                # a stale cycle repeats q, qd AND the TCP exactly
            np.testing.assert_array_equal(o.q, prev.q)
            np.testing.assert_array_equal(o.ee_pos, prev.ee_pos)
            np.testing.assert_array_equal(o.qd, prev.qd)
        else:
            assert prev is None or not np.array_equal(o.q, prev.q)   # fresh sample: new noise draw
        prev = o
    flags = np.array(flags)
    assert abs(flags.mean() - p) < 0.006               # runs are correlated: ~6 sigma of an iid Bernoulli
    assert rt.summary()["stale_fraction_observed"] == pytest.approx(flags.mean())


def test_stale_run_lengths_are_the_measured_set_and_mostly_one(nm):
    rt = runtime(nm, "realistic", seed=8, stale_p=0.004)          # isolated runs
    st = state()
    flags = []
    for _ in range(150000):
        rt.observe(st)
        flags.append(rt.last_stale)
    runs = _runs(flags)
    assert len(runs) > 300
    assert (runs == 1).mean() > 0.97                                # mostly 1 (measured 99.87 %)
    assert np.isin(runs, [1, 3, 4]).all()                           # only measured lengths: runs never abut


def test_stale_run_lengths_follow_the_measured_histogram_when_isolated(nm):
    # tiny p so runs never abut: run-length histogram == measured {1: 4446, 3: 4, 4: 2}
    ep = ran.draw_episode(nm, "realistic", 9, {"stale_p": 0.002})
    assert ep.stale_run_lengths == (1, 3, 4)
    np.testing.assert_allclose(ep.stale_run_probs, np.array([4446, 4, 2]) / 4452.0)
    # a forced-length model: all probability on 4 -> every stale run is exactly 4 long
    rt = runtime(nm, "realistic", seed=9, stale_p=0.02, stale_run_probs={4: 1.0})
    st = state()
    flags = []
    for _ in range(100000):
        rt.observe(st)
        flags.append(rt.last_stale)
    runs = _runs(flags)
    assert set(runs.tolist()) == {4}                         # exactly 4: runs never abut


def test_stale_start_prob_inverts_the_fraction_formula():
    for f in (0.0024, 0.05, 0.25):
        s = ran.stale_start_prob(f, (1, 3, 4), (0.9, 0.06, 0.04))
        e = 1 * 0.9 + 3 * 0.06 + 4 * 0.04
        assert e / (e + 1.0 + (1.0 - s) / s) == pytest.approx(f, rel=1e-12)   # renewal: run, 1 fresh, geometric
    assert ran.stale_start_prob(0.0, (1,), (1.0,)) == 0.0
    assert ran.stale_start_prob(0.6, (1,), (1.0,)) == 1.0          # above E/(E+1) = 0.5: unreachable, capped


def test_high_stale_fraction_never_abuts_runs_and_keeps_the_fraction(nm):
    # The worst level draws up to 25 % repeats; the real logs at that fraction still show no run of 2,
    # so every stale run must be followed by a fresh cycle and the fraction must still match.
    p = 0.25
    rt = runtime(nm, "realistic", seed=11, stale_p=p)
    st = state()
    flags = []
    for _ in range(150000):
        rt.observe(st)
        flags.append(rt.last_stale)
    runs = _runs(flags)
    assert np.isin(runs, [1, 3, 4]).all() and (runs == 1).mean() > 0.99
    assert abs(np.mean(flags) - p) < 0.006


# ------------------------------------------------------------------------------------ late cycles
def test_late_cycles_rate_and_hold_length(nm):
    rt = runtime(nm, "realistic", seed=6, late_p_scale=2000.0)   # p ~ 0.048 per cycle
    ks = np.array([rt.late_check() for _ in range(100000)])
    p = (ks > 0).mean()
    assert p == pytest.approx(2.392025669852617e-05 * 2000.0, rel=0.1)
    assert ks[ks > 0].min() >= 1
    assert (ks[ks > 0] == 1).mean() > 0.5                        # mostly 1-2 ms late -> 1 extra step
    assert ks.max() <= int(round(12.416342 / 2.0)) + 1           # never beyond the measured maximum
    assert rt.n_late_events == int((ks > 0).sum())
    assert runtime(nm, "realistic", seed=6, disable=["late"]).late_check() == 0


# ------------------------------------------------------------------------------------ torque path
def test_wrist_gain_applies_to_controller_part_only_and_payload_correction(nm):
    rt = runtime(nm, "worst", seed=0, wrist_gain=0.5)
    assert np.all(rt.p.wrist_gain[:3] == 1.0) and np.all(rt.p.wrist_gain[3:] == 0.5)
    tau_ctrl = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    tau_total = tau_ctrl + np.full(6, 10.0)                       # + gravity part
    out = rt.plant_torque(tau_total, tau_ctrl)
    np.testing.assert_allclose(out, [11, 12, 13, 12, 12.5, 13])   # gravity part untouched, ctrl wrist halved
    # payload correction: payload-free plant gets the raw measured range, payload plant the corrected one
    raw = [ran.draw_episode(nm, "realistic", s, plant_has_payload=False).wrist_gain[3] for s in range(100)]
    cor = [ran.draw_episode(nm, "realistic", s, plant_has_payload=True).wrist_gain[3] for s in range(100)]
    assert 0.4326 - 1e-9 <= min(raw) and max(raw) <= 0.4918 + 1e-9
    assert min(cor) >= 0.4326 * 1.0528 - 1e-9 and max(cor) <= 0.4918 * 1.0630 + 1e-9
    assert np.mean(cor) > np.mean(raw)
    w = [ran.draw_episode(nm, "worst", s).wrist_gain[3] for s in range(300)]
    assert 0.45 <= min(w) and max(w) <= 1.0 and max(w) > 0.9


def test_friction_scale_ranges(nm):
    r = [ran.draw_episode(nm, "realistic", s).friction_scale for s in range(300)]
    w = [ran.draw_episode(nm, "worst", s).friction_scale for s in range(300)]
    assert 0.75 <= min(r) and max(r) <= 1.25
    assert 0.5 <= min(w) and max(w) <= 1.4 and min(w) < 0.6 and max(w) > 1.3
    assert ran.draw_episode(nm, "worst", 1, {"friction_scale": 1.0}).friction_scale == 1.0


def test_disabling_a_component_does_not_reshuffle_the_others(nm):
    a = ran.draw_episode(nm, "worst", 21)
    b = ran.draw_episode(nm, "worst", 21, {"disable": ["wrist_gain"]})
    assert b.delay_steps == a.delay_steps and b.friction_scale == a.friction_scale
    assert b.stale_fraction == a.stale_fraction and np.all(b.wrist_gain == 1.0)


# ------------------------------------------------------------------------------------ CLI plumbing
def test_cli_spec_round_trip_reaches_the_episode(nm):
    import argparse
    ap = argparse.ArgumentParser()
    ran.add_noise_arguments(ap)
    a = ap.parse_args(["--noise-level", "worst", "--noise-seed", "5", "--noise-delay-steps", "4",
                       "--noise-wrist-gain-range", "0.45", "0.5", "--noise-disable", "late", "--noise-no-quantize"])
    spec = ran.noise_spec_from_args(a)
    assert spec["level"] == "worst" and spec["seed"] == 5
    ep = ran.episode_from_spec(spec)
    assert ep.delay_steps == 4 and 0.45 <= ep.wrist_gain[3] <= 0.5
    assert ep.p_late_per_cycle == 0.0 and np.all(ep.q_quant_step_rad == 0.0)
    # spec -> CLI -> spec is lossless
    ap2 = argparse.ArgumentParser()
    ran.add_noise_arguments(ap2)
    spec2 = ran.noise_spec_from_args(ap2.parse_args(ran.noise_spec_to_cli(spec)))
    assert spec2 == spec
    off = ap.parse_args([])
    assert ran.noise_spec_from_args(off) is None and ran.episode_from_spec(None) is None


# ------------------------------------------------------------------------------------ per-joint wrist friction
def _held(nm, j):
    return nm["friction_residual_after_firmware_comp"]["per_joint"][j]["held_without_moving_p99_abs_tau_nm"]


def _eff_wrist(ep):
    return ep.friction_scale * ep.friction_scale_joints[3:] * ran.WRIST_SIM_FRICTIONLOSS_NM


def test_wrist_friction_is_drawn_per_joint_inside_the_measured_residual_range(nm):
    for level, top in (("realistic", "p90"), ("worst", "p100")):
        eff = np.array([_eff_wrist(ran.draw_episode(nm, level, s)) for s in range(400)])
        for k, j in enumerate(("wrist_1", "wrist_2", "wrist_3")):
            h = _held(nm, j)
            assert eff[:, k].min() >= h["p10"] - 1e-9 and eff[:, k].max() <= h[top] + 1e-9
            assert eff[:, k].max() - eff[:, k].min() > 0.8 * (h[top] - h["p10"])      # really spans the range
        assert abs(np.corrcoef(eff.T)[0, 1]) < 0.2                                   # independent per joint
    ep = ran.draw_episode(nm, "realistic", 3)
    assert np.all(ep.friction_scale_joints[:3] == 1.0)       # shoulder/elbow keep the scalar friction_scale only
    # the global scale does not leak into the wrists (an explicit override moves shoulder/elbow, not the wrists)
    a = ran.draw_episode(nm, "realistic", 3)
    b = ran.draw_episode(nm, "realistic", 3, {"friction_scale": 1.3})
    np.testing.assert_allclose(_eff_wrist(a), _eff_wrist(b))


def test_wrist_friction_switch_override_and_isolated_stream(nm):
    base = ran.draw_episode(nm, "worst", 5)
    off = ran.draw_episode(nm, "worst", 5, {"disable": ["wrist_friction"]})
    assert np.all(off.friction_scale_joints == 1.0) and off.friction_scale == base.friction_scale
    assert off.delay_steps == base.delay_steps and off.stale_fraction == base.stale_fraction   # no reshuffle
    np.testing.assert_array_equal(off.wrist_gain, base.wrist_gain)
    ex = ran.draw_episode(nm, "worst", 5, {"friction_scale_joints": [1, 1, 1, 0, 0, 0], "friction_scale": 1.0})
    np.testing.assert_array_equal(ex.friction_scale_joints, [1, 1, 1, 0, 0, 0])
    assert ran.draw_episode(nm, "off", 5).friction_scale_joints.tolist() == [1.0] * 6
    assert ran.draw_episode(nm, "worst", 5, {"disable": ["friction"]}).friction_scale_joints.tolist() == [1.0] * 6
    d = ran.draw_episode(nm, "worst", 5, {"damping_scale_joints": [1, 1, 1, 2, 2, 2]}).damping_scale_joints
    assert d.tolist() == [1, 1, 1, 2, 2, 2]


def test_per_joint_friction_cli_round_trip(nm):
    import argparse
    ap = argparse.ArgumentParser()
    ran.add_noise_arguments(ap)
    a = ap.parse_args(["--noise-level", "realistic", "--noise-friction-scale-joints", "1", "1", "1", "0", "0.5", "0.25",
                       "--noise-damping-scale-joints", "1", "1", "1", "1", "1", "3"])
    spec = ran.noise_spec_from_args(a)
    ep = ran.episode_from_spec(spec)
    assert ep.friction_scale_joints.tolist() == [1, 1, 1, 0, 0.5, 0.25] and ep.damping_scale_joints[5] == 3
    ap2 = argparse.ArgumentParser()
    ran.add_noise_arguments(ap2)
    assert ran.noise_spec_from_args(ap2.parse_args(ran.noise_spec_to_cli(spec))) == spec
