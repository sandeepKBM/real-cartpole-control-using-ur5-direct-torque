"""Env-level tests for ``force_ff`` and ``disturbance`` (short episodes; run in the mujoco_ur5e env).

Disturbance events are PLACED explicitly (``env._ep.dist.events`` overwritten after ``reset``) so each
effect is checked at a known tick against an otherwise identical undisturbed episode; one extra test
checks that drawn events reproduce and surface in ``info``.
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("pinocchio")
pytest.importorskip("gymnasium")

from rl_swingup import worlds as W  # noqa: E402
from rl_swingup.env import Goal1SwingupEnv  # noqa: E402

K = 4
SEED = 50002


def world(delay=None):
    w = dict(W.validation_worlds("V1_delay3_latU2_8", 50)[SEED - 50000])
    if delay is not None:
        w["delay"] = delay
    return w


def make(tmp_path, **kw):
    base = dict(decimation=1, history_k=K, hold_s=0.0, duration_s=6.0, online_rate_guard=True,
                cfg_dir=str(tmp_path))
    base.update(kw)
    return Goal1SwingupEnv(**base)


def place(env, **events):
    """Overwrite the drawn events of the running episode (all kinds not given are emptied)."""
    d = env._ep.dist
    for k in d.events:
        d.events[k] = list(events.get(k, []))
    d._next = {k: 0 for k in d.events}


NONE_SPEC = {"seed": 1}   # every rate 0 -> the schedule is empty until ``place`` fills it


def trace(env, n, delay=None, spec=None, events=None, capture=None, a_fn=lambda k: 1.0):
    """reset + ``n`` single-tick steps (decimation 1); per-tick records of what the env sensed."""
    obs, info = env.reset(seed=SEED, options={"world": world(delay)})
    if events is not None:
        place(env, **events)
    ep = env._ep
    rec = [{"theta": ep.tick.theta, "theta_true": ep.tick.theta_true, "thd_true": ep.tick.thd_true,
            "q": np.array(ep.tick.state.q), "x_cart": ep.tick.x_cart}]
    if capture is not None:
        capture(ep)
    for k in range(n):
        obs, r, te, tr, info = env.step(np.array([a_fn(k)], np.float32))
        if te or tr:
            break
        ep = env._ep
        rec.append({"theta": ep.tick.theta, "theta_true": ep.tick.theta_true, "thd_true": ep.tick.thd_true,
                    "q": np.array(ep.tick.state.q), "x_cart": ep.tick.x_cart})
    return rec, info


# ----------------------------------------------------------------------------- defaults unchanged
# Re-measured on the restoring orientation PD (2026-12-07; v3n kp_rot = 5.89 now restores). The old-sign values
# (R 0.5512169369470317, O 240.99802321195602, theta 2.9697627109181486) came from commit d0d2739.
GOLDEN = {"n": 60, "R": 0.5516751569508842, "O": 241.22505620121956, "t_s": 0.6, "theta": 2.9707249600272725}


def _run_golden(env):
    obs, info = env.reset(seed=SEED, options={"world": world()})
    R, O, n = 0.0, float(np.sum(obs)), 0
    for k in range(60):
        obs, r, te, tr, info = env.step(np.array([0.8 * np.sin(0.37 * k)], np.float32))
        R += r
        O += float(np.sum(obs))
        n += 1
        if te or tr:
            break
    return n, R, O, info


def test_defaults_are_bit_identical_to_the_pre_change_env(tmp_path):
    """GOLDEN was measured on the unmodified env (commit d0d2739, before force_ff / disturbance existed)."""
    e = make(tmp_path, decimation=5, history_k=4)
    try:
        n, R, O, info = _run_golden(e)
        assert n == GOLDEN["n"]
        assert R == pytest.approx(GOLDEN["R"], abs=1e-9) and O == pytest.approx(GOLDEN["O"], abs=1e-6)
        assert info["t_s"] == pytest.approx(GOLDEN["t_s"]) and info["truth"]["theta"] == pytest.approx(GOLDEN["theta"], abs=1e-9)
        assert "disturbance" not in info
    finally:
        e.close()
    e2 = make(tmp_path, decimation=5, history_k=4, force_ff=None, disturbance=None)   # explicit None == omitted
    try:
        n2, R2, O2, info2 = _run_golden(e2)
        assert (n2, R2, O2) == (n, R, O)
        assert info2["world"] == info["world"] and "disturbance" not in info2
    finally:
        e2.close()


# ----------------------------------------------------------------------------- force_ff
def _ff_of(env):
    import yaml
    ep = env._ep
    ctrl = yaml.safe_load(ep.cfg_path.read_text())["controller"]
    return bool(ctrl["friction_feedforward"]), str(ep.cfg_path)


@pytest.mark.parametrize("force", [True, False])
def test_force_ff_selects_the_inner_config_file(tmp_path, force):
    e = make(tmp_path, decimation=5, force_ff=force)
    try:
        # the world carries the OPPOSITE ff: the override must win
        w = world()
        w["ff"] = not force
        _, info = e.reset(seed=SEED, options={"world": w})
        assert info["world"]["ff"] is force
        flag, path = _ff_of(e)
        assert flag is force and path.endswith(f"_ff{int(force)}.yaml")
        # and the live controller was built from that config
        assert bool(e._ep.adapter.controller.cfg.friction_feedforward) is force
    finally:
        e.close()


def test_force_ff_none_keeps_the_world_value(tmp_path):
    e = make(tmp_path, decimation=5)
    try:
        for want in (True, False):
            w = world()
            w["ff"] = want
            _, info = e.reset(seed=SEED, options={"world": w})
            assert info["world"]["ff"] is want and _ff_of(e)[1].endswith(f"_ff{int(want)}.yaml")
    finally:
        e.close()


def test_force_ff_rejects_non_bool(tmp_path):
    with pytest.raises(ValueError):
        make(tmp_path, force_ff="off")


# ----------------------------------------------------------------------------- disturbance effects
def test_push_changes_true_thetadot_by_exactly_the_drawn_amount(tmp_path):
    clean, dist = make(tmp_path), make(tmp_path, disturbance=NONE_SPEC)
    try:
        c, _ = trace(clean, 6)
        d, _ = trace(dist, 6, events={"push": [{"step": 3, "dthetadot": 0.7}]})
        for k in (0, 1, 2):
            assert d[k]["thd_true"] == c[k]["thd_true"]
        assert d[3]["thd_true"] - c[3]["thd_true"] == pytest.approx(0.7, abs=1e-9)
        assert d[3]["theta_true"] == c[3]["theta_true"]          # a velocity impulse: position continuous
        assert abs(d[5]["thd_true"] - c[5]["thd_true"]) > 0.3    # and the pendulum really carries it on
    finally:
        clean.close()
        dist.close()


def test_encoder_spike_offsets_the_observation_for_one_sample_only(tmp_path):
    clean, dist = make(tmp_path), make(tmp_path, disturbance=NONE_SPEC)
    try:
        c, _ = trace(clean, 7)
        d, info = trace(dist, 7, events={"enc": [{"step": 3, "offset": -0.15}]})
        for k in range(len(d)):
            assert d[k]["theta_true"] == c[k]["theta_true"]      # truth untouched at every tick
            if k == 3:
                assert d[k]["theta"] - c[k]["theta"] == pytest.approx(-0.15, abs=1e-12)
            else:
                assert d[k]["theta"] == c[k]["theta"]            # one sample, then back to the clean stream
        assert info["disturbance"]["fired"]["enc"] == 1
    finally:
        clean.close()
        dist.close()


def test_encoder_spike_reaches_the_guard_angle_and_the_policy_obs_not_the_truth(tmp_path):
    dist = make(tmp_path, disturbance=NONE_SPEC)
    try:
        dist.reset(seed=SEED, options={"world": world()})
        place(dist, enc=[{"step": 1, "offset": 0.2}])
        dist.step(np.array([0.0], np.float32))                   # acts tick 0, senses tick 1 (the spike)
        ep = dist._ep
        assert ep.ws_seen["theta"] == pytest.approx(ep.tick.theta)            # the guard reads the measured angle
        assert abs(ep.tick.theta - ep.tick.theta_true) > 0.15                 # ... which carries the spike
        obs = dist._observe()[0]
        phi = np.arctan2(obs[0], obs[1])
        assert abs(phi - (dist._g1.wrap_pi(ep.tick.theta - ep.hanging))) < 1e-6   # obs built from the measured angle
    finally:
        dist.close()


def test_delay_spike_changes_the_actuation_lag(tmp_path):
    START, DUR, EXTRA, BASE = 40, 30, 2, 3
    logs = []

    def capture(ep):
        orig = ep.adapter.step

        def wrapped(state):
            tau, diag = orig(state=state)
            logs.append({"cmd": np.array(diag["tau_controller_commanded"]), "app": np.array(diag["tau_controller"]),
                         "n": ep.adapter.actuation_delay_steps, "fifo": len(ep.adapter._delay_fifo), "tick": ep.step_i})
            return tau, diag
        ep.adapter.step = wrapped

    e = make(tmp_path, disturbance=NONE_SPEC)
    try:
        _, info = trace(e, 90, delay=BASE, events={"delay": [{"step": START, "extra_steps": EXTRA, "duration_steps": DUR}]},
                        capture=capture, a_fn=lambda k: 0.5 * np.sin(0.2 * k))
        by_tick = {r["tick"]: r for r in logs}
        assert by_tick[START - 1]["n"] == BASE and by_tick[START - 1]["fifo"] == BASE
        assert by_tick[START]["n"] == BASE + EXTRA and by_tick[START]["fifo"] == BASE + EXTRA
        end = START + DUR
        assert by_tick[end - 1]["n"] == BASE + EXTRA
        assert by_tick[end]["n"] == BASE and by_tick[end]["fifo"] == BASE
        # the lag itself: applied(k) == commanded(k - n) inside each regime (a pure FIFO delay of n steps)
        for k in range(START + EXTRA, end):                       # lengthened window
            np.testing.assert_allclose(by_tick[k]["app"], by_tick[k - BASE - EXTRA]["cmd"])
        for k in range(end, end + 20):                            # back to the base delay
            np.testing.assert_allclose(by_tick[k]["app"], by_tick[k - BASE]["cmd"])
        for k in range(10, START):                                # and the base delay before
            np.testing.assert_allclose(by_tick[k]["app"], by_tick[k - BASE]["cmd"])
        assert info["disturbance"]["fired"]["delay"] == 1
    finally:
        e.close()


def test_delay_spike_with_zero_base_delay_adds_then_removes_the_lag(tmp_path):
    START, DUR, EXTRA = 30, 20, 2
    seen = []

    def capture(ep):
        orig = ep.adapter.step

        def wrapped(state):
            tau, diag = orig(state=state)
            seen.append((ep.step_i, ep.adapter.actuation_delay_steps, np.array(diag["tau_controller"]),
                         diag.get("tau_controller_commanded")))
            return tau, diag
        ep.adapter.step = wrapped

    e = make(tmp_path, disturbance=NONE_SPEC)
    try:
        trace(e, 70, delay=0, events={"delay": [{"step": START, "extra_steps": EXTRA, "duration_steps": DUR}]},
              capture=capture, a_fn=lambda k: 0.5 * np.sin(0.2 * k))
        n_at = {t: n for t, n, _, _ in seen}
        assert n_at[START - 1] == 0 and n_at[START] == EXTRA and n_at[START + DUR] == 0
        cmd = {t: np.array(c) for t, _, _, c in seen if c is not None}
        app = {t: a for t, _, a, _ in seen}
        for k in range(START + EXTRA, START + DUR):
            np.testing.assert_allclose(app[k], cmd[k - EXTRA])
    finally:
        e.close()


def test_stale_burst_repeats_the_observed_arm_state(tmp_path):
    START, N = 20, 5
    e = make(tmp_path, disturbance=NONE_SPEC)
    try:
        d, info = trace(e, 40, events={"stale": [{"step": START, "cycles": N}]})
        # sanity: the arm state moves every tick outside the burst (otherwise "repeated" would prove nothing)
        for k in range(8, START - 1):
            assert not np.array_equal(d[k]["q"], d[k + 1]["q"])
        for k in range(START, START + N):                        # frozen at the last fresh value (tick START - 1)
            np.testing.assert_array_equal(d[k]["q"], d[START - 1]["q"])
            assert d[k]["x_cart"] == d[START - 1]["x_cart"]       # the cascade sees the frozen TCP too
        assert not np.array_equal(d[START + N]["q"], d[START - 1]["q"])     # fresh again after N cycles
        assert not np.array_equal(d[START + N]["q"], d[START + N - 1]["q"])
        # the pendulum encoder is a separate sensor: it keeps updating inside the burst
        assert d[START + 1]["theta"] != d[START]["theta"] or d[START + 2]["theta"] != d[START + 1]["theta"]
        assert info["disturbance"]["fired"]["stale"] == 1
    finally:
        e.close()


def test_stale_burst_does_not_change_the_plant_only_what_is_read(tmp_path):
    """Frozen reads: truth at tick START differs from what the controller sees (the arm kept moving)."""
    e = make(tmp_path, disturbance=NONE_SPEC)
    try:
        e.reset(seed=SEED, options={"world": world()})
        place(e, stale=[{"step": 10, "cycles": 6}])
        for _ in range(12):
            e.step(np.array([1.0], np.float32))
        ep = e._ep
        true_q = np.array(ep.data.qpos[:6])
        assert not np.allclose(true_q, ep.tick.state.q, atol=0, rtol=0)
        assert np.max(np.abs(true_q - ep.tick.state.q)) > 0.0
    finally:
        e.close()


# ----------------------------------------------------------------------------- draws, info, curriculum hook
def test_drawn_events_reproduce_and_are_reported_in_info(tmp_path):
    spec = {"push_rate_hz": 2.0, "enc_spike_rate_hz": 2.0, "delay_spike_rate_hz": 2.0, "stale_burst_rate_hz": 2.0, "seed": 7}
    e = make(tmp_path, decimation=5, duration_s=4.0, disturbance=spec)
    try:
        e.reset(seed=SEED, options={"world": world()})
        ev1 = {k: list(v) for k, v in e._ep.dist.events.items()}
        drawn1 = e._ep.dist.drawn()
        e.reset(seed=SEED, options={"world": world()})
        assert {k: list(v) for k, v in e._ep.dist.events.items()} == ev1
        e.reset(seed=SEED + 1, options={"world": world()})
        assert {k: list(v) for k, v in e._ep.dist.events.items()} != ev1
        e.reset(seed=SEED, options={"world": world()})
        info = None
        for _ in range(2000):
            _, _, te, tr, info = e.step(np.array([0.0], np.float32))
            if te or tr:
                break
        assert info["disturbance"]["drawn"] == drawn1
        assert sum(drawn1.values()) > 0
        assert all(0 <= info["disturbance"]["fired"][k] <= drawn1[k] for k in drawn1)
        assert sum(info["disturbance"]["fired"].values()) > 0     # the episode really ran through events
    finally:
        e.close()


def test_set_disturbance_takes_effect_at_next_reset_and_none_turns_it_off(tmp_path):
    e = make(tmp_path, decimation=5, duration_s=2.0)
    try:
        _, info = e.reset(seed=SEED, options={"world": world()})
        assert "disturbance" not in info
        e.set_disturbance("default")
        _, info = e.reset(seed=SEED, options={"world": world()})
        assert "disturbance" in info
        e.set_disturbance(None)
        _, info = e.reset(seed=SEED, options={"world": world()})
        assert "disturbance" not in info
    finally:
        e.close()


def test_disturbance_does_not_touch_the_noise_path(tmp_path):
    """Both may be active: a real-arm noise spec plus disturbances, independent."""
    noise = {"model": None, "level": "realistic", "seed": 0, "overrides": {}}
    e = make(tmp_path, decimation=5, duration_s=2.0, noise=noise, disturbance="default")
    try:
        _, info = e.reset(seed=SEED, options={"world": world()})
        assert "disturbance" in info and e._ep.nrt is not None
        for _ in range(20):
            _, _, te, tr, info = e.step(np.array([0.3], np.float32))
            if te or tr:
                break
        assert "disturbance" in info
    finally:
        e.close()
