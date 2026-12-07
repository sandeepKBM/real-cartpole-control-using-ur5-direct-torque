"""Pure-logic tests for ``rl_swingup.disturbances`` and the ``--ff`` / ``--disturb`` CLI plumbing (no simulator)."""
from __future__ import annotations

import argparse
import json

import numpy as np
import pytest

from rl_swingup import disturbances as D

DT = 0.002


def test_resolve_spec_forms():
    assert D.resolve_spec(None) is None
    assert D.resolve_spec("off") is None
    assert D.resolve_spec("default") == D.DEFAULT
    assert D.resolve_spec("default") is not D.DEFAULT          # a copy: callers cannot mutate the preset
    s = D.resolve_spec('{"push_rate_hz": 1.5, "seed": 3}')
    assert s["push_rate_hz"] == 1.5 and s["seed"] == 3
    # missing rate keys = that event type OFF; missing ranges take the DEFAULT range
    assert s["enc_spike_rate_hz"] == s["delay_spike_rate_hz"] == s["stale_burst_rate_hz"] == 0.0
    assert s["push_dthetadot_radps"] == D.DEFAULT["push_dthetadot_radps"]
    with pytest.raises(ValueError):
        D.resolve_spec({"push_rate": 1.0})                      # unknown key
    with pytest.raises(ValueError):
        D.resolve_spec({"push_dthetadot_radps": [2.0, 1.0]})    # lo > hi
    with pytest.raises(ValueError):
        D.resolve_spec("not-a-preset")


def test_resolve_spec_from_file(tmp_path):
    p = tmp_path / "d.json"
    p.write_text(json.dumps({"stale_burst_rate_hz": 2.0}))
    assert D.resolve_spec(str(p))["stale_burst_rate_hz"] == 2.0


def test_default_preset_values_are_the_documented_assumptions():
    d = D.DEFAULT
    assert d["push_rate_hz"] == 0.2 and d["push_dthetadot_radps"] == [0.3, 1.5]
    assert d["enc_spike_rate_hz"] == 0.5 and d["enc_spike_rad"] == [0.02, 0.2]
    assert d["delay_spike_rate_hz"] == 0.2 and d["delay_spike_extra_steps"] == [1, 3]
    assert d["delay_spike_ms"] == [20.0, 100.0]
    assert d["stale_burst_rate_hz"] == 0.3 and d["stale_burst_cycles"] == [5, 20]
    assert "ASSUMED" in D.__doc__


HIGH = {"push_rate_hz": 5.0, "enc_spike_rate_hz": 5.0, "delay_spike_rate_hz": 5.0, "stale_burst_rate_hz": 5.0}


def _sched(seed=11, ep_seed=1234, n_steps=3000, spec=None):
    return D.DisturbanceSchedule(D.resolve_spec({**HIGH, "seed": seed, **(spec or {})}), ep_seed, n_steps, DT)


def test_draws_are_reproducible_and_depend_on_both_seeds():
    a, b = _sched(), _sched()
    assert a.events == b.events
    assert any(a.events[k] for k in D.KINDS)
    assert a.events != _sched(ep_seed=1235).events
    assert a.events != _sched(seed=12).events


def test_changing_one_rate_does_not_reshuffle_other_kinds():
    base = _sched()
    other = _sched(spec={"push_rate_hz": 0.0})
    assert other.events["push"] == []
    for k in ("enc", "delay", "stale"):
        assert other.events[k] == base.events[k]


def test_event_values_respect_ranges_and_signs():
    s = _sched(n_steps=60000, spec={"push_dthetadot_radps": [0.3, 1.5], "enc_spike_rad": [0.02, 0.2],
                                    "delay_spike_extra_steps": [1, 3], "delay_spike_ms": [20.0, 100.0],
                                    "stale_burst_cycles": [5, 20]})
    push = [e["dthetadot"] for e in s.events["push"]]
    assert len(push) > 100 and all(0.3 <= abs(v) <= 1.5 for v in push)
    assert any(v > 0 for v in push) and any(v < 0 for v in push)
    enc = [e["offset"] for e in s.events["enc"]]
    assert all(0.02 <= abs(v) <= 0.2 for v in enc) and any(v > 0 for v in enc) and any(v < 0 for v in enc)
    for e in s.events["delay"]:
        assert 1 <= e["extra_steps"] <= 3 and 10 <= e["duration_steps"] <= 50   # 20-100 ms at 2 ms
    assert all(5 <= e["cycles"] <= 20 for e in s.events["stale"])
    assert all(1 <= e["step"] < 60000 for k in D.KINDS for e in s.events[k])
    # Poisson count ~ rate * duration (5 Hz * 120 s = 600), loose 5-sigma-ish band
    assert 500 < len(push) < 700


def test_pop_due_fires_each_event_once_and_catches_up():
    s = _sched()
    evs = s.events["push"]
    assert len(evs) >= 3
    first = evs[0]["step"]
    assert s.pop_due("push", first - 1) == []
    assert s.pop_due("push", first)[0] is evs[0]
    assert s.pop_due("push", first) == []
    got = s.pop_due("push", 10**9)            # a long late-tick gap: everything left fires, once
    assert len(got) == len(evs) - 1
    assert s.fired()["push"] == s.drawn()["push"] == len(evs)
    assert s.summary() == {"drawn": s.drawn(), "fired": s.fired()}


def test_rate_zero_draws_nothing():
    s = D.DisturbanceSchedule(D.resolve_spec({"seed": 1}), 5, 5000, DT)
    assert s.drawn() == {k: 0 for k in D.KINDS}


def test_disturbance_for_stage_rule():
    assert D.disturbance_for_stage("default", "mid", ("mid", "worst")) == D.DEFAULT
    assert D.disturbance_for_stage("default", "worst", ("mid", "worst")) == D.DEFAULT
    assert D.disturbance_for_stage("default", "off", ("mid", "worst")) is None
    assert D.disturbance_for_stage("default", "realistic", ("mid", "worst")) is None
    assert D.disturbance_for_stage("off", "worst", ("mid", "worst")) is None
    assert D.disturbance_for_stage(None, "worst", ("worst",)) is None


# ----------------------------------------------------------------------------- CLI -> env kwargs
def _demos_args(argv):
    from rl_swingup import demos
    ap = argparse.ArgumentParser()
    demos.add_env_args(ap)
    a = ap.parse_args(argv)
    a.decimation, a.history_k, a.action_scale, a.params = 5, 8, None, None   # normally from the stage-1 checkpoint
    return a


def test_defaults_reach_env_kwargs_unchanged():
    from rl_swingup import stage2
    a = _demos_args([])
    kw = stage2.env_kwargs(a)
    assert kw["force_ff"] is None and kw["disturbance"] is None
    assert a.ff == "world" and a.disturb == "off" and a.disturb_stages == ["mid", "worst"]


@pytest.mark.parametrize("flag,want", [("world", None), ("off", False), ("on", True)])
def test_ff_flag_reaches_env_kwargs(flag, want):
    from rl_swingup import stage2
    kw = stage2.env_kwargs(_demos_args(["--ff", flag]))
    assert kw["force_ff"] is want


def test_disturb_flag_and_stage_gating_reach_env_kwargs():
    from rl_swingup import stage2
    # trainers start in the "off" curriculum stage: not in the default (mid worst) -> disturbance None initially
    a = _demos_args(["--disturb", "default"])
    assert stage2.env_kwargs(a)["disturbance"] is None
    assert stage2.disturbance_from(a) == D.DEFAULT
    assert stage2.disturb_stages_from(a) == ("mid", "worst")
    # ... but listing "off" activates it from the start
    a = _demos_args(["--disturb", "default", "--disturb-stages", "off", "worst"])
    assert stage2.env_kwargs(a)["disturbance"] == D.DEFAULT
    # demos: gated by the level an episode belongs to; level None = ungated
    a = _demos_args(["--disturb", '{"push_rate_hz": 1.0}'])
    kw_for = lambda level: stage2.disturbance_for_stage(stage2.disturbance_from(a), level, stage2.disturb_stages_from(a))  # noqa: E731
    assert kw_for("worst")["push_rate_hz"] == 1.0 and kw_for("realistic") is None


def test_evaluate_env_kwargs_carry_flags_and_omit_them_by_default():
    from rl_swingup import evaluate
    st = {"hold_s": 4.0, "duration_s": 6.0, "k_override": None}
    base = dict(params=None, decimation=5, history_k=8, online_guard=False, action_scale="kick_peak",
                cfg_dir="/tmp/x", noise_spec=None, actors=["law_iface"])
    kw = evaluate.env_kwargs_for(argparse.Namespace(**base, ff="world", disturb="off", disturb_stages=["mid", "worst"]), st)
    assert "force_ff" not in kw and "disturbance" not in kw        # defaults: kwargs identical to before
    kw = evaluate.env_kwargs_for(argparse.Namespace(**base, ff="off", disturb="default", disturb_stages=["mid"]), st)
    assert kw["force_ff"] is False and kw["disturbance"] == D.DEFAULT   # evaluation: always on, no stage gating
    kw = evaluate.env_kwargs_for(argparse.Namespace(**base, ff="on", disturb="off", disturb_stages=["mid"]), st)
    assert kw["force_ff"] is True and "disturbance" not in kw


def test_curriculum_toggles_disturbances_per_stage():
    pytest.importorskip("stable_baselines3")
    from rl_swingup import stage2
    a = _demos_args(["--disturb", "default"])
    a.total_steps, a.curriculum, a.max_wall_s, a.ckpt_every, a.noise_spec = 1000, [0.0, 0.1, 0.45, 0.75], 0.0, 10**9, None
    import tempfile
    from pathlib import Path
    cbs = stage2.build_callbacks(a, Path(tempfile.mkdtemp()), None)
    cur = next(c for c in cbs if type(c).__name__ == "NoiseCurriculum")
    calls = []

    class Env:
        def env_method(self, name, arg):
            calls.append((name, arg))

    class Log:
        def record(self, *x, **k):
            pass

    class Model:                                   # what the callback needs of an SB3 model (as offpolicy._Shim)
        num_timesteps = 0
        logger = Log()

        def get_env(self):
            return Env()

    model = Model()
    cur.init_callback(model)
    for steps, want_stage_on in ((0, False), (50, False), (150, False), (500, True), (800, True)):
        calls.clear()
        cur.num_timesteps = steps
        cur._on_step()
        for name, arg in calls:
            assert name == "set_disturbance"                       # no noise spec -> set_noise is never called
            assert (arg is not None) == want_stage_on
        assert len(calls) == (0 if steps == 50 else 1)             # one call per stage change only


def test_flags_reach_the_offpolicy_trainer_env_kwargs():
    """offpolicy.build_parser inherits demos.add_env_args; its env factory uses demos.env_kwargs_priv -> stage2.env_kwargs."""
    pytest.importorskip("torch")
    from rl_swingup import demos, offpolicy, stage2
    ap = offpolicy.build_parser()
    req = [a for a in ap._actions if a.required]
    argv = []
    for act in req:
        argv += [act.option_strings[0], (list(act.choices)[0] if act.choices else "x")]
    a = ap.parse_args(argv + ["--ff", "off", "--disturb", "default", "--disturb-stages", "off", "worst"])
    a.decimation, a.history_k, a.action_scale, a.params = 5, 8, None, None
    kw = demos.env_kwargs_priv(a)
    assert kw["force_ff"] is False and kw["privileged_obs"] is True
    assert kw["disturbance"] == D.DEFAULT                      # "off" stage listed -> active from the first episode
    a2 = ap.parse_args(argv)
    a2.decimation, a2.history_k, a2.action_scale, a2.params = 5, 8, None, None
    kw2 = demos.env_kwargs_priv(a2)
    assert kw2["force_ff"] is None and kw2["disturbance"] is None
    # the trainer's curriculum callback carries the spec and stages (so it switches set_disturbance per stage)
    pytest.importorskip("stable_baselines3")
    import tempfile
    from pathlib import Path
    a.total_steps, a.noise_spec, a.max_wall_s, a.ckpt_every = 1000, None, 0.0, 10**9
    cur = next(c for c in stage2.build_callbacks(a, Path(tempfile.mkdtemp()), None) if type(c).__name__ == "NoiseCurriculum")
    assert cur.dist == D.DEFAULT and cur.dist_stages == ("off", "worst")
