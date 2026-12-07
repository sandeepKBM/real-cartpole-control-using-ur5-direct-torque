"""Off-policy trainer fixes (2026-12-07): IBRL warm-up selector, full training-state save/load,
alpha preserved by load_learner, replay-buffer state, new CLI flag defaults. Pure torch, no env."""
from __future__ import annotations

import argparse

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("gymnasium")

from rl_swingup import demos as D  # noqa: E402
from rl_swingup import offpolicy as O  # noqa: E402
from rl_swingup import stage2  # noqa: E402
from rl_swingup.env import PRIV_DIM  # noqa: E402
from rl_swingup.policy import build_net  # noqa: E402

OBS = 17


def base_ckpt(seed=0):
    torch.manual_seed(seed)
    net = build_net(OBS, (16, 16))
    return {"obs_dim": OBS, "hidden": [16, 16], "state_dict": net.state_dict(), "meta": {"decimation": 5}}


def filled_buffer(n=600, seed=0):
    rng = np.random.default_rng(seed)
    buf = O.Buffer(1000, OBS, PRIV_DIM)
    for _ in range(n):
        buf.add(rng.normal(size=OBS), rng.uniform(-1, 1), rng.normal(), rng.normal(size=OBS),
                float(rng.random() < 0.05), rng.normal(size=PRIV_DIM), rng.normal(size=PRIV_DIM))
    return buf


def learner(mode="residual", algo="sac", seed=0, **cfg):
    torch.manual_seed(seed)
    return O.Learner(base_ckpt(), OBS, PRIV_DIM, mode=mode, algo=algo, hidden_actor=(32, 32), hidden_critic=(32, 32),
                     batch=64, **cfg)


# ----------------------------------------------------------------- B3: IBRL warm-up selector
class _PickRL:
    """q_min2 stub: the FIRST call (the RL proposal) scores 1, the SECOND (the base proposal) 0 -> argmax picks RL."""

    def __init__(self):
        self.n = 0

    def __call__(self, critic, o, p, a, idx=None):
        v = 1.0 if self.n % 2 == 0 else 0.0
        self.n += 1
        return torch.full((len(o),), v)


def _ibrl(flag, warm=100):
    L = learner("ibrl", "td3", critic_warmup_steps=warm, ibrl_base_until_warm=flag, expl_noise=0.3)
    L.q_min2 = _PickRL()
    return L


def test_ibrl_default_picks_by_critic_even_during_warmup():
    L = _ibrl(False)
    o = np.random.default_rng(0).normal(size=(32, OBS)).astype(np.float32)
    L.env_steps = 0
    a = L.act(o, None)
    base = L.base(torch.as_tensor(o)).reshape(-1).numpy()
    assert L.ibrl_rl_frac(reset=False) == 1.0          # historical: argmax over the untrained critic
    assert not np.allclose(a, base)


def test_ibrl_base_until_warm_acts_with_base_then_hands_over():
    L = _ibrl(True)
    o = np.random.default_rng(0).normal(size=(32, OBS)).astype(np.float32)
    L.env_steps = 99
    a = L.act(o, None)
    base = L.base(torch.as_tensor(o)).reshape(-1).numpy().astype(np.float32)
    np.testing.assert_array_equal(a, base)             # exactly the stage-1 proposal
    assert L.ibrl_rl_frac() == 0.0
    L.env_steps = 100                                  # warm-up over -> critic argmax is back
    a = L.act(o, None)
    assert L.ibrl_rl_frac() == 1.0 and not np.allclose(a, base)


def test_ibrl_flag_is_inert_without_warmup():
    L = _ibrl(True, warm=0)
    L.env_steps = 0
    L.act(np.zeros((4, OBS), np.float32), None)
    assert L.ibrl_rl_frac() == 1.0                     # critic_warmup_steps=0: never overridden


# ----------------------------------------------------------------- B4: full state
def _train(L, buf, rng, n):
    L.env_steps = 10_000
    L.update(lambda: O.mixed_batch(buf, None, 64, 0.0, rng), n)


@pytest.mark.parametrize("mode,algo", [("residual", "sac"), ("ibrl", "td3")])
def test_full_state_roundtrip_continues_identically(mode, algo):
    buf = filled_buffer()
    L1 = learner(mode, algo, init_alpha=0.1)
    _train(L1, buf, np.random.default_rng(1), 40)
    st = L1.full_state()
    if algo == "sac":
        assert abs(L1.alpha - 0.1) > 1e-4              # alpha really moved, so "not reset" is a real check
    L2 = learner(mode, algo, seed=99, init_alpha=0.1)   # different init: everything must come from the state
    L2.load_full_state(st)
    assert L2.alpha == L1.alpha
    for n1, n2 in ((L1.actor, L2.actor), (L1.critic, L2.critic), (L1.critic_t, L2.critic_t)):
        for p1, p2 in zip(n1.parameters(), n2.parameters()):
            assert torch.equal(p1, p2)
    assert (L2.n_updates, L2.n_actor_updates, L2.env_steps) == (L1.n_updates, L1.n_actor_updates, L1.env_steps)
    # optimiser moments restored: the NEXT update from identical RNG is bit-identical in both learners
    for L in (L1, L2):
        torch.manual_seed(5)
        _train(L, buf, np.random.default_rng(2), 6)
    for p1, p2 in zip(L1.critic.parameters(), L2.critic.parameters()):
        assert torch.equal(p1, p2)
    for p1, p2 in zip(L1.actor.parameters(), L2.actor.parameters()):
        assert torch.equal(p1, p2)
    assert L1.alpha == L2.alpha


def test_load_learner_keeps_trained_alpha():
    L = learner("residual", "sac", init_alpha=0.1)
    _train(L, filled_buffer(), np.random.default_rng(1), 40)
    ck = L.checkpoint({}, 123)
    L2 = O.load_learner(ck)
    assert L2.alpha == pytest.approx(L.alpha, rel=1e-6) and abs(L2.alpha - 0.1) > 1e-4
    ck.pop("log_alpha")                                 # old checkpoint without the key: falls back to init_alpha
    assert O.load_learner(ck).alpha == pytest.approx(0.1, rel=1e-6)


def test_buffer_state_roundtrip_including_wrapped_ring():
    for n in (300, 1300):                                # unwrapped, and wrapped past capacity 1000
        b1 = filled_buffer(n, seed=n)
        b2 = O.Buffer(1000, OBS, PRIV_DIM)
        b2.load_state_dict(b1.state_dict())
        assert (b2.n, b2.i) == (b1.n, b1.i)
        for k in O.Buffer._FIELDS:
            np.testing.assert_array_equal(getattr(b1, k), getattr(b2, k))
        r1, r2 = np.random.default_rng(3), np.random.default_rng(3)
        np.testing.assert_array_equal(b1.sample(32, r1)["obs"], b2.sample(32, r2)["obs"])
    with pytest.raises(ValueError):
        O.Buffer(500, OBS, PRIV_DIM).load_state_dict(b1.state_dict())


# ----------------------------------------------------------------- B5/B6 + flags
def test_new_cli_flags_default_to_historical_behaviour():
    a = O.build_parser().parse_args(["--base", "x.pt", "--mode", "residual", "--out", "o"])
    assert a.torch_threads == 1 and a.overlap is False and a.resume is None
    assert a.state_every == 50_000 and a.ibrl_base_until_warm is False and a.terminal_shaping is False
    b = O.build_parser().parse_args(["--base", "x.pt", "--mode", "ibrl", "--algo", "td3", "--out", "o", "--overlap",
                                     "--torch-threads", "4", "--resume", "s.pt", "--state-every", "0",
                                     "--ibrl-base-until-warm", "--terminal-shaping"])
    assert b.torch_threads == 4 and b.overlap and b.resume == "s.pt" and b.state_every == 0
    assert b.ibrl_base_until_warm and b.terminal_shaping


def test_terminal_shaping_flag_reaches_env_kwargs_only_when_set():
    ap = argparse.ArgumentParser()
    D.add_env_args(ap)
    kw = stage2.env_kwargs(ap.parse_args(["--action-scale", "kick_peak"]))
    assert kw["reward"] == {"gamma": 0.995, "guard": 20.0}                    # default dict unchanged
    kw = stage2.env_kwargs(ap.parse_args(["--action-scale", "kick_peak", "--terminal-shaping"]))
    assert kw["reward"]["terminal_shaping"] is True
