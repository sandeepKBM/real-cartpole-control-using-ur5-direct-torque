"""Pure-torch tests of the off-policy learner (no env): residual identity, RLPD batch / ensemble target,
IBRL selection, asymmetric critic wiring, critic warm-up. Run in the mujoco_ur5e env (torch)."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("gymnasium")

from rl_swingup import offpolicy as O  # noqa: E402
from rl_swingup.env import PRIV_DIM  # noqa: E402
from rl_swingup.policy import NumpyPolicy, build_net  # noqa: E402
from rl_swingup.residual import FrozenBase  # noqa: E402

OBS = 17


def base_ckpt(seed=0, const=None):
    torch.manual_seed(seed)
    net = build_net(OBS, (16, 16))
    if const is not None:   # a base that outputs the constant `const` everywhere
        with torch.no_grad():
            for m in net:
                if isinstance(m, torch.nn.Linear):
                    m.weight.zero_()
                    m.bias.zero_()
            net[-1].bias.fill_(const)
    return {"obs_dim": OBS, "hidden": [16, 16], "state_dict": net.state_dict(), "meta": {"decimation": 5}}


def learner(base=None, **kw):
    cfg = dict(hidden_actor=(16, 16), hidden_critic=(16, 16), batch=32)
    cfg.update(kw)
    return O.Learner(base or base_ckpt(), OBS, PRIV_DIM, **cfg)


def fill(buf, n, rng, rew=0.0):
    for _ in range(n):
        buf.add(rng.normal(size=OBS), rng.uniform(-1, 1), rew, rng.normal(size=OBS), 0.0,
                rng.normal(size=PRIV_DIM), rng.normal(size=PRIV_DIM))


def synth_batch(rng, B=32):
    f = lambda *s: torch.as_tensor(rng.normal(size=s).astype(np.float32))
    return {"obs": f(B, OBS), "act": torch.as_tensor(rng.uniform(-1, 1, B).astype(np.float32)), "rew": f(B),
            "nobs": f(B, OBS), "done": torch.zeros(B), "priv": f(B, PRIV_DIM), "npriv": f(B, PRIV_DIM)}


def test_zero_init_residual_reproduces_stage1_exactly(tmp_path):
    ck = base_ckpt(3)
    L = learner(ck, mode="residual", r_max=0.5)
    obs = torch.as_tensor(np.random.default_rng(0).normal(size=(256, OBS)).astype(np.float32)) * 3.0
    a = L.env_action(obs, L.actor.deterministic(obs))
    assert torch.equal(a, FrozenBase(ck)(obs))                       # bitwise equal to clip(stage1 net)
    net = build_net(OBS, (16, 16))
    net.load_state_dict(ck["state_dict"])
    assert torch.equal(a, torch.clamp(net(obs), -1, 1))
    # evaluator path: float64 composition == stage-1 NumpyPolicy.act exactly, through a saved checkpoint
    path = tmp_path / "c.pt"
    torch.save(L.checkpoint({}, 0), path)
    act = O.load_actor(path)
    pol = NumpyPolicy.from_net(net)
    for o in obs.numpy()[:40]:
        assert act(o, {}) == pol.act(o)
    # and it is NOT a stuck-at-zero network: training moves the residual
    for _ in range(30):
        L.update_critic(synth_batch(np.random.default_rng(1)))
        L.update_actor(synth_batch(np.random.default_rng(2)))
    assert not torch.equal(L.env_action(obs, L.actor.deterministic(obs)), FrozenBase(ck)(obs))


def test_rlpd_batch_is_half_demo_and_target_uses_random_pair():
    rng = np.random.default_rng(0)
    on, de = O.Buffer(1000, OBS, PRIV_DIM), O.Buffer(1000, OBS, PRIV_DIM)
    fill(on, 500, rng, rew=0.0)
    fill(de, 500, rng, rew=1.0)
    for _ in range(5):
        b = O.mixed_batch(on, de, 256, 0.5, rng)
        assert int(b["is_demo"].sum()) == 128
        assert torch.all(b["rew"][b["is_demo"]] == 1.0) and torch.all(b["rew"][~b["is_demo"]] == 0.0)
    assert int(O.mixed_batch(on, None, 256, 0.5, rng)["is_demo"].sum()) == 0   # no demos -> all online
    L = learner(mode="rlpd", n_critics=10, critic_ln=True)
    b = synth_batch(rng)
    seen = set()
    for _ in range(40):
        L.target_value(b["nobs"], b["npriv"])
        idx = L.last_target_idx
        assert len(idx) == 2 and len(set(idx)) == 2 and all(0 <= i < 10 for i in idx)
        seen.add(tuple(sorted(idx)))
    assert len(seen) > 10                                           # genuinely random, not a fixed pair
    # the min is taken over exactly the chosen two members
    a = torch.zeros(32)
    q_all = L.q_all(L.critic_t, b["nobs"], b["npriv"], a)
    assert q_all.shape == (10, 32)
    for idx in ([0, 7], [3, 4]):
        assert torch.equal(L.q_min2(L.critic_t, b["nobs"], b["npriv"], a, idx), q_all[idx].min(0).values)
    assert L.critic.layernorm and len(L.critic.ln_w) == 2          # LayerNorm critic really has the LN params


class StubQ(torch.nn.Module):
    """Q(x, a) = -(a - peak)^2, the same for both members; the action is the last input column."""

    def __init__(self, peak):
        super().__init__()
        self.peak, self.n = peak, 2

    def forward(self, x, idx=None):
        q = -(x[:, -1] - self.peak) ** 2
        return torch.stack([q, q])


def ibrl_learner(peak):
    L = learner(base_ckpt(const=0.28), mode="ibrl", algo="td3", asym=True, policy_noise=0.0, expl_noise=0.0)
    with torch.no_grad():   # RL proposal = tanh(atanh(0.9)) = 0.9 everywhere
        L.actor.mean.weight.zero_()
        L.actor.mean.bias.fill_(float(np.arctanh(0.9)))
    L.actor_t.load_state_dict(L.actor.state_dict())
    L.critic = L.critic_t = StubQ(peak)
    return L


@pytest.mark.parametrize("peak,expect_rl", [(0.30, False), (0.85, True)])
def test_ibrl_picks_higher_q_proposal_in_acting_and_target(peak, expect_rl):
    L = ibrl_learner(peak)
    rng = np.random.default_rng(0)
    obs, priv = rng.normal(size=(8, OBS)).astype(np.float32), rng.normal(size=(8, PRIV_DIM)).astype(np.float32)
    a = L.act(obs, priv, explore=False)
    np.testing.assert_allclose(a, 0.9 if expect_rl else 0.28, atol=1e-6)
    assert L.ibrl_rl_frac(reset=False) == (1.0 if expect_rl else 0.0)
    b = synth_batch(rng, 8)
    v = L.target_value(b["nobs"], b["npriv"])
    q = lambda x: -(x - peak) ** 2
    np.testing.assert_allclose(v.numpy(), max(q(0.9), q(0.28)), atol=1e-6)
    assert L.last_ibrl_rl_frac_target == (1.0 if expect_rl else 0.0)


def test_ibrl_evaluator_actor_selects_with_the_saved_critic(tmp_path):
    L = learner(base_ckpt(const=0.28), mode="ibrl", algo="td3")
    path = tmp_path / "i.pt"
    torch.save(L.checkpoint({}, 0), path)
    act = O.load_actor(path)
    o = np.random.default_rng(0).normal(size=OBS).astype(np.float32)
    priv = np.zeros(PRIV_DIM, np.float32)
    a = act(o, {"priv_obs": priv})
    ot, pt = torch.as_tensor(o).reshape(1, -1), torch.as_tensor(priv).reshape(1, -1)
    a_rl = float(torch.tanh(L.actor.mean_raw(ot))[0, 0])
    q = [float(L.q_min2(L.critic, ot, pt, torch.tensor([[x]]))[0]) for x in (a_rl, 0.28)]
    assert a == pytest.approx(a_rl if q[0] > q[1] else 0.28, abs=1e-6)


def test_asymmetric_critic_sees_priv_actor_never_does():
    L = learner(mode="residual", asym=True)
    assert L.critic.in_dim == OBS + PRIV_DIM + 1
    assert L.actor.trunk[0].in_features == OBS
    assert learner(mode="residual", asym=False).critic.in_dim == OBS + 1
    seen = []
    h = L.actor.trunk.register_forward_hook(lambda m, i, o: seen.append(tuple(i[0].shape)))
    rng = np.random.default_rng(0)
    L.update_critic(synth_batch(rng))
    L.update_actor(synth_batch(rng))
    L.act(rng.normal(size=(4, OBS)).astype(np.float32), rng.normal(size=(4, PRIV_DIM)).astype(np.float32))
    h.remove()
    assert seen and all(s[-1] == OBS for s in seen)               # every actor call saw obs only
    o = torch.as_tensor(rng.normal(size=(4, OBS)).astype(np.float32))
    a = torch.zeros(4)
    q1 = L.q_all(L.critic, o, torch.zeros(4, PRIV_DIM), a)
    q2 = L.q_all(L.critic, o, torch.ones(4, PRIV_DIM), a)
    assert not torch.equal(q1, q2)                                # the critic does depend on priv


@pytest.mark.parametrize("mode,algo", [("residual", "sac"), ("residual", "td3"), ("rlpd", "sac"), ("ibrl", "td3")])
def test_critic_warmup_freezes_actor_but_trains_critic(mode, algo):
    L = learner(mode=mode, algo=algo, critic_warmup_steps=100, policy_delay=1, n_critics=2)
    rng = np.random.default_rng(0)
    snap = lambda m: [p.detach().clone() for p in m.parameters()]
    a0, c0, al0 = snap(L.actor), snap(L.critic), float(L.log_alpha)
    L.env_steps = 0
    L.update(lambda: synth_batch(rng), 20)
    assert L.n_updates == 20 and L.n_actor_updates == 0
    assert all(torch.equal(x, y) for x, y in zip(a0, snap(L.actor)))   # actor untouched
    assert float(L.log_alpha) == al0
    assert any(not torch.equal(x, y) for x, y in zip(c0, snap(L.critic)))   # critic trained
    L.env_steps = 100
    L.update(lambda: synth_batch(rng), 20)
    assert L.n_actor_updates > 0
    assert any(not torch.equal(x, y) for x, y in zip(a0, snap(L.actor)))


def test_divergence_guard_resets_critic_and_skips_nonfinite():
    L = learner(q_abort=1.0, snapshot_every=1, critic_lr=3e-2)
    rng = np.random.default_rng(0)
    b = synth_batch(rng)
    b["rew"] = b["rew"] * 0 + 50.0
    for _ in range(60):
        L.update_critic(b)
    assert L.critic_resets > 0
    b["rew"] = b["rew"] * float("nan")
    n = L.n_updates
    assert L.update_critic(b) is False and L.n_updates == n and L.skipped == 1
