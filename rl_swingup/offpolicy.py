"""Off-policy stage-2 trainer: residual RL, RLPD, IBRL, asymmetric critic -- ONE compact torch learner.

Design choice: a custom learner (not an SB3 SAC/TD3 subclass). SB3's off-policy algorithms have one
actor/critic input, a fixed 2-critic pair, uniform replay and no hook for (a) an ensemble with a random
2-subset target, (b) 50/50 demo/online batches, (c) IBRL's argmax-Q target over two proposers, (d) a critic
that sees extra privileged features the actor does not. Overriding all of that means re-writing ``train``
anyway, so the learner is written directly (~one file); SB3 is reused only for ``SubprocVecEnv`` and the env
construction / noise curriculum / reward config are IMPORTED from ``stage2`` (not copied).

Action conventions (all in ENV action units, [-1, 1]):
* ``u`` = the RL actor's own squashed output. Env action ``a = u`` (rlpd / ibrl), or
  ``a = clip(base(obs) + r_max * u)`` (residual; ``base`` = frozen stage 1, ``residual.py``).
* The replay buffer and the critic live in ENV-action space: ``Q(obs[, priv], a)``. Demos (the law's own
  action) therefore need no relabelling and every mode shares one buffer layout.
* Truncated (timeout) episodes are treated as terminal in the TD target (``done`` from the vec env; the
  stored next-obs is zeros whatever the env returned -- the env now returns the real final observation on a
  timeout, for SB3 PPO's bootstrap, and this trainer deliberately ignores it; the timeout also carries a -5 penalty).

Methods
-------
residual   SAC or TD3 over ``u``; mean head zero-initialised => step 0 == stage 1 exactly.
rlpd       SAC + symmetric sampling (``--demo-ratio`` of every batch from demos), LayerNorm critic
           ensemble (default 10, target min over a RANDOM subset of 2), ``--utd`` critic updates per env
           step, actor/alpha updated once per ``round(utd)`` critic updates (Ball et al. 2023, 2302.02948).
           RLPD's LayerNorm finding: normalising the critic's hidden layers bounds Q on out-of-distribution
           actions, which is what stops off-policy value divergence when offline data is mixed in.
ibrl       TD3 + the frozen stage-1 policy as a second proposer (Hu et al. 2023, 2311.02198). Acting and
           the TD target both take the proposal with the higher min-Q; only the RL proposal gets noise.
           NOTE: with ``--asym-critic`` the acting-time selector needs privileged features (sim-only),
           so such a policy is evaluable in sim but NOT deployable; checkpoint meta says ``deployable``.
asym       ``--asym-critic``: critic input = obs + priv (``env.PRIV_DIM``) + action; actor input = obs only.

Divergence guards: grad-norm clipping, TD targets clamped to ``+-q_clip``, non-finite losses skip the step,
and if ``|mean Q|`` exceeds ``q_abort`` the critic is restored from the last healthy snapshot (counted in
``critic_resets``).

Example::

    python -m rl_swingup.offpolicy --params v3n --base outputs/rl_swingup/stage1_v3n/policy.pt \
        --algo sac --mode residual --residual-max 0.3 --asym-critic --sample-ff off \
        --curriculum 0 0.1 0.45 0.75 --noise-spec '{"model": null, "level": "realistic", "seed": 0, "overrides": {}}' \
        --guard-penalty 20 --hold-s 3 --total-steps 1000000 --n-envs 8 --seed 0 --out outputs/rl_swingup/off_res
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rl_swingup import demos as D
from rl_swingup.env import PRIV_DIM
from rl_swingup.residual import ActorNet, FrozenBase, compose

MODES = ("residual", "rlpd", "ibrl")
ALGOS = ("sac", "td3")


# ----------------------------------------------------------------------------- networks
class EnsembleQ(nn.Module):
    """N independent critics as batched matmuls. ``forward(x[B, in], idx=None) -> [len(idx) or N, B]``.
    ``layernorm``: Linear -> LayerNorm -> ReLU in every hidden layer (RLPD)."""

    def __init__(self, n: int, in_dim: int, hidden=(256, 256), layernorm: bool = False):
        super().__init__()
        self.n, self.in_dim, self.layernorm = int(n), int(in_dim), bool(layernorm)
        dims = [self.in_dim, *[int(h) for h in hidden], 1]
        self.W, self.b = nn.ParameterList(), nn.ParameterList()
        for i in range(len(dims) - 1):
            bound = 1.0 / math.sqrt(dims[i])
            self.W.append(nn.Parameter(torch.empty(self.n, dims[i], dims[i + 1]).uniform_(-bound, bound)))
            self.b.append(nn.Parameter(torch.empty(self.n, 1, dims[i + 1]).uniform_(-bound, bound)))
        if self.layernorm:
            self.ln_w = nn.ParameterList([nn.Parameter(torch.ones(self.n, 1, h)) for h in dims[1:-1]])
            self.ln_b = nn.ParameterList([nn.Parameter(torch.zeros(self.n, 1, h)) for h in dims[1:-1]])

    def forward(self, x: torch.Tensor, idx=None) -> torch.Tensor:
        sel = (lambda p: p) if idx is None else (lambda p: p[idx])
        h = x.unsqueeze(0).expand(self.n if idx is None else len(idx), -1, -1)
        last = len(self.W) - 1
        for i in range(last + 1):
            h = torch.baddbmm(sel(self.b[i]), h, sel(self.W[i]))
            if i < last:
                if self.layernorm:
                    h = F.layer_norm(h, (h.shape[-1],)) * sel(self.ln_w[i]) + sel(self.ln_b[i])
                h = F.relu(h)
        return h.squeeze(-1)


# ----------------------------------------------------------------------------- replay
class Buffer:
    """Ring buffer of transitions (obs, action, reward, next_obs, done, priv, next_priv)."""

    def __init__(self, capacity: int, obs_dim: int, priv_dim: int):
        self.cap, self.n, self.i = int(capacity), 0, 0
        self.obs = np.zeros((self.cap, obs_dim), np.float32)
        self.nobs = np.zeros((self.cap, obs_dim), np.float32)
        self.act = np.zeros(self.cap, np.float32)
        self.rew = np.zeros(self.cap, np.float32)
        self.done = np.zeros(self.cap, np.float32)
        self.priv = np.zeros((self.cap, priv_dim), np.float32)
        self.npriv = np.zeros((self.cap, priv_dim), np.float32)

    def __len__(self) -> int:
        return self.n

    def add(self, obs, act, rew, nobs, done, priv, npriv) -> None:
        j = self.i
        self.obs[j], self.act[j], self.rew[j], self.nobs[j] = obs, act, rew, nobs
        self.done[j], self.priv[j], self.npriv[j] = done, priv, npriv
        self.i = (self.i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    @classmethod
    def from_npz(cls, path, priv_dim: int, need_priv: bool) -> "Buffer":
        z = np.load(path, allow_pickle=False)
        n = len(z["action"])
        if need_priv and ("priv_obs" not in z or "next_priv_obs" not in z):
            raise ValueError(f"{path}: demos lack priv_obs/next_priv_obs (needed by --asym-critic); re-collect with rl_swingup.demos")
        b = cls(n, z["obs"].shape[1], priv_dim)
        b.obs[:], b.nobs[:] = z["obs"], z["next_obs"]
        b.act[:], b.rew[:] = z["action"], z["reward"]
        b.done[:] = np.logical_or(z["terminated"], z["truncated"]).astype(np.float32)
        if "priv_obs" in z:
            b.priv[:], b.npriv[:] = z["priv_obs"], z["next_priv_obs"]
        b.n = n
        return b

    _FIELDS = ("obs", "nobs", "act", "rew", "done", "priv", "npriv")

    def state_dict(self) -> dict:
        """Filled rows only (a ring that has not wrapped has ``i == n``), so the file is as small as the data."""
        return {"cap": self.cap, "n": self.n, "i": self.i, **{k: getattr(self, k)[: self.n].copy() for k in self._FIELDS}}

    def load_state_dict(self, st: dict) -> None:
        if int(st["cap"]) != self.cap:
            raise ValueError(f"replay capacity {st['cap']} in the state != --buffer-size {self.cap}")
        n = int(st["n"])
        for k in self._FIELDS:
            getattr(self, k)[:n] = st[k]
        self.n, self.i = n, int(st["i"])

    def sample(self, k: int, rng: np.random.Generator) -> dict:
        ix = rng.integers(0, self.n, size=int(k))
        return {"obs": self.obs[ix], "act": self.act[ix], "rew": self.rew[ix], "nobs": self.nobs[ix],
                "done": self.done[ix], "priv": self.priv[ix], "npriv": self.npriv[ix]}


def mixed_batch(online: Buffer, demo: Buffer | None, batch: int, demo_ratio: float, rng) -> dict:
    """RLPD symmetric sampling: ``round(batch * demo_ratio)`` rows from the demos, the rest online
    (each with replacement). Returns torch tensors plus ``is_demo`` (bool)."""
    nd = int(round(batch * demo_ratio)) if (demo is not None and len(demo) > 0) else 0
    parts = [online.sample(batch - nd, rng)]
    flag = [np.zeros(batch - nd, bool)]
    if nd:
        parts.append(demo.sample(nd, rng))
        flag.append(np.ones(nd, bool))
    out = {k: torch.as_tensor(np.concatenate([p[k] for p in parts])) for k in parts[0]}
    out["is_demo"] = torch.as_tensor(np.concatenate(flag))
    return out


# ----------------------------------------------------------------------------- learner
DEFAULTS = dict(
    algo="sac", mode="residual", r_max=0.3, n_critics=2, critic_ln=False, asym=False, utd=1.0,
    batch=256, gamma=0.995, tau=0.005, actor_lr=3e-4, critic_lr=3e-4, alpha_lr=3e-4, init_alpha=0.1,
    target_entropy=-1.0, hidden_actor=(256, 256), hidden_critic=(256, 256), log_std_init=-1.5,
    expl_noise=0.1, policy_noise=0.2, noise_clip=0.5, policy_delay=2, grad_clip=10.0, q_clip=100.0,
    q_abort=500.0, snapshot_every=500, demo_ratio=0.0, critic_warmup_steps=0,
    ibrl_base_until_warm=False)


class Learner:
    """Actor / critic / targets / optimisers for all three modes. No env inside (testable on synthetic data)."""

    def __init__(self, base_ckpt: dict, obs_dim: int, priv_dim: int = PRIV_DIM, **cfg):
        c = {**DEFAULTS, **cfg}
        if c["mode"] not in MODES or c["algo"] not in ALGOS:
            raise ValueError(f"mode {c['mode']!r} / algo {c['algo']!r}")
        if c["mode"] == "ibrl" and c["algo"] != "td3":
            raise ValueError("IBRL is TD3-based: --algo td3")
        if int(c["n_critics"]) < 2:
            raise ValueError("n_critics must be >= 2 (min over a pair)")
        self.c, self.obs_dim, self.priv_dim = c, int(obs_dim), int(priv_dim)
        self.asym, self.mode, self.algo = bool(c["asym"]), c["mode"], c["algo"]
        self.r_max = float(c["r_max"])
        self.base = FrozenBase(base_ckpt)
        if self.base.ckpt["obs_dim"] != self.obs_dim:
            raise ValueError(f"base obs_dim {self.base.ckpt['obs_dim']} != env obs_dim {self.obs_dim}")
        self.actor = ActorNet(self.obs_dim, c["hidden_actor"], c["log_std_init"])
        if self.mode == "residual":
            self.actor.zero_init_mean()
        qin = self.obs_dim + (self.priv_dim if self.asym else 0) + 1
        self.critic = EnsembleQ(c["n_critics"], qin, c["hidden_critic"], c["critic_ln"])
        self.critic_t = copy.deepcopy(self.critic).requires_grad_(False)
        self.actor_t = copy.deepcopy(self.actor).requires_grad_(False) if self.algo == "td3" else None
        self.a_opt = torch.optim.Adam(self.actor.parameters(), lr=c["actor_lr"])
        self.q_opt = torch.optim.Adam(self.critic.parameters(), lr=c["critic_lr"])
        self.log_alpha = torch.tensor(math.log(c["init_alpha"]), requires_grad=(self.algo == "sac"))
        self.al_opt = torch.optim.Adam([self.log_alpha], lr=c["alpha_lr"]) if self.algo == "sac" else None
        self.env_steps = 0            # set by the training loop; gates the critic warm-up
        self.n_updates = self.n_actor_updates = self.critic_resets = self.skipped = 0
        self.last_target_idx = None
        self.last_ibrl_rl_frac_target = float("nan")
        self.act_rl_picks = self.act_picks = 0
        self._snap = copy.deepcopy(self.critic.state_dict())
        self.stats = {"critic_loss": float("nan"), "q_mean": float("nan"), "actor_loss": float("nan")}

    # -- helpers
    @property
    def alpha(self) -> float:
        return float(self.log_alpha.detach().exp()) if self.algo == "sac" else 0.0

    def env_action(self, obs, u):
        return compose(self.base(obs), u, self.r_max) if self.mode == "residual" else u

    def _qx(self, obs, priv, a):
        parts = [obs] + ([priv] if self.asym else []) + [a.reshape(-1, 1)]
        return torch.cat(parts, -1)

    def q_all(self, critic, obs, priv, a, idx=None):
        return critic(self._qx(obs, priv, a), idx)

    def q_min2(self, critic, obs, priv, a, idx=None):
        """min over a critic PAIR: ``idx`` (len 2) or, if None, the first two members."""
        return self.q_all(critic, obs, priv, a, [0, 1] if idx is None else idx).min(0).values

    def _random_pair(self):
        n = self.critic.n
        return [0, 1] if n == 2 else torch.randperm(n)[:2].tolist()

    # -- acting
    @torch.no_grad()
    def act(self, obs: np.ndarray, priv: np.ndarray | None, explore: bool = True) -> np.ndarray:
        """Env actions for a batch of observations -> (B,) float32."""
        o = torch.as_tensor(np.asarray(obs, np.float32))
        p = torch.as_tensor(np.asarray(priv, np.float32)) if priv is not None else torch.zeros(len(o), self.priv_dim)
        if self.algo == "sac":
            u = self.actor.sample(o)[0] if explore else self.actor.deterministic(o)
        else:
            u = self.actor.deterministic(o)
            if explore:
                u = torch.clamp(u + self.c["expl_noise"] * torch.randn_like(u), -1.0, 1.0)
        a = self.env_action(o, u)
        if self.mode == "ibrl":
            a_b = self.base(o)
            if self.c["ibrl_base_until_warm"] and self.env_steps < self.c["critic_warmup_steps"]:
                # critic still in warm-up (random / barely trained): its argmax over {RL, base} is noise,
                # so propose the stage-1 base action only
                pick_rl = torch.zeros(len(o), dtype=torch.bool)
            else:
                q_rl, q_b = self.q_min2(self.critic, o, p, a), self.q_min2(self.critic, o, p, a_b)
                pick_rl = q_rl > q_b
            a = torch.where(pick_rl.unsqueeze(-1), a, a_b)
            self.act_rl_picks += int(pick_rl.sum())
            self.act_picks += len(o)
        return a.reshape(-1).numpy().astype(np.float32)

    # -- updates
    @torch.no_grad()
    def target_value(self, nobs, npriv):
        """Bootstrap value V(s') for the TD target (per mode); sets ``last_target_idx``."""
        idx = self._random_pair()
        self.last_target_idx = idx
        if self.mode == "ibrl":
            c = self.c
            noise = (torch.randn(len(nobs), 1) * c["policy_noise"]).clamp(-c["noise_clip"], c["noise_clip"])
            a_rl = torch.clamp(self.actor_t.deterministic(nobs) + noise, -1.0, 1.0)
            a_b = self.base(nobs)
            q_rl = self.q_min2(self.critic_t, nobs, npriv, a_rl, idx)
            q_b = self.q_min2(self.critic_t, nobs, npriv, a_b, idx)
            self.last_ibrl_rl_frac_target = float((q_rl > q_b).float().mean())
            return torch.maximum(q_rl, q_b)
        if self.algo == "sac":
            u, logp = self.actor.sample(nobs)
            a = self.env_action(nobs, u)
            return self.q_min2(self.critic_t, nobs, npriv, a, idx) - self.alpha * logp
        c = self.c
        noise = (torch.randn(len(nobs), 1) * c["policy_noise"]).clamp(-c["noise_clip"], c["noise_clip"])
        u = torch.clamp(self.actor_t.deterministic(nobs) + noise, -1.0, 1.0)
        return self.q_min2(self.critic_t, nobs, npriv, self.env_action(nobs, u), idx)

    def update_critic(self, b: dict) -> bool:
        c = self.c
        y = b["rew"] + c["gamma"] * (1.0 - b["done"]) * self.target_value(b["nobs"], b["npriv"])
        y = torch.clamp(y, -c["q_clip"], c["q_clip"])
        q = self.q_all(self.critic, b["obs"], b["priv"], b["act"])
        loss = ((q - y.unsqueeze(0)) ** 2).mean(1).sum()          # each member regresses y; mean over batch
        if not torch.isfinite(loss):
            self.skipped += 1
            return False
        self.q_opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), c["grad_clip"])
        self.q_opt.step()
        with torch.no_grad():
            for p, pt in zip(self.critic.parameters(), self.critic_t.parameters()):
                pt.mul_(1.0 - c["tau"]).add_(c["tau"] * p)
            qm = float(q.mean())
        self.stats["critic_loss"], self.stats["q_mean"] = float(loss.detach()) / self.critic.n, qm
        self.n_updates += 1
        if not math.isfinite(qm) or abs(qm) > c["q_abort"]:       # divergence: roll the critic back
            self.critic.load_state_dict(self._snap)
            self.critic_t.load_state_dict(self._snap)
            self.critic_resets += 1
        elif self.n_updates % c["snapshot_every"] == 0:
            self._snap = copy.deepcopy(self.critic.state_dict())
        return True

    def _actor_q(self, q):   # (n, B) -> (B,)
        return q.mean(0) if self.critic.n > 2 else (q.min(0).values if self.algo == "sac" else q[0])

    def update_actor(self, b: dict) -> None:
        c = self.c
        o, p = b["obs"], b["priv"]
        if self.algo == "sac":
            u, logp = self.actor.sample(o)
            q = self.q_all(self.critic, o, p, self.env_action(o, u))
            loss = (self.alpha * logp - self._actor_q(q)).mean()
        else:
            u = self.actor.deterministic(o)
            loss = -self._actor_q(self.q_all(self.critic, o, p, self.env_action(o, u))).mean()
        self.a_opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), c["grad_clip"])
        self.a_opt.step()
        if self.algo == "sac":
            al_loss = -(self.log_alpha * (logp.detach() + c["target_entropy"]).mean())
            self.al_opt.zero_grad()
            al_loss.backward()
            self.al_opt.step()
        else:
            with torch.no_grad():
                for pa, pt in zip(self.actor.parameters(), self.actor_t.parameters()):
                    pt.mul_(1.0 - c["tau"]).add_(c["tau"] * pa)
        self.stats["actor_loss"] = float(loss.detach())
        self.n_actor_updates += 1

    def actor_every(self) -> int:
        return max(1, int(round(self.c["utd"]))) if self.algo == "sac" else int(self.c["policy_delay"])

    def update(self, sample_fn, n: int) -> None:
        """``n`` critic updates; the actor (and alpha) update every ``actor_every()`` of them -- except
        while ``env_steps < critic_warmup_steps``, when the actor is frozen and only the critic trains."""
        for _ in range(int(n)):
            ok = self.update_critic(sample_fn())
            if ok and self.n_updates % self.actor_every() == 0 and self.env_steps >= self.c["critic_warmup_steps"]:
                self.update_actor(sample_fn())

    # -- diagnostics
    @torch.no_grad()
    def probe(self, obs: np.ndarray) -> dict:
        o = torch.as_tensor(np.asarray(obs, np.float32))
        a = self.env_action(o, self.actor.deterministic(o)) if self.mode != "ibrl" else self.actor.deterministic(o)
        d = a - self.base(o)
        return {"resid_abs_mean": float(d.abs().mean()) if self.mode == "residual" else float("nan"),
                "act_rms_vs_base": float(d.pow(2).mean().sqrt())}

    def ibrl_rl_frac(self, reset: bool = True) -> float:
        f = self.act_rl_picks / self.act_picks if self.act_picks else float("nan")
        if reset:
            self.act_rl_picks = self.act_picks = 0
        return f

    # -- checkpoint
    def checkpoint(self, meta: dict, steps: int) -> dict:
        return {"kind": "offpolicy", "version": 1, "mode": self.mode, "algo": self.algo, "r_max": self.r_max,
                "asym": self.asym, "obs_dim": self.obs_dim, "priv_dim": self.priv_dim, "steps": int(steps),
                "deployable": not (self.mode == "ibrl" and self.asym),
                "cfg": {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.c.items()},
                "actor": {k: v.detach().cpu() for k, v in self.actor.state_dict().items()},
                "critic": {k: v.detach().cpu() for k, v in self.critic.state_dict().items()},
                "log_alpha": float(self.log_alpha.detach()),
                "base": self.base.ckpt, "meta": meta}

    # -- full training state (resume)
    def full_state(self) -> dict:
        """Everything the update rule depends on: nets, targets, alpha, optimisers, counters, snapshot."""
        cp = lambda m: {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        return {"actor": cp(self.actor), "critic": cp(self.critic), "critic_t": cp(self.critic_t),
                "actor_t": None if self.actor_t is None else cp(self.actor_t),
                "log_alpha": float(self.log_alpha.detach()),
                "a_opt": copy.deepcopy(self.a_opt.state_dict()), "q_opt": copy.deepcopy(self.q_opt.state_dict()),
                "al_opt": None if self.al_opt is None else copy.deepcopy(self.al_opt.state_dict()),
                "snap": {k: v.clone() for k, v in self._snap.items()},
                "counters": {"env_steps": self.env_steps, "n_updates": self.n_updates,
                             "n_actor_updates": self.n_actor_updates, "critic_resets": self.critic_resets,
                             "skipped": self.skipped, "act_rl_picks": self.act_rl_picks,
                             "act_picks": self.act_picks, "last_target_idx": self.last_target_idx,
                             "last_ibrl_rl_frac_target": self.last_ibrl_rl_frac_target},
                "stats": dict(self.stats)}

    def load_full_state(self, st: dict) -> None:
        self.actor.load_state_dict(st["actor"])
        self.critic.load_state_dict(st["critic"])
        self.critic_t.load_state_dict(st["critic_t"])
        if self.actor_t is not None:
            self.actor_t.load_state_dict(st["actor_t"])
        with torch.no_grad():
            self.log_alpha.fill_(float(st["log_alpha"]))     # NOT re-initialised from init_alpha
        self.a_opt.load_state_dict(st["a_opt"])
        self.q_opt.load_state_dict(st["q_opt"])
        if self.al_opt is not None:
            self.al_opt.load_state_dict(st["al_opt"])
        self._snap = {k: v.clone() for k, v in st["snap"].items()}
        for k, v in st["counters"].items():
            setattr(self, k, v)
        self.stats = dict(st["stats"])


# ----------------------------------------------------------------------------- loading / evaluation actor
def load_learner(path_or_ck) -> Learner:
    ck = torch.load(path_or_ck, map_location="cpu", weights_only=False) if not isinstance(path_or_ck, dict) else path_or_ck
    if ck.get("kind") != "offpolicy":
        raise ValueError("not an offpolicy checkpoint")
    cfg = dict(ck["cfg"])
    for k in ("hidden_actor", "hidden_critic"):
        cfg[k] = tuple(cfg[k])
    L = Learner(ck["base"], ck["obs_dim"], ck["priv_dim"], **cfg)
    L.actor.load_state_dict(ck["actor"])
    L.critic.load_state_dict(ck["critic"])
    L.critic_t.load_state_dict(ck["critic"])
    if "log_alpha" in ck:   # keep the trained temperature (older checkpoints lack it -> init_alpha)
        with torch.no_grad():
            L.log_alpha.fill_(float(ck["log_alpha"]))
    return L


class OffActor:
    """Deterministic evaluation actor ``actor(obs, info) -> action``. residual: float64
    ``clip(base_np + r_max*tanh(mean))`` (bit-identical to stage 1 when the residual is zero); rlpd: ``tanh(mean)``;
    ibrl: the higher-min-Q of {RL proposal, stage-1 proposal} (needs ``info["priv_obs"]`` if the critic is asymmetric)."""

    def __init__(self, path):
        torch.set_num_threads(1)
        self.L = load_learner(path)
        self.base_np = self.L.base.numpy_policy()
        self.picks = [0, 0]

    @torch.no_grad()
    def __call__(self, obs, info=None) -> float:
        L = self.L
        o = torch.as_tensor(np.asarray(obs, np.float32)).reshape(1, -1)
        mean_raw = float(L.actor.mean_raw(o)[0, 0])
        base_a = self.base_np.act(obs)
        if L.mode == "residual":
            return float(np.clip(base_a + L.r_max * np.tanh(mean_raw), -1.0, 1.0))
        a_rl = float(np.tanh(mean_raw))
        if L.mode == "rlpd":
            return a_rl
        priv = torch.as_tensor(np.asarray((info or {}).get("priv_obs", np.zeros(L.priv_dim)), np.float32)).reshape(1, -1)
        if L.asym and (info is None or "priv_obs" not in info):
            raise RuntimeError("IBRL with an asymmetric critic needs info['priv_obs'] (run the env with privileged_obs=True)")
        qs = [float(L.q_min2(L.critic, o, priv, torch.tensor([[x]], dtype=torch.float32))[0]) for x in (a_rl, base_a)]
        pick_rl = qs[0] > qs[1]
        self.picks[0 if pick_rl else 1] += 1
        return a_rl if pick_rl else float(base_a)


def load_actor(path):
    return OffActor(path)


# ----------------------------------------------------------------------------- training loop
CSV_COLS = ("step", "updates", "actor_updates", "critic_loss", "q_mean", "actor_loss", "alpha", "resid_abs_mean",
            "act_rms_vs_base", "ibrl_rl_frac", "ibrl_rl_frac_target", "critic_resets", "skipped", "demo_frac",
            "noise_level", "wall_s")


def make_vec_env(a, n_envs: int, noise_spec=None):
    """stage2's env construction with ``privileged_obs=True`` (info['priv_obs'] each step)."""
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
    from rl_swingup import stage2
    kw = D.env_kwargs_priv(a)
    fns = [stage2._make_env_fn(kw, i, stage2.W.TRAIN_SEED_BASE + 1000 * a.seed, noise_spec) for i in range(n_envs)]
    return DummyVecEnv(fns) if n_envs == 1 else SubprocVecEnv(fns, start_method="spawn")


class _Shim:
    """Just enough of an SB3 model for stage2's NoiseCurriculum callback (so it is imported, not copied)."""

    class _Log:
        def record(self, *a, **k):
            pass

    def __init__(self, venv):
        self._venv, self.num_timesteps, self.logger = venv, 0, self._Log()

    def get_env(self):
        return self._venv


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    D.add_env_args(ap, hold_s=3.0)
    ap.add_argument("--base", required=True, help="stage-1 policy.pt (the frozen base / IBRL proposer)")
    ap.add_argument("--algo", choices=ALGOS, default="sac")
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--residual-max", type=float, default=0.3, help="r_max: residual authority in action units")
    ap.add_argument("--demos", default=None, help="npz from rl_swingup.demos")
    ap.add_argument("--demo-ratio", type=float, default=0.5, help="fraction of each batch drawn from --demos")
    ap.add_argument("--n-critics", type=int, default=None, help="default 10 for rlpd, else 2")
    ap.add_argument("--critic-ln", action=argparse.BooleanOptionalAction, default=None,
                    help="LayerNorm critic; default ON for rlpd, off otherwise")
    ap.add_argument("--utd", type=float, default=None, help="critic updates per env step; default 1 (rlpd: 1)")
    ap.add_argument("--asym-critic", action="store_true")
    ap.add_argument("--hidden-actor", type=int, nargs="+", default=[256, 256])
    ap.add_argument("--hidden-critic", type=int, nargs="+", default=[256, 256])
    ap.add_argument("--critic-warmup-steps", type=int, default=0, help="env steps with the actor frozen, critic training")
    ap.add_argument("--learning-starts", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--buffer-size", type=int, default=300_000)
    ap.add_argument("--actor-lr", type=float, default=3e-4)
    ap.add_argument("--critic-lr", type=float, default=3e-4)
    ap.add_argument("--init-alpha", type=float, default=0.1)
    ap.add_argument("--target-entropy", type=float, default=-1.0)
    ap.add_argument("--log-std-init", type=float, default=-1.5)
    ap.add_argument("--expl-noise", type=float, default=0.1, help="TD3/IBRL exploration noise on the RL proposal")
    ap.add_argument("--q-clip", type=float, default=100.0)
    ap.add_argument("--q-abort", type=float, default=500.0)
    ap.add_argument("--grad-clip", type=float, default=10.0)
    ap.add_argument("--curriculum", type=float, nargs=4, default=[0.0, 0.10, 0.45, 0.75],
                    help="progress fractions at which noise level becomes off/realistic/mid/worst")
    ap.add_argument("--delay-max", type=int, default=None,
                    help="mid / worst stages draw the actuation delay U{3, delay_max} (stage2.stage_noise)")
    ap.add_argument("--total-steps", type=int, default=3000)
    ap.add_argument("--n-envs", type=int, default=2)
    ap.add_argument("--max-wall-s", type=float, default=0.0)
    ap.add_argument("--ckpt-every", type=int, default=50_000)
    ap.add_argument("--log-every", type=int, default=50, help="CSV row every this many critic updates")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--state-every", type=int, default=50_000,
                    help="env steps between full training-state checkpoints (<out>/train_state.pt, one file, "
                         "overwritten atomically); 0 = off. Resume with --resume")
    ap.add_argument("--resume", default=None, metavar="PATH",
                    help="resume from a train_state.pt (same --out, same architecture/args; envs restart a fresh "
                         "episode, in-flight episodes are not restored)")
    ap.add_argument("--torch-threads", type=int, default=1,
                    help="learner torch threads in the main process (default 1 = historical behaviour)")
    ap.add_argument("--overlap", action="store_true",
                    help="overlap env stepping with learning: step_async -> learner updates -> step_wait. The "
                         "action is chosen BEFORE that step's updates (one-update-stale policy) and the updates "
                         "sample a buffer that lacks the step in flight. Default off = exact historical semantics")
    ap.add_argument("--ibrl-base-until-warm", action="store_true",
                    help="IBRL: while env_steps < --critic-warmup-steps act with the stage-1 base proposal "
                         "instead of an argmax over an untrained critic (default OFF: changes early IBRL behaviour)")
    return ap


def resolve_args(a):
    rl = a.mode == "rlpd"
    a.n_critics = a.n_critics if a.n_critics is not None else (10 if rl else 2)
    a.critic_ln = a.critic_ln if a.critic_ln is not None else rl
    a.utd = a.utd if a.utd is not None else 1.0
    if a.mode == "ibrl" and a.algo != "td3":
        raise SystemExit("--mode ibrl is TD3-based: pass --algo td3")
    if rl and not a.demos:
        raise SystemExit("--mode rlpd needs --demos (symmetric sampling)")
    if rl and a.algo != "sac":
        raise SystemExit("--mode rlpd is SAC-based: pass --algo sac")
    return a


def train(a, log=print) -> dict:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, int(a.torch_threads)))
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed + 12345)
    base_ck = torch.load(a.base, map_location="cpu", weights_only=False)
    D.resolve_from_base(a, base_ck)
    resolve_args(a)
    from rl_swingup import stage2
    noise_spec = json.loads(a.noise_spec) if a.noise_spec else None
    start_spec = None if noise_spec is None else {**noise_spec, "level": "off"}
    venv = make_vec_env(a, a.n_envs, start_spec)
    obs_dim = int(venv.observation_space.shape[0])
    cfg = dict(algo=a.algo, mode=a.mode, r_max=a.residual_max, n_critics=a.n_critics, critic_ln=a.critic_ln,
               asym=a.asym_critic, utd=a.utd, batch=a.batch_size,
               gamma=a.gamma, actor_lr=a.actor_lr,
               critic_lr=a.critic_lr, init_alpha=a.init_alpha, target_entropy=a.target_entropy,
               log_std_init=a.log_std_init, hidden_actor=tuple(a.hidden_actor),
               hidden_critic=tuple(a.hidden_critic), expl_noise=a.expl_noise, grad_clip=a.grad_clip, q_clip=a.q_clip,
               q_abort=a.q_abort, demo_ratio=a.demo_ratio if a.demos else 0.0,
               critic_warmup_steps=a.critic_warmup_steps, ibrl_base_until_warm=a.ibrl_base_until_warm)
    L = Learner(base_ck, obs_dim, PRIV_DIM, **cfg)
    online = Buffer(a.buffer_size, obs_dim, PRIV_DIM)
    demo = Buffer.from_npz(a.demos, PRIV_DIM, a.asym_critic) if a.demos else None
    meta = {"args": {k: v for k, v in vars(a).items()}, "base_path": str(a.base)}
    cbs = stage2.build_callbacks(a, out, venv)
    curriculum = next(c for c in cbs if type(c).__name__ == "NoiseCurriculum")
    shim = _Shim(venv)
    curriculum.init_callback(shim)

    csv_path, ep_path = out / "train_log.csv", out / "episodes.jsonl"
    resuming = a.resume is not None
    fh = csv_path.open("a" if resuming else "w", newline="")
    wr = csv.DictWriter(fh, CSV_COLS)
    if not (resuming and csv_path.exists() and csv_path.stat().st_size > 0):
        wr.writeheader()
    probe_obs = None if demo is None else demo.obs[rng.integers(0, len(demo), size=min(512, len(demo)))]
    t0, steps, next_ckpt, owed = time.time(), 0, int(a.ckpt_every), 0.0
    last_logged_updates = 0
    demo_frac_acc, last_demo = [], [0.0]
    state_path = out / "train_state.pt"
    if resuming:
        tst = torch.load(a.resume, map_location="cpu", weights_only=False)
        if tst.get("kind") != "offpolicy_train_state":
            raise ValueError(f"{a.resume}: not an offpolicy train-state file")
        L.load_full_state(tst["learner"])
        online.load_state_dict(tst["online"])
        steps, next_ckpt, owed = int(tst["steps"]), int(tst["next_ckpt"]), float(tst["owed"])
        last_logged_updates = int(tst["last_logged_updates"])
        rng.bit_generator.state = tst["rng"]
        np.random.set_state(tst["np_global_rng"])
        torch.set_rng_state(tst["torch_rng"])
        probe_obs = tst["probe_obs"]
        t0 -= float(tst["wall_s"])
        log(f"resumed from {a.resume}: steps={steps} updates={L.n_updates} buffer={len(online)} alpha={L.alpha:.4f}")
    obs = venv.reset()
    priv = np.stack([np.asarray(venv.reset_infos[i]["priv_obs"], np.float32) for i in range(a.n_envs)])
    if resuming:
        try:   # env-side RNG streams (episode world / init-noise draws); in-flight episodes are NOT restored
            for i, g in enumerate(tst["env_rngs"]):
                venv.set_attr("np_random", g, indices=i)
        except Exception as e:   # best effort: an env without a settable np_random just reseeds
            log(f"env RNG restore skipped: {e!r}")

    def sample():
        b = mixed_batch(online, demo, a.batch_size, cfg["demo_ratio"], rng)
        demo_frac_acc.append(float(b["is_demo"].float().mean()))
        return b

    def write_row():
        nonlocal probe_obs
        if probe_obs is None and len(online) >= 512:
            probe_obs = online.obs[np.random.default_rng(0).integers(0, len(online), size=512)].copy()
        pr = L.probe(probe_obs) if probe_obs is not None else {"resid_abs_mean": float("nan"), "act_rms_vs_base": float("nan")}
        wr.writerow({"step": steps, "updates": L.n_updates, "actor_updates": L.n_actor_updates,
                     "critic_loss": L.stats["critic_loss"], "q_mean": L.stats["q_mean"],
                     "actor_loss": L.stats["actor_loss"], "alpha": L.alpha, "resid_abs_mean": pr["resid_abs_mean"],
                     "act_rms_vs_base": pr["act_rms_vs_base"],
                     "ibrl_rl_frac": L.ibrl_rl_frac() if a.mode == "ibrl" else float("nan"),
                     "ibrl_rl_frac_target": L.last_ibrl_rl_frac_target if a.mode == "ibrl" else float("nan"),
                     "critic_resets": L.critic_resets, "skipped": L.skipped,
                     "demo_frac": float(np.mean(demo_frac_acc)) if demo_frac_acc else last_demo[0],
                     "noise_level": curriculum.level, "wall_s": round(time.time() - t0, 1)})
        if demo_frac_acc:
            last_demo[0] = float(np.mean(demo_frac_acc))
        demo_frac_acc.clear()
        fh.flush()

    def save(name):
        torch.save(L.checkpoint(meta, steps), out / name)

    def save_state():
        """Full training state, written to a tmp file then renamed: a crash mid-write never corrupts the last good one."""
        try:
            env_rngs = venv.get_attr("np_random")
        except Exception:
            env_rngs = None
        st = {"kind": "offpolicy_train_state", "version": 1, "steps": steps, "next_ckpt": next_ckpt, "owed": owed,
              "last_logged_updates": last_logged_updates, "learner": L.full_state(), "online": online.state_dict(),
              "rng": rng.bit_generator.state, "np_global_rng": np.random.get_state(),
              "torch_rng": torch.get_rng_state(), "probe_obs": probe_obs, "env_rngs": env_rngs,
              "curriculum_level": curriculum.level, "wall_s": time.time() - t0, "meta": meta}
        tmp = out / f".train_state.pt.tmp.{os.getpid()}"
        torch.save(st, tmp)
        os.replace(tmp, state_path)
    next_state = (steps // int(a.state_every) + 1) * int(a.state_every) if a.state_every else None

    while steps < a.total_steps:
        if a.max_wall_s and time.time() - t0 > a.max_wall_s:
            log(f"max wall {a.max_wall_s}s reached at {steps} steps")
            break
        shim.num_timesteps = steps
        curriculum.on_step()
        learning = len(online) >= a.learning_starts
        act = L.act(obs, priv, explore=True)

        def ingest(nobs, rew, done, infos):
            for i in range(a.n_envs):
                info = infos[i]
                term = bool(done[i])
                online.add(obs[i], act[i], rew[i], np.zeros_like(obs[i]) if term else nobs[i], float(term), priv[i],
                           np.asarray(info["priv_obs"], np.float32))
                if term:
                    if "outcome" in info:
                        with ep_path.open("a") as ef:
                            ef.write(json.dumps({"steps": steps, "outcome": info["outcome"], "t_end_s": info.get("t_end_s"),
                                                 "seed": info.get("seed"), "level": (info.get("noise") or {}).get("level", "off"),
                                                 "abs_s": None if not info.get("switch") else abs(info["switch"]["unstable_mode_s"]),
                                                 "guard": (info.get("guard") or {}).get("reason", "")[:60]}) + "\n")
                    priv[i] = np.asarray(venv.reset_infos[i]["priv_obs"], np.float32)
                else:
                    priv[i] = np.asarray(info["priv_obs"], np.float32)

        def learn():
            nonlocal owed, last_logged_updates
            if learning:
                owed += a.utd * a.n_envs
                n = int(owed)
                owed -= n
                L.update(sample, n)
                if L.n_updates - last_logged_updates >= a.log_every:
                    last_logged_updates = L.n_updates
                    write_row()

        if a.overlap:
            venv.step_async(act.reshape(-1, 1))     # the envs simulate while the learner updates
            L.env_steps = steps
            learn()
            nobs, rew, done, infos = venv.step_wait()
            steps += a.n_envs
            ingest(nobs, rew, done, infos)
            obs = nobs
        else:
            nobs, rew, done, infos = venv.step(act.reshape(-1, 1))
            steps += a.n_envs
            ingest(nobs, rew, done, infos)
            obs = nobs
            L.env_steps = steps
            learn()
        if steps >= next_ckpt:
            next_ckpt += int(a.ckpt_every)
            save(f"ckpt_{steps}.pt")
            save("latest.pt")
        if next_state is not None and steps >= next_state:
            next_state = (steps // int(a.state_every) + 1) * int(a.state_every)
            save_state()
    write_row()
    save("final.pt")
    save("latest.pt")
    wall = time.time() - t0
    res = {"total_steps": steps, "wall_s": wall, "env_steps_per_s": steps / wall, "updates": L.n_updates,
           "updates_per_s": L.n_updates / wall, "actor_updates": L.n_actor_updates,
           "critic_resets": L.critic_resets, "skipped_updates": L.skipped, "mode": a.mode, "algo": a.algo,
           "n_envs": a.n_envs}
    (out / "result.json").write_text(json.dumps(res))
    fh.close()
    venv.close()
    log(f"offpolicy done: {json.dumps(res)}")
    return res


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    train(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
