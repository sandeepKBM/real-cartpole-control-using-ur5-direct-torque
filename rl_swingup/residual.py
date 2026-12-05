"""Residual action composition, the frozen stage-1 base, and the RL actor network.

Composition (everything in ENV action units, the desired cart acceleration / action_scale in [-1, 1])::

    a = clip(base(obs) + r_max * u, -1, 1)          u = tanh(residual(obs)) in [-1, 1]

``base`` is the frozen stage-1 policy (``FrozenBase``: ``clip(net(obs), -1, 1)``, exactly
``policy.NumpyPolicy.act`` / the SB3 deterministic action). The residual actor's mean head is
zero-initialised (``ActorNet.zero_init_mean``) so ``u == 0`` and step 0 reproduces stage 1 exactly.
Torch only; the numpy float64 composition used by the evaluator is ``compose_np``.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

LOG_STD_MIN, LOG_STD_MAX = -5.0, 1.0


class FrozenBase(nn.Module):
    """The stage-1 policy as a frozen action proposer: ``forward(obs) = clip(net(obs), -1, 1)``."""

    def __init__(self, ckpt: dict):
        super().__init__()
        from rl_swingup.policy import build_net
        self.ckpt = {"obs_dim": int(ckpt["obs_dim"]), "hidden": [int(h) for h in ckpt["hidden"]],
                     "state_dict": {k: v.detach().cpu().clone() for k, v in ckpt["state_dict"].items()},
                     "meta": dict(ckpt.get("meta") or {})}
        self.net = build_net(self.ckpt["obs_dim"], self.ckpt["hidden"])
        self.net.load_state_dict(self.ckpt["state_dict"])
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.net.eval()

    @classmethod
    def from_path(cls, path) -> "FrozenBase":
        return cls(torch.load(path, map_location="cpu", weights_only=False))

    def train(self, mode: bool = True):   # always eval: it is a fixed function
        return super().train(False)

    @torch.no_grad()
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.net(obs), -1.0, 1.0)

    def numpy_policy(self):
        from rl_swingup.policy import NumpyPolicy
        return NumpyPolicy.from_net(self.net)


def compose(base_a: torch.Tensor, u: torch.Tensor, r_max: float) -> torch.Tensor:
    """clip(base + r_max * u, -1, 1); ``u`` is already the squashed residual in [-1, 1]."""
    return torch.clamp(base_a + float(r_max) * u, -1.0, 1.0)


def compose_np(base_a: float, mean_raw: float, r_max: float) -> float:
    """float64 version used at evaluation: clip(base + r_max * tanh(residual)). With ``mean_raw == 0``
    the result is bit-identical to ``clip(base)``, i.e. to stage 1."""
    return float(np.clip(base_a + float(r_max) * np.tanh(mean_raw), -1.0, 1.0))


class ActorNet(nn.Module):
    """obs -> tanh-Gaussian over one action dim. ``mean`` head is the PRE-tanh mean.

    The same net is the residual actor (output = u), the RLPD SAC actor and the IBRL/TD3 actor
    (TD3 uses only the deterministic ``tanh(mean)``)."""

    def __init__(self, obs_dim: int, hidden: Sequence[int] = (256, 256), log_std_init: float = -1.5):
        super().__init__()
        layers, d = [], int(obs_dim)
        for h in hidden:
            layers += [nn.Linear(d, int(h)), nn.ReLU()]
            d = int(h)
        self.trunk = nn.Sequential(*layers)
        self.mean = nn.Linear(d, 1)
        self.log_std = nn.Linear(d, 1)
        self.obs_dim, self.hidden = int(obs_dim), [int(h) for h in hidden]
        with torch.no_grad():
            self.log_std.weight.zero_()
            self.log_std.bias.fill_(float(log_std_init))

    def zero_init_mean(self) -> None:
        with torch.no_grad():
            self.mean.weight.zero_()
            self.mean.bias.zero_()

    def mean_raw(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mean(self.trunk(obs))

    def deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.mean_raw(obs))

    def sample(self, obs: torch.Tensor):
        """-> (u in (-1, 1), log pi(u|obs)) with the tanh change of variables; shapes (B, 1), (B,)."""
        h = self.trunk(obs)
        mu = self.mean(h)
        ls = torch.clamp(self.log_std(h), LOG_STD_MIN, LOG_STD_MAX)
        std = ls.exp()
        z = mu + std * torch.randn_like(mu)
        u = torch.tanh(z)
        logp = (-0.5 * ((z - mu) / std) ** 2 - ls - 0.5 * np.log(2.0 * np.pi)).sum(-1)
        logp = logp - (2.0 * (np.log(2.0) - z - nn.functional.softplus(-2.0 * z))).sum(-1)
        return u, logp
