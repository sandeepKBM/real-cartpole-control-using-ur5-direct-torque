"""Small MLP policy shared by stage 1 (torch BC) and stage 2 (SB3 PPO), plus a numpy runtime.

Architecture = exactly SB3's ``MlpPolicy`` actor with ``net_arch=dict(pi=hidden)`` and Tanh:
``Linear-Tanh-...-Linear(1)``; layer ``i`` of ``net`` maps onto ``policy.mlp_extractor.policy_net``
(hidden layers) and ``policy.action_net`` (last layer), so a stage-1 checkpoint initialises PPO
verbatim (``load_into_sb3``). The deterministic action is ``clip(mean, -1, 1)``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

DEFAULT_HIDDEN = (128, 128)


def build_net(obs_dim: int, hidden: Sequence[int] = DEFAULT_HIDDEN):
    import torch.nn as nn
    layers, d = [], int(obs_dim)
    for h in hidden:
        layers += [nn.Linear(d, int(h)), nn.Tanh()]
        d = int(h)
    layers.append(nn.Linear(d, 1))
    return nn.Sequential(*layers)


def save_policy(path, net, *, obs_dim: int, hidden: Sequence[int], meta: dict | None = None) -> None:
    import torch
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    torch.save({"obs_dim": int(obs_dim), "hidden": [int(h) for h in hidden],
                "state_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                "meta": dict(meta or {})}, tmp)
    tmp.replace(path)


def load_policy(path):
    """-> (torch net, ckpt dict)."""
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = build_net(ck["obs_dim"], ck["hidden"])
    net.load_state_dict(ck["state_dict"])
    net.eval()
    return net, ck


class NumpyPolicy:
    """Torch-free forward pass (used inside rollout workers)."""

    def __init__(self, weights: list[tuple[np.ndarray, np.ndarray]]):
        self.w = [(np.asarray(W, np.float64), np.asarray(b, np.float64)) for W, b in weights]

    @classmethod
    def from_net(cls, net) -> "NumpyPolicy":
        import torch.nn as nn
        return cls([(m.weight.detach().cpu().numpy(), m.bias.detach().cpu().numpy())
                    for m in net if isinstance(m, nn.Linear)])

    @classmethod
    def from_checkpoint(cls, path) -> "NumpyPolicy":
        net, _ = load_policy(path)
        return cls.from_net(net)

    def mean(self, obs) -> float:
        x = np.asarray(obs, np.float64).reshape(-1)
        for i, (W, b) in enumerate(self.w):
            x = W @ x + b
            if i < len(self.w) - 1:
                x = np.tanh(x)
        return float(x[0])

    def act(self, obs) -> float:
        return float(np.clip(self.mean(obs), -1.0, 1.0))

    def weights(self) -> list:
        return [(W.copy(), b.copy()) for W, b in self.w]


def load_into_sb3(model, ckpt_path, *, log_std_init: float = -2.3) -> None:
    """Copy a stage-1 checkpoint into an SB3 PPO ``MlpPolicy`` actor (mean network) and set the
    initial exploration std (default exp(-2.3) ~ 0.1 of the action range)."""
    import torch
    net, ck = load_policy(ckpt_path)
    pol = model.policy
    lin = [m for m in net if isinstance(m, torch.nn.Linear)]
    p_lin = [m for m in pol.mlp_extractor.policy_net if isinstance(m, torch.nn.Linear)]
    if len(p_lin) != len(lin) - 1 or any(a.weight.shape != b.weight.shape for a, b in zip(p_lin, lin)):
        raise ValueError("SB3 actor architecture does not match the stage-1 checkpoint "
                         f"(hidden={ck['hidden']}); build PPO with net_arch=dict(pi={ck['hidden']}, vf=...)")
    with torch.no_grad():
        for a, b in zip(p_lin, lin[:-1]):
            a.weight.copy_(b.weight)
            a.bias.copy_(b.bias)
        pol.action_net.weight.copy_(lin[-1].weight)
        pol.action_net.bias.copy_(lin[-1].bias)
        pol.log_std.fill_(float(log_std_init))
