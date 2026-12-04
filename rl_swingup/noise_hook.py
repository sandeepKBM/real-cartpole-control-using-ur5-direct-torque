"""Pass-through noise hook for ``Goal1SwingupEnv`` (stage 2 plugs the real-arm noise model in here).

The env accepts ``noise=None`` (default: everything below is a no-op, the rollout is bit-identical
to the clean harness) or any object that implements ANY SUBSET of the methods of ``NoiseHook``.
A missing method is a pass-through, so ``simulation/real_arm_noise.py`` (written by another agent,
API not known when this was written) only has to grow the methods it needs, or be wrapped by a
~10-line adapter subclassing ``NoiseHook``. The env calls, per episode / tick:

``world_overrides(rng, world) -> dict``   once per reset, BEFORE the world is built. May return
                                          overrides of the world dict (``delay``, ``latency_ms``,
                                          ``fs``, ``rod_scale``, ``ff``) -- e.g. per-episode
                                          actuation delay / encoder latency / friction draws.
``reset(rng) -> None``                    once per reset; ``rng`` is a ``np.random.Generator``
                                          seeded from the episode seed (determinism).
``observe(t, theta, thetadot) -> (theta, thetadot)``   on the encoder output the law and the
                                          policy SEE, every control tick (500 Hz).
``observe_cart(t, x, v) -> (x, v)``       on the TCP x / v the cascade sees, every tick.
``perturb_command(t, u) -> u``            on the cart-acceleration command (after the policy /
                                          law, before reference integration), swing-up only.
``perturb_torque(t, tau) -> tau``         on the joint torque handed to MuJoCo (6,), every tick.

Wiring is checked by ``tests/unit/test_rl_swingup_env_wiring.py`` (the noise object is called and
its effect is visible in the observation).
"""
from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np

HOOK_METHODS = ("world_overrides", "reset", "observe", "observe_cart", "perturb_command",
                "perturb_torque")


class NoiseHook:
    """Base class: every method is the identity. Subclass and override what you need."""

    def world_overrides(self, rng: np.random.Generator, world: dict) -> dict:
        return {}

    def reset(self, rng: np.random.Generator) -> None:
        return None

    def observe(self, t: float, theta: float, thetadot: float) -> tuple[float, float]:
        return theta, thetadot

    def observe_cart(self, t: float, x: float, v: float) -> tuple[float, float]:
        return x, v

    def perturb_command(self, t: float, u: float) -> float:
        return u

    def perturb_torque(self, t: float, tau):
        return tau


def resolve_noise(noise: Any) -> Optional[Any]:
    """``None`` -> ``None``; a class or zero-arg factory (callable with none of the hook methods)
    is called; anything else is used as is."""
    if noise is None:
        return None
    if isinstance(noise, type):
        return noise()
    if callable(noise) and not any(hasattr(noise, m) for m in HOOK_METHODS):
        return noise()
    return noise


def call_hook(noise: Optional[Any], name: str, default, *args):
    """Call ``noise.<name>(*args)`` if present, else return ``default``."""
    if noise is None:
        return default
    fn: Optional[Callable] = getattr(noise, name, None)
    if fn is None:
        return default
    return fn(*args)


#: Curriculum levels stage 2 steps through (off -> realistic -> worst). The mapping from a level
#: to concrete noise parameters belongs to the noise module; this is only the vocabulary.
NOISE_LEVELS = ("off", "realistic", "worst")
