"""Unmeasured-disturbance model for ``Goal1SwingupEnv`` (opt-in, default OFF).

EVERY NUMBER IN THIS MODULE IS ASSUMED. No real measurement of any of these events exists in this
repo: not the rate of impulsive pushes on the pendulum, not the size or rate of encoder glitches,
not the frequency or length of controller delay excursions, not the length of arm-state stale
bursts (the measured stale runs in ``simulation/real_arm_noise.py`` are only 1-4 cycles; the bursts
here are deliberately LONGER, 5-20 cycles, as a stress). The ``DEFAULT`` preset is a defensible
guess meant to make a policy robust to events outside the measured noise model, not a model of the
real arm. Do not report results under it as measured-condition results.

Spec (a plain dict, JSON-able; a missing ``*_rate_hz`` key means that event type is OFF)::

    push_rate_hz, push_dthetadot_radps=[lo, hi]        impulse on the hinge, random sign
    enc_spike_rate_hz, enc_spike_rad=[lo, hi]          one-sample offset of the OBSERVED angle
    delay_spike_rate_hz, delay_spike_extra_steps=[lo, hi] (int), delay_spike_ms=[lo, hi]
                                                       extra actuation delay for a burst window
    stale_burst_rate_hz, stale_burst_cycles=[lo, hi] (int)
                                                       frozen arm state for N control cycles
    seed                                               int

Effects (applied by the env, see ``rl_swingup/env.py``):

* push: the hinge DOF velocity is changed by exactly ``dthetadot`` (a velocity impulse applied at the
  start of one control tick, before the sensor read); sign random. Truth really changes.
* encoder spike: the pendulum angle the law / policy / workspace guard SEE for ONE sensor sample is
  offset by ``+-enc_spike_rad``; the plant is untouched (the angle is read from the encoder chain
  output, after latency / quantisation, so the spike does not enter the encoder's velocity
  estimator -- one clean sample).
* delay spike: the adapter's actuation FIFO is lengthened by ``extra_steps`` for ``delay_spike_ms``
  (the held torque is repeated while it grows; on the way back the surplus commands are dropped,
  i.e. the controller catches up). Overlapping bursts take the max extra and the later end.
* stale burst: the arm state (q, qd, TCP pose / velocity, Jacobian) that the cascade, the policy
  and the guards read is frozen at its last fresh value for N control cycles (same fields and
  semantics as the existing stale-read model). The pendulum encoder is a separate sensor and is
  NOT frozen.

Determinism: the events of an episode are drawn up front from independent generators seeded by
``(spec seed, episode seed, event kind)``, so a world replays identically and changing one
rate does not reshuffle the others. Event times are uniform over control ticks 1 .. n_steps-1
and counts are Poisson(rate * duration).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np

KINDS = ("push", "enc", "delay", "stale")
_KIND_INDEX = {k: i for i, k in enumerate(KINDS)}

# ASSUMED (see module docstring). Values chosen as plausible-but-harsh, not measured.
DEFAULT: dict = {
    "push_rate_hz": 0.2,                      # ~1 push per 5 s
    "push_dthetadot_radps": [0.3, 1.5],       # |delta thetadot|, random sign
    "enc_spike_rate_hz": 0.5,
    "enc_spike_rad": [0.02, 0.2],             # one sample, random sign
    "delay_spike_rate_hz": 0.2,
    "delay_spike_extra_steps": [1, 3],        # on top of the world's actuation delay
    "delay_spike_ms": [20.0, 100.0],
    "stale_burst_rate_hz": 0.3,
    "stale_burst_cycles": [5, 20],            # measured real stale runs are 1-4; this is a stress
    "seed": 0,
}
PRESETS = {"default": DEFAULT}
_RATE_KEYS = {"push": "push_rate_hz", "enc": "enc_spike_rate_hz", "delay": "delay_spike_rate_hz",
              "stale": "stale_burst_rate_hz"}
_RANGE_KEYS = ("push_dthetadot_radps", "enc_spike_rad", "delay_spike_extra_steps", "delay_spike_ms",
               "stale_burst_cycles")
_KNOWN = set(DEFAULT)


def resolve_spec(spec) -> Optional[dict]:
    """None | "off" | "default" | JSON string | path to a JSON file | dict -> validated spec dict or None.

    A dict is validated (unknown keys raise); missing rate keys mean that event type is off, missing
    range keys take the ``DEFAULT`` range, missing ``seed`` is 0."""
    if spec is None:
        return None
    if isinstance(spec, str):
        s = spec.strip()
        if s.lower() in ("", "off", "none"):
            return None
        if s.lower() in PRESETS:
            return json.loads(json.dumps(PRESETS[s.lower()]))
        if s.startswith("{"):
            spec = json.loads(s)
        elif Path(s).is_file():
            spec = json.loads(Path(s).read_text())
        else:
            raise ValueError(f"disturbance spec {spec!r}: not off|default|JSON|an existing file")
    if not isinstance(spec, dict):
        raise TypeError("disturbance spec must be a dict")
    unknown = set(spec) - _KNOWN
    if unknown:
        raise ValueError(f"unknown disturbance keys: {sorted(unknown)}")
    out = {k: 0.0 for k in _RATE_KEYS.values()}
    out.update({k: list(DEFAULT[k]) for k in _RANGE_KEYS})
    out["seed"] = 0
    out.update(json.loads(json.dumps(spec)))
    for k in _RATE_KEYS.values():
        if float(out[k]) < 0.0:
            raise ValueError(f"{k} must be >= 0")
    for k in _RANGE_KEYS:
        lo, hi = out[k]
        if not (0 <= lo <= hi):
            raise ValueError(f"{k} must satisfy 0 <= lo <= hi, got {out[k]}")
    return out


class DisturbanceSchedule:
    """The events of ONE episode, drawn up front. ``pop_due(kind, step)`` returns (and marks fired)
    every not-yet-fired event of ``kind`` scheduled at or before control tick ``step``."""

    def __init__(self, spec: dict, episode_seed: int, n_steps: int, dt: float) -> None:
        self.spec = spec
        self.dt = float(dt)
        self.n_steps = int(n_steps)
        duration = self.n_steps * self.dt
        self.events: dict[str, list[dict]] = {}
        for kind in KINDS:
            rng = np.random.default_rng([int(spec.get("seed", 0)), int(episode_seed), _KIND_INDEX[kind]])
            n = int(rng.poisson(float(spec[_RATE_KEYS[kind]]) * duration)) if self.n_steps > 1 else 0
            steps = np.sort(rng.integers(1, max(self.n_steps, 2), size=n))
            evs = []
            for st in steps:
                e = {"step": int(st)}
                sign = 1.0 if rng.random() < 0.5 else -1.0
                if kind == "push":
                    lo, hi = spec["push_dthetadot_radps"]
                    e["dthetadot"] = float(sign * rng.uniform(lo, hi))
                elif kind == "enc":
                    lo, hi = spec["enc_spike_rad"]
                    e["offset"] = float(sign * rng.uniform(lo, hi))
                elif kind == "delay":
                    lo, hi = spec["delay_spike_extra_steps"]
                    e["extra_steps"] = int(rng.integers(int(lo), int(hi) + 1))
                    lo, hi = spec["delay_spike_ms"]
                    e["duration_steps"] = max(1, int(round(rng.uniform(lo, hi) * 1e-3 / self.dt)))
                else:
                    lo, hi = spec["stale_burst_cycles"]
                    e["cycles"] = int(rng.integers(int(lo), int(hi) + 1))
                evs.append(e)
            self.events[kind] = evs
        self._next = {k: 0 for k in KINDS}

    def pop_due(self, kind: str, step: int) -> list[dict]:
        evs, i = self.events[kind], self._next[kind]
        out = []
        while i < len(evs) and evs[i]["step"] <= step:
            out.append(evs[i])
            i += 1
        self._next[kind] = i
        return out

    def drawn(self) -> dict:
        return {k: len(v) for k, v in self.events.items()}

    def fired(self) -> dict:
        return dict(self._next)

    def summary(self) -> dict:
        return {"drawn": self.drawn(), "fired": self.fired()}


def disturbance_for_stage(spec, stage: str, stages) -> Optional[dict]:
    """The curriculum rule: ``spec`` (resolved) is active only in curriculum stages listed in ``stages``."""
    spec = resolve_spec(spec)
    return spec if (spec is not None and stage in tuple(stages)) else None
