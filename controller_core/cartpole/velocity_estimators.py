"""Causal velocity estimation from quantized encoder counts (pure numpy).

Raw 1-step finite difference of a 14-bit encoder at 1 kHz is 0.383 rad/s per
count -- a third of the |s| <= 1.2 capture band. ``CausalLSSlope`` fits a
least-squares polynomial to the last ``n`` (time, count) pairs, using the
samples' OWN timestamps (Arduino clock, so dropped lines and jitter do not
bias the slope), and returns the derivative evaluated at the NEWEST sample:

* ``order=1``: straight-line slope. Its value belongs to the window centre,
  so it lags by ~(n-1)/2 sample periods (3.5 ms at n=8, 1 kHz).
* ``order=2``: quadratic fit, derivative at the newest sample. Removes the
  centre lag for constant acceleration at the cost of more noise.

Counts must be UNWRAPPED (continuous across the 0/16383 seam).
"""
from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np


class CausalLSSlope:
    def __init__(self, n: int = 8, order: int = 1) -> None:
        if order not in (1, 2):
            raise ValueError("order must be 1 or 2")
        if n < order + 2:
            raise ValueError(f"n must be >= {order + 2} for order={order}")
        self.n = int(n)
        self.order = int(order)
        self._t: deque[float] = deque(maxlen=self.n)
        self._c: deque[float] = deque(maxlen=self.n)

    def reset(self) -> None:
        self._t.clear()
        self._c.clear()

    def update(self, t_s: float, counts: float) -> Optional[float]:
        """Add one sample; return d(counts)/dt at the newest sample, or None
        until the window is full.

        * Same sample handed twice by a faster consumer (same t AND same counts):
          no-op, returns the current rate.
        * A NEW sample whose time does not advance (Arduino reset, stuck clock):
          the window is no longer a valid time series -> ``reset()`` and return
          None. Never return the stale rate: that froze thetadot after a reset.
        """
        if self._t and t_s <= self._t[-1]:
            if t_s == self._t[-1] and float(counts) == self._c[-1]:
                return self.rate()
            self.reset()
            return None
        self._t.append(float(t_s))
        self._c.append(float(counts))
        return self.rate()

    def rate(self) -> Optional[float]:
        if len(self._t) < self.n:
            return None
        t = np.asarray(self._t)
        tau = t - t[-1]  # newest sample at tau = 0
        c = np.asarray(self._c) - self._c[-1]
        if self.order == 1:
            tm = tau.mean()
            den = float(np.sum((tau - tm) ** 2))
            if den <= 0.0:
                return None
            return float(np.sum((tau - tm) * (c - c.mean())) / den)
        A = np.stack([np.ones_like(tau), tau, tau * tau], axis=1)
        coef, *_ = np.linalg.lstsq(A, c, rcond=None)
        return float(coef[1])  # derivative at tau = 0
