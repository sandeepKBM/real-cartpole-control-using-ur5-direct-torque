"""Delay-compensating state predictor for the Goal 1 pendulum (numpy only).

The encoder chain delivers (theta, thetadot) that are ``tau`` seconds old (serial
latency + 1 kHz sample hold + estimator lag). The energy-shaping law is a phase
law (``a ~ -thetadot*cos(phi)*(E_top-E)``); acting on a stale state advances the
drive out of phase with the pole and lets the arm's orientation error build up.
This module rolls the measured state forward by ``tau`` with the nonlinear
pendulum model driven by the cart accelerations the controller itself commanded
over that interval, to estimate the state NOW.

Model (``phi = theta - hanging_angle``, 0 = hanging, +-pi = inverted)::

    I * thetaddot = -mgr*sin(phi) + c_cart*a_cart*cos(phi)
                    - b*thetadot - coulomb*tanh(thetadot/deadband)

``c_cart`` is the hinge generalised force per unit pivot acceleration at the
hanging equilibrium, ``Q/a``. It is a property of (pose, asset, drive axis), so
it is MEASURED, not derived from ``mgr/g``: for the Goal 1 rig (``ARM_Q0`` with
``wrist_2=-90 deg``, ``pendulum_attachment_realrod.xml``, world-X drive)
``tools.diagnostics.pendulum_swingup_energy_shaping.measure_pivot_coupling``
gives ``c_cart = -0.0019932 N m / (m/s^2)``. That is 0.70 of the planar value
``-mgr/g = -0.002841`` because world X is not in the rod's swing plane. Its
angular dependence was also measured over 13 hinge angles: a pure ``cos(phi)``
(sin coefficient 6e-6, fit residual 3e-18). Sign check against the law: with
``c_cart < 0`` the term ``a = -k_e*thetadot*cos(phi)*(E_top-E)`` gives
``Edot = thetadot*c_cart*a*cos(phi) >= 0`` i.e. it PUMPS, which is how the
validated swing-up behaves; a positive ``c_cart`` would make that law a damper.

Accel history convention: ``record_accel(t_k, a_k)`` is the acceleration commanded
at control tick ``t_k``; it is held (zero-order) over ``[t_k, t_{k+1})`` and the
newest entry is held up to ``t_now``.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Deque, Tuple

MAX_SUBSTEP_S = 5e-4


class PendulumDelayPredictor:
    def __init__(self, *, hanging_angle: float, i_pivot: float, mgr: float,
                 c_cart: float, b_visc: float = 0.0, coulomb: float = 0.0,
                 coulomb_deadband: float = 0.05, max_substep_s: float = MAX_SUBSTEP_S,
                 history_s: float = 0.1) -> None:
        if i_pivot <= 0.0:
            raise ValueError("i_pivot must be > 0")
        self.hanging_angle = float(hanging_angle)
        self.i_pivot = float(i_pivot)
        self.mgr = float(mgr)
        self.c_cart = float(c_cart)
        self.b_visc = float(b_visc)
        self.coulomb = float(coulomb)
        self.coulomb_deadband = float(coulomb_deadband)
        self.max_substep_s = float(max_substep_s)
        self.history_s = float(history_s)
        self._hist: Deque[Tuple[float, float]] = deque()

    # ------------------------------------------------------------------ history
    def reset(self) -> None:
        self._hist.clear()

    def record_accel(self, t_s: float, a_cmd: float) -> None:
        if self._hist and t_s <= self._hist[-1][0]:
            self._hist[-1] = (float(t_s), float(a_cmd))
            return
        self._hist.append((float(t_s), float(a_cmd)))
        while len(self._hist) > 2 and self._hist[1][0] < t_s - self.history_s:
            self._hist.popleft()

    def accel_at(self, t_s: float) -> float:
        """Zero-order-hold commanded accel at time ``t_s`` (0 before history)."""
        a = 0.0
        for tk, ak in self._hist:
            if tk <= t_s + 1e-12:
                a = ak
            else:
                break
        return a

    # ----------------------------------------------------------------- dynamics
    def _f(self, a_cart: float, th: float, thd: float) -> Tuple[float, float]:
        phi = th - self.hanging_angle
        tq = (-self.mgr * math.sin(phi)
              + self.c_cart * a_cart * math.cos(phi)
              - self.b_visc * thd)
        if self.coulomb != 0.0:
            tq -= self.coulomb * math.tanh(thd / self.coulomb_deadband)
        return thd, tq / self.i_pivot

    def _rk4(self, a_cart: float, th: float, thd: float, h: float) -> Tuple[float, float]:
        k1 = self._f(a_cart, th, thd)
        k2 = self._f(a_cart, th + 0.5 * h * k1[0], thd + 0.5 * h * k1[1])
        k3 = self._f(a_cart, th + 0.5 * h * k2[0], thd + 0.5 * h * k2[1])
        k4 = self._f(a_cart, th + h * k3[0], thd + h * k3[1])
        return (th + h * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]) / 6.0,
                thd + h * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]) / 6.0)

    def predict(self, t_now: float, theta: float, thetadot: float,
                tau_s: float) -> Tuple[float, float]:
        """Roll (theta, thetadot) measured at ``t_now - tau_s`` forward to ``t_now``.

        The integration is split at every accel-history breakpoint so each RK4 step sees
        a constant (zero-order-hold) cart acceleration; sub-steps are <= ``max_substep_s``.
        """
        tau = float(tau_s)
        if tau <= 0.0:
            return float(theta), float(thetadot)
        t0 = float(t_now) - tau
        edges = [t0] + [tk for tk, _ in self._hist if t0 + 1e-12 < tk < t_now - 1e-12] + [float(t_now)]
        th, thd = float(theta), float(thetadot)
        for ta, tb in zip(edges[:-1], edges[1:]):
            seg = tb - ta
            if seg <= 0.0:
                continue
            a_cart = self.accel_at(ta)
            n = max(1, int(math.ceil(seg / self.max_substep_s - 1e-9)))
            h = seg / n
            for _ in range(n):
                th, thd = self._rk4(a_cart, th, thd, h)
        return th, thd
