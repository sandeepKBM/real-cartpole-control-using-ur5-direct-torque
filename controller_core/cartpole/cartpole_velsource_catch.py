"""Reduced (4-state) cart-pole LQR catch law -- the ``catch_mode ==
"cart_velsource"`` branch of
``tools/diagnostics/pendulum_velpump_torque_hold.py::run_velpump_torque_hold``
(source lines ~330-343).

Emits a desired CART ACCELERATION on the reduced state
``[x - x_ref, xdot, phi_up, thetadot]`` -- the SAME quantity
``VelocityEnergyPump.step`` emits, so a caller (``FlipHoldSupervisor``) can
integrate it into the identical ``v_des`` accumulator the pump was driving,
with no discontinuity at the swing-up/catch handoff. This is what makes the
handoff a pure high-level SOURCE SWITCH rather than a controller swap (see
AGENTS.md 0 / GOAL 1's "LQR CATCH" section and the source module's own
docstring for why that matters -- a direct joint-space LQR catch instead
slams the arm to a posture setpoint, the documented "qd>3.0 handoff spike").

Pure numpy at runtime. The gain ``cart_K`` itself is designed OFFLINE
(continuous-time Riccati against a model linearized about the inverted
equilibrium -- see ``tools/diagnostics/pendulum_lqr_cascade.py``'s
``linearize_cartpole``/``lqr_gain``, which DOES need MuJoCo to measure the
model's cart-pole coupling term). That design step is the sim->real seam:
it runs once, offline, against a faithful model; this class only ever
evaluates the resulting fixed gain at runtime.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CartpoleVelSourceCatch:
    """Holds a fixed 1x4 cart-pole LQR gain and the acceleration clip used
    to realize it as a velocity-source catch."""

    cart_K: np.ndarray
    """LQR gain on ``[x - x_ref, xdot, phi_up, thetadot]``, reshaped to
    (4,) regardless of whether it arrives as (4,) or (1, 4) (both are what
    ``scipy.linalg.solve_continuous_are``-based designs commonly produce)."""
    lqr_a_max: float
    """Clip on the commanded cart acceleration, m/s^2."""

    def __post_init__(self) -> None:
        self.cart_K = np.asarray(self.cart_K, dtype=np.float64).reshape(4)
        self.lqr_a_max = float(self.lqr_a_max)

    def accel(
        self,
        x_cart: float,
        x_ref: float,
        v_cart: float,
        phi_up: float,
        thetadot: float,
    ) -> float:
        """Desired cart acceleration ``clip(-(cart_K @ s_vec), -a_max, a_max)``
        with ``s_vec = [x_cart - x_ref, v_cart, phi_up, thetadot]`` -- matches
        the source's ``a_lqr`` line exactly."""
        s_vec = np.array(
            [x_cart - x_ref, v_cart, phi_up, thetadot], dtype=np.float64
        )
        return float(np.clip(-(self.cart_K @ s_vec), -self.lqr_a_max, self.lqr_a_max))
