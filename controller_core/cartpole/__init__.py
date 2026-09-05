"""Pure-numpy, simulator-independent cartpole flip-hold high-level laws.

Extracted from
``tools/diagnostics/pendulum_velpump_torque_hold.py::run_velpump_torque_hold``
(the velocity-swingup -> torque-LQR-hold cascade) so the sim->real seam is
explicit: nothing in this package imports MuJoCo. MuJoCo (or a real
UR5e/RTDE sensing pipeline) supplies the per-step scalars/vectors these
classes consume; the design-time steps that PRODUCE some of those constants
(the DE-tuned pump schedule, the LQR gains) still need MuJoCo, but only
once, offline -- see ``tests/mujoco/test_cartpole_extraction.py`` for the
parity proof against the original MuJoCo-coupled script.

Components:

* :class:`~controller_core.cartpole.velocity_pump.VelocityEnergyPump` --
  the energy-shaping swing-up law (desired cart ACCELERATION).
* :class:`~controller_core.cartpole.cartpole_velsource_catch.CartpoleVelSourceCatch`
  -- the reduced 4-state cart-pole LQR catch law (desired cart
  ACCELERATION), for the ``catch_mode="cart_velsource"`` cascade variant.
* :class:`~controller_core.cartpole.flip_hold_supervisor.FlipHoldSupervisor`
  -- the phase state machine (pump -> lqr switch gate), the ``v_des``
  accumulator, and the orientation/Y-Z position hold terms shared by both
  velocity-source branches. Also supports the ``catch_mode="joint_lqr"``
  variant (a direct full-state joint-space LQR emitting joint torque
  instead of a velocity reference).
"""
from __future__ import annotations

from .cartpole_velsource_catch import CartpoleVelSourceCatch
from .flip_hold_supervisor import FlipHoldSupervisor, dpinv, wrap_pi
from .velocity_pump import VelocityEnergyPump

__all__ = [
    "VelocityEnergyPump",
    "CartpoleVelSourceCatch",
    "FlipHoldSupervisor",
    "dpinv",
    "wrap_pi",
]
