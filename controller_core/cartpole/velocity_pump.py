"""Astrom-Furuta energy-shaping velocity-source swing-up pump.

Pure-numpy extraction of the PUMP branch (``phase == "pump"``) of
``tools/diagnostics/pendulum_velpump_torque_hold.py::run_velpump_torque_hold``
(source lines ~299-313 as of the 2026-08-2x velpump-torque-hold script). See
that module's docstring, and AGENTS.md 0's "Swing-up method: energy shaping"
section, for the Lyapunov derivation of the energy term this class carries
forward verbatim.

This module imports only numpy. MuJoCo (or real UR5e/RTDE sensing) supplies
the per-step scalars this class consumes (``theta``, ``thetadot``,
``phi_sw``, the along-drive cart position, and the running velocity
reference) -- extraction proves this law never actually needed MuJoCo, only
those numbers.

ARCHITECTURE NOTE (see AGENTS.md's "SINGULAR POSES NEED A JOINT-TORQUE MODE"
and the source module's own docstring): this law emits a desired CART
ACCELERATION, integrated ONCE (by the caller, e.g. FlipHoldSupervisor) into
a desired CART VELOCITY -- a velocity REFERENCE, not a position reference.
The velocity->torque realization (a proportional-velocity joint-space servo)
is deliberately NOT part of this class; see FlipHoldSupervisor's docstring
for why.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class VelocityEnergyPump:
    """Stateless (w.r.t. ``v_des``) energy-shaping swing-up law.

    ``v_des`` is NOT stored on this object -- it is threaded through
    ``step()`` as an explicit input/output, exactly like the source's local
    ``v_des`` variable, so ownership of the accumulator stays with whichever
    caller (FlipHoldSupervisor here, a future RT node, or a test harness)
    is running the control loop. This mirrors the repo's existing pattern of
    externally-supplied state for cross-cutting quantities (e.g.
    ``x_axis_cartesian_impedance``'s externally-supplied ``gravity_torque``).

    Fields split into two groups:

    * The 12 DE-tuned schedule numbers (``a_slow`` ... ``a_seed``) -- see
      ``tools/diagnostics/pendulum_velpump_best_params_safe.json`` for the
      validated defaults this repo actually runs with. These are a property
      of the (pose, asset, drive-axis) triple the DE search was run against,
      not universal constants -- do not carry them to a different
      configuration without re-deriving (AGENTS.md 7, "a gain belongs to the
      case it was derived for").
    * Physical/plant constants (``i_pivot`` ... ``dt``), measured once at
      DESIGN TIME off the compiled MuJoCo model (see
      ``tools/diagnostics/pendulum_swingup_energy_shaping.py``'s
      ``derive_pendulum_constants``/``measure_pivot_coupling``) and then
      carried into this pure-numpy runtime object as plain floats. That
      design-time measurement step is the sim->real seam: it needs MuJoCo
      (or an equally faithful model) once, offline; this class needs nothing
      at runtime but the numbers it already has.
    """

    # -- DE-tuned schedule (12 numbers) --
    a_slow: float
    a_sharp: float
    e_center: float
    e_width: float
    db_slow: float
    db_sharp: float
    e_target: float
    e_ramp: float
    k_pos: float
    k_vel: float
    t_seed: float
    a_seed: float

    # -- physical/plant constants, measured once at design time --
    i_pivot: float
    """Pendulum moment of inertia about the pivot, kg*m^2."""
    mgr: float
    """M*g*r_effective -- amplitude of the sinusoidal hinge gravity torque, N*m."""
    e_top: float
    """Potential energy at the inverted equilibrium relative to hanging,
    ``2*mgr``, J."""
    omega: float
    """Natural frequency of the linearized pendulum about its unstable
    (inverted) equilibrium, rad/s."""
    sgn: float
    """``sign(coupling_c0)``: sign of hinge-generalized-force-per-unit-cart-
    acceleration at this exact (pose, asset, drive-axis) triple. NOT assumed
    +-1 -- must be measured per configuration via
    ``pendulum_swingup_energy_shaping.measure_pivot_coupling`` (see that
    function's docstring: this sign has been observed to flip between
    configurations that otherwise look similar)."""
    a_max: float
    """Cart acceleration clip, m/s^2."""
    v_max: float
    """Cart velocity clip, m/s."""
    dt: float
    """Control period, s (the reciprocal of the source's ``RATE_HZ``)."""

    def step(
        self,
        theta: float,
        thetadot: float,
        phi_sw: float,
        x_along_drive: float,
        x0: float,
        v_des: float,
        t: float,
    ) -> tuple[float, float]:
        """One pump control step.

        ``theta`` is accepted for interface symmetry with the other
        high-level laws in this package (e.g. a catch law that needs
        phi-from-INVERTED) but is NOT used by this law -- only ``phi_sw``
        (phase from HANGING) and ``thetadot`` drive the energy term, exactly
        as in the source (which never reads ``theta`` directly inside the
        pump branch either, only the already-wrapped ``phi_sw``).

        Returns ``(a_cmd, v_des_next)``: the commanded cart acceleration
        (already clipped to ``+-a_max``) and the updated velocity reference
        (integrated one step and clipped to ``+-v_max``) -- the caller is
        responsible for storing ``v_des_next`` and passing it back in on the
        next call.
        """
        del theta  # unused, see docstring
        e = 0.5 * self.i_pivot * thetadot * thetadot + self.mgr * (1.0 - np.cos(phi_sw))
        e_frac = e / self.e_top
        if t < self.t_seed:
            a_cmd = self.a_seed * self.sgn
        else:
            blend = 0.5 * (1.0 + np.tanh((e_frac - self.e_center) / max(self.e_width, 1e-6)))
            amp = (self.a_slow + (self.a_sharp - self.a_slow) * blend) * float(
                np.clip((self.e_target - e_frac) / max(self.e_ramp, 1e-9), 0.0, 1.0)
            )
            db = self.db_slow + (self.db_sharp - self.db_slow) * blend
            a_cmd = (
                amp
                * np.tanh(
                    (self.sgn * np.cos(phi_sw) * thetadot / max(self.omega, 1e-9))
                    / max(db, 1e-9)
                )
                - self.k_pos * (x_along_drive - x0)
                - self.k_vel * v_des
            )
        a_cmd = float(np.clip(a_cmd, -self.a_max, self.a_max))
        v_des_next = float(np.clip(v_des + a_cmd * self.dt, -self.v_max, self.v_max))
        return a_cmd, v_des_next
