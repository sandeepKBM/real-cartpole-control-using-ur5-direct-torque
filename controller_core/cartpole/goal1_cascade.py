"""Goal 1 high-level cascade law as a pure-numpy, per-tick class.

Extracted from ``tools/diagnostics/pendulum_flip_catch_hold.py::run_flip_catch_hold``
with the SAME arithmetic order so that the MuJoCo parity test
(``tests/mujoco/test_goal1_cascade_parity.py``) can demand bit-identical results.
The class emits a desired CART ACCELERATION plus the integrated reference
(``target_x``, ``target_x_vel``) the low-level OSC tracks; it never sees joints.

Modes
-----
``flip_hold``  swing-up (cosine seed kick, then energy shaping + recentering) ->
               switch on ``|phi_up| <= phi_switch_max and |s| <= s_switch`` (tested
               BEFORE computing ``u`` in the same step) -> LQR hold. Targets are
               carried across the switch, never re-zeroed.
``catch_only`` hold the cart at ``x0`` (target vel/accel 0) until the same switch
               test passes, then the identical LQR branch (hand-placed pendulum).
``damp``       remove energy from a hanging swing; never switches.

Damp derivation. With cart acceleration ``a`` the pivot pseudo-force gives
``Edot = -M*r*a*thetadot*cos(phi_sw)``. Choosing
``a = +k_damp*thetadot*cos(phi_sw)`` yields
``Edot = -M*r*k_damp*(thetadot*cos(phi_sw))**2 <= 0`` -- energy can only be removed
(the energy-shaping swing-up law has the opposite sign, ``a = -k_e*...``). A
recentering leash ``-k_pos*(target_x-x0) - k_vel*target_x_vel`` keeps the cart
near ``x0``; the sum is clipped to ``+-a_max`` and integrated v then x.

Frames/signs: ``phi_sw = wrap(theta - hanging_angle)``, ``phi_up = wrap(theta -
inverted_angle)``, ``s = thetadot + omega*phi_up`` (unstable mode).
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from .flip_hold_supervisor import wrap_pi
from .real_contracts import CascadeOutput

MODES = ("flip_hold", "catch_only", "damp")


class Goal1Cascade:
    def __init__(
        self,
        *,
        hanging_angle: float,
        inverted_angle: float,
        omega: float,
        i_pivot: float,
        mgr: float,
        e_top: float,
        swingup: dict,
        K,
        lqr_a_max: float,
        v_max: float,
        s_switch: float = 1.2,
        phi_switch_max_rad: float = 0.45,
        dt: float = 1.0 / 500.0,
        mode: str = "flip_hold",
        damp: Optional[dict] = None,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if mode == "damp" and damp is None:
            raise ValueError("mode='damp' requires a damp dict")
        self.hanging_angle = float(hanging_angle)
        self.inverted_angle = float(inverted_angle)
        self.omega = float(omega)
        self.i_pivot = float(i_pivot)
        self.mgr = float(mgr)
        self.e_top = float(e_top)
        self.k_e = float(swingup["k_e"])
        self.a_max = float(swingup["a_max"])
        self.k_pos = float(swingup["k_pos"])
        self.k_vel = float(swingup["k_vel"])
        self.kick_amplitude_m = float(swingup["kick_amplitude_m"])
        self.kick_duration_s = float(swingup["kick_duration_s"])
        self.K = np.asarray(K, dtype=np.float64).reshape(1, 4)
        self.lqr_a_max = float(lqr_a_max)
        self.v_max = float(v_max)
        self.s_switch = float(s_switch)
        self.phi_switch_max_rad = float(phi_switch_max_rad)
        self.dt = float(dt)
        self.mode = mode
        self.damp = None if damp is None else {k: float(v) for k, v in damp.items()}
        self.x0 = 0.0
        self.target_x = 0.0
        self.target_x_vel = 0.0
        self.phase = "damp" if mode == "damp" else ("swingup" if mode == "flip_hold" else "wait_catch")

    def reset(self, x0: float) -> None:
        self.x0 = float(x0)
        self.target_x = float(x0)
        self.target_x_vel = 0.0
        self.phase = "damp" if self.mode == "damp" else (
            "swingup" if self.mode == "flip_hold" else "wait_catch")

    def step(self, *, t: float, theta: float, thetadot: float, x_cart: float,
             v_cart: float) -> CascadeOutput:
        theta = float(theta)
        thetadot = float(thetadot)
        phi_sw = wrap_pi(theta - self.hanging_angle)
        phi_up = wrap_pi(theta - self.inverted_angle)
        s_unstable = thetadot + self.omega * phi_up
        switched = False
        dt = self.dt
        x0 = self.x0

        if self.phase in ("swingup", "wait_catch"):
            if abs(phi_up) <= self.phi_switch_max_rad and abs(s_unstable) <= self.s_switch:
                self.phase = "lqr"
                switched = True

        energy = 0.5 * self.i_pivot * thetadot * thetadot + self.mgr * (1.0 - np.cos(phi_sw))

        if self.phase == "swingup":
            if t < self.kick_duration_s and self.kick_duration_s > 1e-9:
                omega_kick = 2.0 * np.pi / self.kick_duration_s
                self.target_x = x0 + 0.5 * self.kick_amplitude_m * (1.0 - np.cos(omega_kick * t))
                self.target_x_vel = 0.5 * self.kick_amplitude_m * omega_kick * np.sin(omega_kick * t)
                u = float(0.5 * self.kick_amplitude_m * omega_kick * omega_kick * np.cos(omega_kick * t))
            else:
                a_energy = -self.k_e * thetadot * np.cos(phi_sw) * (self.e_top - energy)
                a_recenter = -self.k_pos * (self.target_x - x0) - self.k_vel * self.target_x_vel
                u = float(np.clip(a_energy + a_recenter, -self.a_max, self.a_max))
                self.target_x_vel += u * dt
                self.target_x += self.target_x_vel * dt
        elif self.phase == "wait_catch":
            self.target_x = x0
            self.target_x_vel = 0.0
            u = 0.0
        elif self.phase == "damp":
            d = self.damp
            a_damp = d["k_damp"] * thetadot * np.cos(phi_sw)
            a_recenter = -d["k_pos"] * (self.target_x - x0) - d["k_vel"] * self.target_x_vel
            u = float(np.clip(a_damp + a_recenter, -d["a_max"], d["a_max"]))
            self.target_x_vel += u * dt
            self.target_x += self.target_x_vel * dt
        else:  # lqr
            s_vec = np.array([float(x_cart) - x0, float(v_cart), phi_up, thetadot],
                             dtype=np.float64)
            u = float(np.clip(-(self.K @ s_vec)[0], -self.lqr_a_max, self.lqr_a_max))
            self.target_x_vel = float(np.clip(self.target_x_vel + u * dt, -self.v_max, self.v_max))
            self.target_x = self.target_x + self.target_x_vel * dt

        return CascadeOutput(
            phase=self.phase,
            target_x=float(self.target_x),
            target_x_vel=float(self.target_x_vel),
            target_x_accel=float(u),
            s=float(s_unstable),
            phi_up=float(phi_up),
            phi_sw=float(phi_sw),
            energy_j=float(energy),
            switched=switched,
        )
