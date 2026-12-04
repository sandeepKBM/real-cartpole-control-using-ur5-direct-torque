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

Delay predictor (optional, additive)
------------------------------------
``predictor`` is the params bundle's ``predictor`` block (schema:
``delay_predictor_config_from_block``). Absent, ``None`` or ``enabled: false`` -> the
class is bit-identical to the predictor-free law (no extra arithmetic touches
theta/thetadot/u). Enabled -> every ``step`` first rolls the measured
(theta, thetadot) forward by the latency with
``controller_core.cartpole.state_predictor.PendulumDelayPredictor``, the law runs on the
prediction, and after ``u`` is computed it is recorded as the command of tick ``t``.

Accel-history alignment (identical to ``tools/diagnostics/pendulum_goal1_cascade_sim.py``,
which calls ``pred.predict(t, theta_seen, thetadot_seen, tau)`` BEFORE ``cascade.step``
and ``pred.record_accel(t, out.target_x_accel)`` AFTER it):

* history entry ``(t_k, a_k)`` = the ``target_x_accel`` this cascade returned at tick
  ``t_k``, zero-order-held over ``[t_k, t_{k+1})``;
* at tick ``t`` the prediction window is ``[t - tau, t)``. It is covered by the command
  in effect at ``t - tau`` (the newest ``t_k <= t - tau``) and every later command up to
  and including the PREVIOUS tick's (``t_k = t - dt``). The current tick's command is
  not in the window (it does not exist yet). Before the first recorded command the
  accel is 0.
* NO actuation delay and NO OSC tracking lag are modelled: the pivot is assumed to
  accelerate exactly as commanded from the instant ``t_k`` the command is issued. With a
  real (or ``actuation_delay_steps``) delay ``d`` the true pivot accel over the window is
  ``a_{k - d/dt}``; neither the harness nor this class shifts the history by ``d``.
* ``t`` is the cascade's own tick clock (the real loop passes nominal ``steps*dt``);
  ``tau`` (seconds of encoder age) is applied on that same clock.

Latency per tick: ``latency_mode="fixed"`` uses ``assumed_latency_s``;
``"measured_age"`` uses ``clamp(encoder_age_s + age_offset_s, 0, max_latency_s)`` where
``encoder_age_s`` is passed to ``step`` (the real loop's per-sample encoder age).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .flip_hold_supervisor import wrap_pi
from .real_contracts import CascadeOutput
from .state_predictor import MAX_SUBSTEP_S, PendulumDelayPredictor

MODES = ("flip_hold", "catch_only", "damp")
LATENCY_MODES = ("fixed", "measured_age")

#: Keys every ENABLED predictor block must carry (physics constants: the real host has no MuJoCo).
PREDICTOR_CONSTANT_KEYS = ("i_pivot", "mgr", "c_cart", "b_visc", "coulomb", "hanging_angle")


@dataclass(frozen=True)
class DelayPredictorConfig:
    latency_mode: str
    assumed_latency_s: Optional[float]
    max_latency_s: float
    age_offset_s: float
    i_pivot: float
    mgr: float
    c_cart: float
    b_visc: float
    coulomb: float
    hanging_angle: float
    coulomb_deadband: float
    max_substep_s: float
    history_s: float

    def build(self) -> PendulumDelayPredictor:
        return PendulumDelayPredictor(
            hanging_angle=self.hanging_angle, i_pivot=self.i_pivot, mgr=self.mgr,
            c_cart=self.c_cart, b_visc=self.b_visc, coulomb=self.coulomb,
            coulomb_deadband=self.coulomb_deadband, max_substep_s=self.max_substep_s,
            history_s=self.history_s)


def _finite(block: dict, key: str, *, default=None) -> float:
    if key not in block or block[key] is None:
        if default is None:
            raise ValueError(f"predictor block: missing required key {key!r}")
        return float(default)
    v = block[key]
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"predictor block: {key!r} must be a number, got {v!r}")
    v = float(v)
    if not math.isfinite(v):
        raise ValueError(f"predictor block: {key!r} is not finite ({v!r})")
    return v


def delay_predictor_config_from_block(block: Optional[dict]) -> Optional[DelayPredictorConfig]:
    """Validate a params-bundle ``predictor`` block. ``None`` / ``enabled`` false -> ``None``.

    Schema (enabled)::

        {"enabled": true,
         "latency_mode": "fixed" | "measured_age",
         "assumed_latency_s": float >= 0       (fixed mode),
         "max_latency_s": float > 0            (measured_age mode: clamp ceiling),
         "age_offset_s": float (default 0)     (measured_age: added to the age before the clamp),
         "i_pivot" > 0, "mgr", "c_cart", "b_visc" >= 0, "coulomb" >= 0, "hanging_angle",
         "coulomb_deadband" > 0 (default 0.05), "max_substep_s" > 0 (default 5e-4),
         "history_s" > 0 (default 0.1; must exceed the largest latency)}

    Non-numeric annotation keys (e.g. ``provenance``) are ignored. Raises ``ValueError``
    on any missing / non-finite / out-of-range field."""
    if block is None:
        return None
    if not isinstance(block, dict):
        raise ValueError(f"predictor block must be a mapping, got {type(block).__name__}")
    enabled = block.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError(f"predictor block: 'enabled' must be a bool, got {enabled!r}")
    if not enabled:
        return None
    mode = block.get("latency_mode")
    if mode not in LATENCY_MODES:
        raise ValueError(f"predictor block: latency_mode must be one of {LATENCY_MODES}, got {mode!r}")
    consts = {k: _finite(block, k) for k in PREDICTOR_CONSTANT_KEYS}
    if consts["i_pivot"] <= 0.0:
        raise ValueError("predictor block: i_pivot must be > 0")
    if consts["b_visc"] < 0.0 or consts["coulomb"] < 0.0:
        raise ValueError("predictor block: b_visc and coulomb must be >= 0")
    deadband = _finite(block, "coulomb_deadband", default=0.05)
    substep = _finite(block, "max_substep_s", default=MAX_SUBSTEP_S)
    history = _finite(block, "history_s", default=0.1)
    if deadband <= 0.0 or substep <= 0.0 or history <= 0.0:
        raise ValueError("predictor block: coulomb_deadband, max_substep_s, history_s must be > 0")
    if mode == "fixed":
        assumed = _finite(block, "assumed_latency_s")
        if assumed < 0.0:
            raise ValueError("predictor block: assumed_latency_s must be >= 0")
        max_lat, offset = assumed, 0.0
    else:
        assumed = None
        max_lat = _finite(block, "max_latency_s")
        if max_lat <= 0.0:
            raise ValueError("predictor block: max_latency_s must be > 0")
        offset = _finite(block, "age_offset_s", default=0.0)
    if max_lat >= history:
        raise ValueError(f"predictor block: latency {max_lat} s must be < history_s {history} s "
                         "(older accel commands are pruned)")
    return DelayPredictorConfig(
        latency_mode=mode, assumed_latency_s=assumed, max_latency_s=max_lat, age_offset_s=offset,
        coulomb_deadband=deadband, max_substep_s=substep, history_s=history, **consts)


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
        predictor: Optional[dict] = None,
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
        self.predictor_config = delay_predictor_config_from_block(predictor)
        if self.predictor_config is not None and abs(
                self.predictor_config.hanging_angle - self.hanging_angle) > 1e-6:
            raise ValueError(
                f"predictor hanging_angle {self.predictor_config.hanging_angle} != cascade "
                f"hanging_angle {self.hanging_angle}")
        self._predictor = None if self.predictor_config is None else self.predictor_config.build()
        #: Set by ``step`` when the predictor is enabled: (theta_meas, thetadot_meas, theta_pred,
        #: thetadot_pred, latency_s, phi_up_meas, energy_meas); ``None`` otherwise.
        self.last_prediction: Optional[tuple] = None

    @property
    def predictor_enabled(self) -> bool:
        return self._predictor is not None

    @property
    def predictor_latency_mode(self) -> Optional[str]:
        return None if self.predictor_config is None else self.predictor_config.latency_mode

    def predictor_latency_s(self, encoder_age_s: Optional[float]) -> float:
        """Latency the predictor rolls forward by this tick (see the module docstring)."""
        cfg = self.predictor_config
        if cfg is None:
            return 0.0
        if cfg.latency_mode == "fixed":
            return cfg.assumed_latency_s
        if encoder_age_s is None:
            raise ValueError("predictor latency_mode='measured_age' needs encoder_age_s every step")
        age = float(encoder_age_s)
        if not math.isfinite(age):
            raise ValueError(f"encoder_age_s is not finite ({age!r})")
        return min(max(age + cfg.age_offset_s, 0.0), cfg.max_latency_s)

    def reset(self, x0: float) -> None:
        self.x0 = float(x0)
        self.target_x = float(x0)
        self.target_x_vel = 0.0
        self.phase = "damp" if self.mode == "damp" else (
            "swingup" if self.mode == "flip_hold" else "wait_catch")
        if self._predictor is not None:
            self._predictor.reset()
        self.last_prediction = None

    def step(self, *, t: float, theta: float, thetadot: float, x_cart: float,
             v_cart: float, encoder_age_s: Optional[float] = None) -> CascadeOutput:
        """One tick. ``encoder_age_s`` is read only when the predictor is enabled in
        ``measured_age`` mode (ignored otherwise)."""
        theta = float(theta)
        thetadot = float(thetadot)
        pred = self._predictor
        if pred is not None:
            tau = self.predictor_latency_s(encoder_age_s)
            theta_meas, thetadot_meas = theta, thetadot
            theta, thetadot = pred.predict(t, theta, thetadot, tau)
            # Measured-state views (same formulae as below) for consumers that must keep
            # acting on the measurement, e.g. the real loop's guards.
            phi_up_meas = wrap_pi(theta_meas - self.inverted_angle)
            energy_meas = (0.5 * self.i_pivot * thetadot_meas * thetadot_meas
                           + self.mgr * (1.0 - np.cos(wrap_pi(theta_meas - self.hanging_angle))))
            self.last_prediction = (theta_meas, thetadot_meas, float(theta), float(thetadot),
                                    float(tau), float(phi_up_meas), float(energy_meas))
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

        if pred is not None:
            pred.record_accel(t, float(u))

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
