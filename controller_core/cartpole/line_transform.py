"""Map the Goal 1 high-level law (fitted with the drive along base X) onto the line frame.

The law (LQR hold, energy swing-up, damp) was fitted with the cart along base X, where the pivot
couples to the hinge with ``c_X`` (hinge generalised force per unit pivot acceleration, measured by
``tools/diagnostics/pendulum_swingup_energy_shaping.measure_pivot_coupling``). Along line X the
coupling is ``c_L`` (Goal 1, realrod: ``c_X = -0.001993``, ``c_L = +0.002840``).

In the linear model the pendulum only sees ``c * a``. The law is therefore reused UNCHANGED by an exact
similarity transform of the cart coordinate with ``k = c_X / c_L``::

    x_law = x0 + (x_L - x0) / k        v_law = v_L / k          (law inputs)
    a_L   = k * a_cmd                                           (law output; also target_x / target_x_vel)

so that ``c_L * a_L == c_X * a_cmd`` at every instant. The pendulum angle and rate are NOT mapped.
Law-side limits (``a_max``, ``lqr_a_max``, ``v_max``, the swing-up leash) stay in LAW units; physical
guards (drive travel, cylinder, rate guards) stay in physical line units.

``LineFrameLaw`` wraps any cascade with ``reset(x0)`` / ``step(...)`` (``Goal1Cascade`` or a fake) and
is the single place both the real stage and the Goal 1 cascade sim use. numpy only.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any, Optional

#: refuse when |c_L| is below this (N m per m/s^2). Goal 1 is 2.84e-3; a drive axis nearly
#: perpendicular to the hinge plane has no authority and k would blow up.
MIN_ABS_COUPLING = 1.0e-4
#: refuse when |k| is outside this range (Goal 1: ~0.70). Guards a mis-measured or degenerate pose.
K_ABS_RANGE = (0.05, 20.0)


@dataclass(frozen=True)
class LineTransform:
    """``k = c_X / c_L`` plus what it was computed from (for summary.json and the plan printout)."""

    k: float
    c_x: float
    c_l: float
    heading_rad: Optional[float] = None

    def record(self) -> dict:
        return {"k": float(self.k), "c_x": float(self.c_x), "c_l": float(self.c_l),
                "heading_rad": None if self.heading_rad is None else float(self.heading_rad),
                "heading_deg": None if self.heading_rad is None else math.degrees(self.heading_rad),
                "mapping": "x_law = x0 + (x_L - x0)/k; v_law = v_L/k; a_L = k*a_cmd"}

    def describe(self) -> str:
        hd = "n/a" if self.heading_rad is None else f"{math.degrees(self.heading_rad):.2f} deg"
        return (f"line-frame cart-pole transform: k = c_X/c_L = {self.c_x:+.6f}/{self.c_l:+.6f} = "
                f"{self.k:+.4f} (heading {hd})")


def line_transform_from_couplings(c_x: float, c_l: float, heading_rad: Optional[float] = None, *,
                                  min_abs_coupling: float = MIN_ABS_COUPLING) -> LineTransform:
    """Build the transform from the two measured couplings; refuse a degenerate one."""
    c_x = float(c_x)
    c_l = float(c_l)
    if not (math.isfinite(c_x) and math.isfinite(c_l)):
        raise ValueError(f"pivot couplings must be finite; got c_X={c_x!r}, c_L={c_l!r}")
    if abs(c_l) < float(min_abs_coupling):
        raise ValueError(f"|c_L|={abs(c_l):.3e} < {min_abs_coupling:.1e}: the line axis has no authority "
                         "over the pendulum here; refusing the line-frame transform")
    if abs(c_x) < float(min_abs_coupling):
        raise ValueError(f"|c_X|={abs(c_x):.3e} < {min_abs_coupling:.1e}: the law's reference coupling is "
                         "degenerate; refusing the line-frame transform")
    k = c_x / c_l
    if not math.isfinite(k) or not (K_ABS_RANGE[0] <= abs(k) <= K_ABS_RANGE[1]):
        raise ValueError(f"k = c_X/c_L = {k!r} is outside |k| in {K_ABS_RANGE}; refusing")
    return LineTransform(k=float(k), c_x=c_x, c_l=c_l,
                         heading_rad=None if heading_rad is None else float(heading_rad))


class LineFrameLaw:
    """Wrap a cascade so it runs unchanged on the line frame (see the module docstring).

    ``reset(x0_L)``: the law's origin is the same number, ``x0_law = x0_L`` (the law only uses
    ``x - x0``). ``step`` takes the PHYSICAL line cart state and returns a ``CascadeOutput`` whose
    ``target_x`` / ``target_x_vel`` / ``target_x_accel`` are PHYSICAL line quantities. Every other
    attribute (phase, predictor, ...) is the wrapped law's.
    """

    def __init__(self, law: Any, transform: LineTransform) -> None:
        self._law = law
        self.transform = transform
        self._x0 = 0.0

    _OWN = frozenset({"_law", "transform", "_x0"})

    def __getattr__(self, name: str) -> Any:   # only reached for names not on the wrapper
        if name in LineFrameLaw._OWN:           # not yet set (e.g. during copy/unpickle)
            raise AttributeError(name)
        return getattr(self._law, name)

    def __setattr__(self, name: str, value: Any) -> None:
        # law attributes (K, lqr_a_max, v_max set by the sim's switch hook) land on the wrapped law.
        # CAUTION: cart-unit attributes read or written through the wrapper (target_x, target_x_vel, x0) are in
        # LAW units, not physical line units; only step() output is physical. Nothing reads them today
        # (the sim's carry-across-the-switch sets target_x_vel only on the unwrapped start_cart_vel path,
        # which is refused with the line frame).
        if name in LineFrameLaw._OWN:
            object.__setattr__(self, name, value)
        else:
            setattr(self._law, name, value)

    @property
    def law(self) -> Any:
        return self._law

    def reset(self, x0: float) -> None:
        self._x0 = float(x0)
        self._law.reset(float(x0))

    def to_law(self, x_l: float, v_l: float) -> tuple[float, float]:
        k = self.transform.k
        return self._x0 + (float(x_l) - self._x0) / k, float(v_l) / k

    def to_line_target(self, x_law: float, v_law: float, a_law: float) -> tuple[float, float, float]:
        k = self.transform.k
        return self._x0 + k * (float(x_law) - self._x0), k * float(v_law), k * float(a_law)

    def step(self, *, t: float, theta: float, thetadot: float, x_cart: float, v_cart: float,
             **kw: Any):
        x_law, v_law = self.to_law(x_cart, v_cart)
        out = self._law.step(t=t, theta=theta, thetadot=thetadot, x_cart=x_law, v_cart=v_law, **kw)
        tx, tv, ta = self.to_line_target(out.target_x, out.target_x_vel, out.target_x_accel)
        return dataclasses.replace(out, target_x=tx, target_x_vel=tv, target_x_accel=ta)
