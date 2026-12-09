#!/usr/bin/env python3
"""Goal 1: closed-loop EFFECTIVE hinge coupling c_eff in base X vs line frame, and k_dyn = c_X,eff / c_L,eff. SIM ONLY.

(The measurement itself now lives in simulation/line_transform_model.py: run_sinusoid_drive /
identify_effective_line_transform; this script is the diagnostic CLI around it.)
Method: run the real cascade-sim loop (``run_goal1_cascade_sim``: same arm / OSC config / realrod asset / Goal 1 arm_q
as ``goal1_linefrm_transform_eval``; noise off, nominal friction, no encoder, no actuation delay, no rate guard) with
the Goal1Cascade replaced by a FAKE law that emits a sinusoidal target (target_x, target_x_vel, target_x_accel) along
the drive axis.  For the line arm the law is NOT wrapped in LineFrameLaw (``controller_core.cartpole.line_transform
.LineFrameLaw`` is monkeypatched to the identity wrapper), i.e. k = 1: the raw physical coupling.

Per step (hooked on ``mujoco.mj_step``; everything read after the call refers to the pre-integration state at
t = data.time - dt, so qacc, M, xanchor, site_xpos are mutually consistent) we record
  * commanded accel (analytic from the sinusoid), TCP site pos, hinge-body origin ("pivot", = joint anchor) pos,
  * tau_arm = - M[hinge, arm dofs] @ qacc[arm dofs]   (exact generalized hinge force produced by the arm's motion;
    same sign/units as ``measure_pivot_coupling``'s Q*a: M_hh qdd_h = Q_grav + Q*a  <=>  Q*a = -M_h,arm qdd_arm),
  * tool (attachment_site) rotation about the hinge axis.
Complex gain at the drive frequency by least squares (y ~ a sin + b cos + c + d t over whole periods, transient
discarded), phasor Y = b - j a.
  c_eff        = Y(tau_arm) / Y(commanded accel)
  c_eff_pivot  = Y(tau_arm) / Y(pivot accel along drive axis)
  c_trans      = [g . Y(pivot accel vector)] / Y(cmd accel), g = -m (n x r)  (pure pivot-translation prediction)
  c_rot        = c_eff - c_trans   (what tool rotation / wrist motion adds)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.diagnostics import goal1_linefrm_transform_eval as ev  # noqa: E402
from tools.diagnostics import goal1_osc_gain_search as gos  # noqa: E402
from tools.diagnostics.pendulum_swingup_energy_shaping import measure_pivot_coupling  # noqa: E402
from simulation.line_transform_model import run_sinusoid_drive, start_reach_heading_rad  # noqa: E402


def run_one(arm: str, omega_drive: float, amp: float, n_periods: float, cc: dict) -> dict:
    """One sinusoid-drive rollout (``simulation.line_transform_model.run_sinusoid_drive``) on the Goal 1 rig."""
    rig = gos._catch_rig()
    model = rig["model"]
    arm_q = np.asarray(rig["arm_q"], float)
    h = start_reach_heading_rad(model, arm_q) if arm == "line" else 0.0
    return run_sinusoid_drive(
        model, arm_q, rig["hanging_angle"], rig["inverted_angle"], rig["constants"], ev.LINE_CONFIG,
        line=(arm == "line"), heading_rad=h, omega_drive=omega_drive, amp_m=amp, periods=n_periods,
        cascade_constants=cc)


def cfmt(z):
    return f"{abs(z):.5f}@{math.degrees(np.angle(z)):+6.1f}d"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--amp", type=float, default=0.015)
    ap.add_argument("--mults", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    ap.add_argument("--periods", type=float, default=12.0)
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args(argv)

    b = ev._params()
    cc = {k: float(b["constants"][k]) for k in ("omega", "i_pivot", "mgr", "e_top")}
    w0 = cc["omega"]
    rig = gos._catch_rig()
    cx = measure_pivot_coupling(rig["model"], rig["arm_q"], rig["hanging_angle"], [1, 0, 0])
    h = start_reach_heading_rad(rig["model"], rig["arm_q"])
    cl = measure_pivot_coupling(rig["model"], rig["arm_q"], rig["hanging_angle"], [math.cos(h), math.sin(h), 0])
    print(f"omega0={w0:.4f} rad/s  heading={math.degrees(h):.2f} deg  c_X static={cx:.6f}  c_L static={cl:.6f}  "
          f"k_static={cx / cl:.4f}")
    results = []
    for m in a.mults:
        w = m * w0
        rx = run_one("base", w, a.amp, a.periods, cc)
        rl = run_one("line", w, a.amp, a.periods, cc)
        results += [rx, rl]
        print(f"\n=== drive {m}x omega0 = {w:.3f} rad/s, amp {a.amp} m ===")
        for r in (rx, rl):
            print(f" [{r['arm']:4s}] guard={r['guard_fired']} {r['guard_reason'] or ''} tcp_amp={r['tcp_amp_m']*100:.2f}cm "
                  f"tcp_acc/cmd={cfmt(r['acc_ratio_tcp'])} piv_acc/cmd={cfmt(r['acc_ratio_pivot'])} "
                  f"piv_lateral={r['pivot_lateral_frac']:.3f}")
            print(f"        c_eff={cfmt(r['c_eff'])}  c_eff_pivot={cfmt(r['c_eff_pivot'])}  c_trans={cfmt(r['c_trans'])}  "
                  f"c_rot={cfmt(r['c_rot'])}  g.u={r['g_static_dot_u']:.5f}")
            print(f"        tool rot about hinge axis per m TCP travel: {cfmt(r['rot_about_hinge_per_m'])} rad/m "
                  f"({math.degrees(abs(r['rot_about_hinge_per_m'])):.2f} deg/m)  "
                  f"pivot offset from TCP (world) {np.round(r['pivot_offset_world'], 4)}  along u {r['pivot_offset_along_u']:.4f} m")
        kd = rx["c_eff"] / rl["c_eff"]
        kd_t = rx["c_trans"] / rl["c_trans"]
        print(f" k_dyn = c_X,eff/c_L,eff = {cfmt(kd)}  (re {kd.real:+.4f})   k_trans-only = {cfmt(kd_t)}   "
              f"k_static = {cx / cl:+.4f}   k_dyn/k_static = {kd.real / (cx / cl):.3f}")
    if a.json:
        a.json.write_text(json.dumps(results, default=lambda z: [z.real, z.imag] if isinstance(z, complex) else str(z), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
