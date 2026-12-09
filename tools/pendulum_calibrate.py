#!/usr/bin/env python
"""Offline pendulum calibration from encoder free-swing logs (WP-D, S3 + S4).

OFFLINE ONLY: reads ``encoder.jsonl`` files and the compiled MuJoCo model; never
opens any hardware connection.

    fit    --encoder-jsonl A.jsonl [B.jsonl ...] --sign-jsonl S.jsonl \\
           --asset assets/ur5e_pendulum/pendulum_attachment_realrod.xml \\
           [--arm-q q1 .. q6] --out calibration.json [--report report.json] \\
           [--mass-kg M --com-m R]
    check  --calibration C.json --encoder-jsonl X.jsonl

Input lines (r0_receive stage): seq, t_ard_us, t_rx_ns, pos14, counts_unwrapped.
Time base is the Arduino clock ``t_ard_us`` (uniform 1 kHz; the host stamp is
jittery); ``--time-base rx`` switches to the host clock.

I and mgr are NOT separately identifiable from free swing (only omega0^2 = mgr/I).
The calibration carries the asset's I and mgr; ``--mass-kg/--com-m`` override mgr
(= m*g*r) from a scale/CAD, and I is then inferred as mgr/omega0^2.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from controller_core.cartpole.pendulum_sysid import (  # noqa: E402
    COUNTS_PER_REV, RAD_PER_COUNT, absolute_friction, decide_sign_push, fit_free_swing,
    segment_releases, zero_counts_from_fit,
)
from controller_core.cartpole.real_contracts import PendulumCalibration  # noqa: E402

GOAL1_ARM_Q = (-2.3688, -2.1801, -1.8838, -0.7962, -1.5707963, 0.0206)
DEFAULT_ASSET = "assets/ur5e_pendulum/pendulum_attachment_realrod.xml"
GRAVITY = 9.81


# --------------------------------------------------------------------------- IO
def load_encoder_jsonl(path, time_base: str = "ard"):
    """-> (t [s], counts_unwrapped [float], pos14 [int], n_seq_gaps)."""
    seq, t_us, t_ns, pos, cu = [], [], [], [], []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if d.get("ok", True) is False or "pos14" not in d:
            continue
        seq.append(int(d.get("seq", len(seq))))
        t_us.append(float(d.get("t_ard_us", 0)))
        t_ns.append(float(d.get("t_rx_ns", 0)))
        pos.append(int(d["pos14"]))
        cu.append(d.get("counts_unwrapped"))
    if len(pos) < 100:
        raise ValueError(f"{path}: only {len(pos)} usable samples")
    pos = np.asarray(pos)
    if any(v is None for v in cu):  # fall back to unwrapping pos14 ourselves
        cu = pos[0] + np.concatenate([[0], np.cumsum(
            (np.diff(pos) + COUNTS_PER_REV // 2) % COUNTS_PER_REV - COUNTS_PER_REV // 2)])
    cu = np.asarray(cu, dtype=float)
    seq = np.asarray(seq)
    t = (np.asarray(t_us) * 1e-6) if time_base == "ard" else (np.asarray(t_ns) * 1e-9)
    order = np.argsort(t, kind="stable")
    t, cu, pos, seq = t[order], cu[order], pos[order], seq[order]
    keep = np.r_[True, np.diff(t) > 0]  # drop duplicate timestamps
    t, cu, pos, seq = t[keep], cu[keep], pos[keep], seq[keep]
    gaps = int(np.sum(np.diff(seq) > 1))
    return t - t[0], cu, pos, gaps


def align_turns(ref_counts: float, counts: np.ndarray) -> tuple[np.ndarray, int]:
    """Shift ``counts`` by whole turns so its median is nearest ``ref_counts``."""
    k = int(round((ref_counts - float(np.median(counts))) / COUNTS_PER_REV))
    return counts + k * COUNTS_PER_REV, k


# --------------------------------------------------------------------------- sim reference
def sim_reference(asset: str, arm_q) -> dict:
    """Hanging/inverted angle, omega, I, mgr, hinge damping/frictionloss and
    d(tip_x)/d(theta) at hanging, all from the compiled composed model."""
    import mujoco
    from simulation.ur5e_pendulum_compose import compose_ur5e_pendulum_model, derive_pendulum_constants
    from tools.diagnostics.pendulum_swingup_energy_shaping import resolve_equilibria

    asset = Path(asset)
    if not asset.exists():
        asset = REPO / asset
    model = compose_ur5e_pendulum_model(pendulum_xml=str(asset))
    q = np.asarray(arm_q, dtype=float)
    hanging, inverted = resolve_equilibria(model, q)
    consts = derive_pendulum_constants(model, q)
    jid = next(i for n in ("/pendulum_hinge", "pendulum_hinge")
               if (i := mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)) >= 0)
    sid = next(i for n in ("/pendulum_tip_site", "pendulum_tip_site")
               if (i := mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, n)) >= 0)
    qadr, dadr = int(model.jnt_qposadr[jid]), int(model.jnt_dofadr[jid])
    data = mujoco.MjData(model)

    def tip_x(theta: float) -> float:
        data.qpos[:6] = q
        data.qpos[qadr] = theta
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        return float(data.site_xpos[sid][0])

    h = 1e-3
    d_tipx = (tip_x(hanging + h) - tip_x(hanging - h)) / (2 * h)
    return {
        "hanging_angle_sim": float(hanging), "inverted_angle_sim": float(inverted),
        "omega_sim_radps": float(consts.omega_natural_radps),
        "i_pivot_kgm2": float(consts.i_pivot_kgm2), "mgr_nm": float(consts.mgr_nm),
        "m_total_kg": float(consts.m_total_kg), "r_com_m": float(consts.r_com_m),
        "d_tipx_dtheta_sim": float(d_tipx),
        "asset_damping_nms": float(model.dof_damping[dadr]),
        "asset_frictionloss_nm": float(model.dof_frictionloss[dadr]),
    }


# --------------------------------------------------------------------------- fit
#: Goal 1 flip->catch handoff (CLAUDE.md "GOAL 1 COMPLETE 2026-08-16") and the LQR capture gate.
SWITCH_PHI_RAD = math.radians(-14.283)
SWITCH_THETADOT = 1.8518
S_SWITCH_MAX = 1.2


def switch_implication(omega_real: float, omega_sim: float) -> str:
    """What a measured omega0 means for the sim-tuned swing-up -> LQR handoff. Energy per unit
    inertia scales like omega^2 (E_top/I = 2*omega^2), so the sim's thetadot carries
    (omega_sim/omega_real)^2 of the real pendulum's top-energy fraction; s = thetadot + omega*phi
    is the inverted pendulum's unstable-mode coordinate."""
    ratio = omega_real / omega_sim
    s_sim = SWITCH_THETADOT + omega_sim * SWITCH_PHI_RAD
    s_real = SWITCH_THETADOT + omega_real * SWITCH_PHI_RAD
    return (f"switch implication: omega_real/omega_sim = {ratio:.4f}; (omega_real/omega_sim)^2 = {ratio ** 2:.4f} "
            f"(the sim's thetadot carries {1.0 / ratio ** 2:.4f}x the real pendulum's top-energy fraction)\n"
            f"  s = thetadot + omega*phi at phi=-14.283 deg, thetadot=+1.8518: sim {s_sim:+.3f} -> real "
            f"{s_real:+.3f} (shift {s_real - s_sim:+.3f}; |s| gate {S_SWITCH_MAX}: "
            f"{'INSIDE' if abs(s_real) <= S_SWITCH_MAX else 'OUTSIDE'})")


def cmd_fit(args) -> int:
    segments = []
    ref = None
    shifts, gap_info = [], {}
    for p in args.encoder_jsonl:
        t, c, pos, gaps = load_encoder_jsonl(p, args.time_base)
        if ref is None:
            ref = float(np.median(c))
        c, k = align_turns(ref, c)
        shifts.append(k)
        gap_info[str(p)] = gaps
        segs = segment_releases(t, c)
        for s in segs:
            s.source = str(p)
        print(f"{p}: {len(t)} samples, {t[-1]:.1f} s, {gaps} seq gaps, {len(segs)} ring-down segment(s)"
              + (f", shifted {k:+d} turn(s) to first file's frame" if k else ""))
        segments += segs
    if not segments:
        print("ERROR: no ring-down segments found", file=sys.stderr)
        return 2
    fit = fit_free_swing(segments)
    ref_sim = sim_reference(args.asset, args.arm_q)

    ts, cs, _, _ = load_encoder_jsonl(args.sign_jsonl, args.time_base)
    cs, _ = align_turns(ref, cs)
    # the push: first HELD excursion (slow push toward base +X, held), see decide_sign_push
    n_push = max(10, int(np.searchsorted(ts, ts[0] + args.sign_window_s)))
    try:
        sign_push = decide_sign_push(ts[:n_push], cs[:n_push], ref_sim["d_tipx_dtheta_sim"])
    except ValueError as e:
        print(f"ERROR: cannot decide sign from {args.sign_jsonl}: {e}", file=sys.stderr)
        return 2
    sign = sign_push["sign"]

    zero = zero_counts_from_fit(fit)
    inv = ref_sim["inverted_angle_sim"]
    hang = ref_sim["hanging_angle_sim"]
    # contract needs inverted = hanging +- pi; keep the sim's own branch choice
    omega_ratio = fit.omega0_radps / ref_sim["omega_sim_radps"]
    warn = abs(omega_ratio - 1.0) > 0.05

    I_sim, mgr_sim = ref_sim["i_pivot_kgm2"], ref_sim["mgr_nm"]
    if args.mass_kg is not None and args.com_m is not None:
        mgr_used = args.mass_kg * GRAVITY * args.com_m
        I_used = mgr_used / fit.w2
        inertia_src = "user mass/com (I inferred = mgr/omega0^2)"
    else:
        I_used, mgr_used = I_sim, mgr_sim
        inertia_src = "asset (CAD) -- not identified by free swing"
    fr = absolute_friction(fit, I_used)
    fr_sim = absolute_friction(fit, I_sim)
    sim_db = math.degrees(math.asin(min(1.0, ref_sim["asset_frictionloss_nm"] / mgr_sim)))

    fit_dict = {
        **fit.to_dict(),
        "zero_pos14": int(zero % COUNTS_PER_REV),
        "sim": ref_sim, "omega_ratio_meas_over_sim": omega_ratio, "omega_warn_gt_5pct": bool(warn),
        "inertia_source": inertia_src, "i_pivot_used_kgm2": I_used, "mgr_used_nm": mgr_used,
        "b_nms_per_rad": fr["b_nms_per_rad"], "mu_nm": fr["mu_nm"],
        "deadband_deg": fr["deadband_deg"], "friction_with_asset_inertia": fr_sim,
        "time_base": args.time_base, "turn_shifts_vs_first_file": shifts, "seq_gaps": gap_info,
        "sign_push_excursion_counts": sign_push["counts"],
    }
    cal = PendulumCalibration(
        zero_counts=zero, sign=int(sign), hanging_angle_sim=hang, inverted_angle_sim=inv,
        asset=str(args.asset), arm_q=[float(v) for v in args.arm_q],
        source=f"logs={[str(p) for p in args.encoder_jsonl]} sign={args.sign_jsonl} "
               f"date={_dt.date.today().isoformat()}",
        omega_measured_radps=float(fit.omega0_radps), fit=fit_dict,
        sign_push={k: v for k, v in sign_push.items() if k != "sign"},
    )
    cal.to_json(Path(args.out))
    if args.report:
        Path(args.report).write_text(json.dumps(
            {"calibration": json.loads(Path(args.out).read_text()),
             "segments": [{"source": s.source, "n": int(len(s.t)), "duration_s": float(s.t[-1]),
                           "amplitude_rad": a, "omega_radps": w}
                          for s, a, w in zip(segments, fit.segment_amplitudes_rad, fit.segment_omega_radps)]},
            indent=2) + "\n")

    print(f"\nomega0 measured {fit.omega0_radps:.4f} +- {fit.omega0_sigma:.4f} rad/s "
          f"(sim {ref_sim['omega_sim_radps']:.4f}, ratio {omega_ratio:.4f})")
    if warn:
        print("WARNING: omega_meas differs from omega_sim by >5% -> pose / hinge tilt / asset mismatch")
    print("per-segment omega:", ", ".join(f"{w:.3f}" for w in fit.segment_omega_radps),
          "| amplitudes (rad):", ", ".join(f"{a:.2f}" for a in fit.segment_amplitudes_rad))
    print(f"SIGN ASSUMES: the rod tip was pushed toward base-frame +X ({sign_push['note']}) and held; "
          f"held push at t={sign_push['t_start_s']:.2f} s for {sign_push['held_s']:.2f} s, "
          f"{sign_push['counts']:+.0f} counts -> sign {sign:+d}. If you pushed the other way, redo the sign log.")
    print(f"phi0 (hanging zero) = {fit.phi0_rad:.5f} rad -> zero_counts {zero} (pos14 {zero % COUNTS_PER_REV}); "
          f"sign {sign:+d}; residual RMS {fit.residual_rms_rad:.2e} rad")
    print(f"friction/I: b/I = {fit.b_over_I:.4g} +- {fit.b_over_I_sigma:.2g} 1/s, "
          f"mu/I = {fit.mu_over_I:.4g} +- {fit.mu_over_I_sigma:.2g} rad/s^2"
          + ("   [b/mu DEGENERATE: amplitude span < 3x]" if fit.b_mu_degenerate else ""))
    print(f"  with I={I_used:.4e} ({inertia_src}): b = {fr['b_nms_per_rad']:.3e} N m s/rad "
          f"(asset {ref_sim['asset_damping_nms']:.1e}), mu = {fr['mu_nm']:.3e} N m "
          f"(asset {ref_sim['asset_frictionloss_nm']:.1e})")
    print(f"  Coulomb dead-band asin(mu*I/mgr) = {fr['deadband_deg']:.2f} deg (asset {sim_db:.2f} deg)")
    print("NOTE: I and mgr are not separately identifiable from free swing (only mgr/I).")
    print(switch_implication(fit.omega0_radps, ref_sim["omega_sim_radps"]))
    print(f"wrote {args.out}")
    return 0


def cmd_check(args) -> int:
    cal = PendulumCalibration.from_json(Path(args.calibration))
    t, c, pos, _ = load_encoder_jsonl(args.encoder_jsonl, args.time_base)
    sp = cal.sign_push
    if sp:
        print(f"sign {cal.sign:+d} was decided from a push toward {sp.get('direction')} "
              f"({sp.get('note')}), t={sp.get('t_start_s')} s, held {sp.get('held_s')} s, "
              f"{sp.get('counts')} counts")
    else:
        print(f"sign {cal.sign:+d}: calibration has NO sign_push record (decided by the old "
              f"largest-excursion rule; re-run fit to record the push direction)")
    c2, k = align_turns(float(cal.zero_counts), c)
    if k:
        print(f"WARNING: log unwrap frame differs from the calibration by {k:+d} turn(s) "
              f"(the real loop will NOT apply this shift)")
    theta = np.array([cal.theta_sim(v) for v in c2])
    d_h = np.angle(np.exp(1j * (theta - cal.hanging_angle_sim)))
    d_i = np.angle(np.exp(1j * (theta - cal.inverted_angle_sim)))
    n = max(1, int(0.5 / max(np.median(np.diff(t)), 1e-6)))
    for name, d in (("phi_from_hanging", d_h), ("phi_from_inverted", d_i)):
        print(f"{name}: first0.5s {math.degrees(np.median(d[:n])):+8.2f} deg | last0.5s "
              f"{math.degrees(np.median(d[-n:])):+8.2f} deg | min {math.degrees(d.min()):+8.2f} "
              f"max {math.degrees(d.max()):+8.2f} deg")
    print("expect: phi_from_hanging ~ 0 (within ~2 deg dead-band) at rest hanging; "
          "phi_from_inverted ~ 0 (|phi_from_hanging| ~ 180) when held up by hand.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit", help="fit free-swing logs and write a PendulumCalibration JSON")
    f.add_argument("--encoder-jsonl", nargs="+", required=True)
    f.add_argument("--sign-jsonl", required=True)
    f.add_argument("--asset", default=DEFAULT_ASSET)
    f.add_argument("--arm-q", nargs=6, type=float, default=list(GOAL1_ARM_Q))
    f.add_argument("--out", required=True)
    f.add_argument("--report")
    f.add_argument("--mass-kg", type=float)
    f.add_argument("--com-m", type=float)
    f.add_argument("--time-base", choices=("ard", "rx"), default="ard")
    f.add_argument("--sign-window-s", type=float, default=10.0,
                   help="use only the first N s of the sign log (the push)")
    f.set_defaults(fn=cmd_fit)
    c = sub.add_parser("check", help="print phi_from_hanging / phi_from_inverted over a log")
    c.add_argument("--calibration", required=True)
    c.add_argument("--encoder-jsonl", required=True)
    c.add_argument("--time-base", choices=("ard", "rx"), default="ard")
    c.set_defaults(fn=cmd_check)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "fit" and (args.mass_kg is None) != (args.com_m is None):
        print("ERROR: --mass-kg and --com-m must be given together", file=sys.stderr)
        return 2
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
