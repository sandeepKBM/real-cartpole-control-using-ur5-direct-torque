#!/usr/bin/env python3
"""Staged REAL cart-pole (Goal 1) runner: Goal1 cascade + plain OSC + directTorque().

Run the stages in order, each only after the previous one looked right in its logs:

  r0_receive    receive-only + encoder logging; no control interface, no torque
  r1_shadow     full 500 Hz loop, computes cascade + OSC torque, SENDS NOTHING
  r2_damp       FIRST MOTION: small cart accelerations that damp a hanging swing
  r3_catch      arm holds still; LQR catches a hand-placed pendulum
  r3_flip_hold  energy-shaping swing-up -> LQR hold (Goal 1)

Examples:
  python tools/ur5e_pendulum_osc.py --stage r0_receive --duration-s 20
  python tools/ur5e_pendulum_osc.py --stage r1_shadow --calibration cal.json --duration-s 30
  python tools/ur5e_pendulum_osc.py --stage r2_damp --calibration cal.json --duration-s 20 \\
      --i-understand-this-moves-the-robot
  python tools/ur5e_pendulum_osc.py --stage r3_flip_hold --calibration cal.json --dry-run
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np

from _bootstrap import ensure_repo_root

REPO_ROOT = ensure_repo_root()

from controller_core.cartpole.real_contracts import MOTION_STAGES, STAGES, PendulumCalibration  # noqa: E402
from hardware.pendulum_osc_transport import (  # noqa: E402
    MAX_DURATION_S,
    STAGE_CASCADE_MODE,
    cascade_factory_from_params,
    check_motion_prerequisites,
    construct_run_objects,
    estimator_from_params,
    load_params_bundle,
    load_pendulum_osc_config,
    run_pendulum_osc,
    termination_signal_handlers,
)

DEFAULT_CONFIG = REPO_ROOT / "config" / "ur5e_real_pendulum_goal1_osc.yaml"

STAGE_BLURB = {
    "r0_receive": "RECEIVE-ONLY: reads RTDE q/qd/tcp and the encoder. The control interface is never opened.",
    "r1_shadow": "SHADOW: computes cascade + OSC torque every cycle and LOGS it. The control interface is never "
    "opened, so NOTHING can move. All guards are evaluated in log-only mode.",
    "r2_damp": "LIVE TORQUE: small cart accelerations that remove energy from a hanging swing.",
    "r3_catch": "LIVE TORQUE: arm holds still until a hand-placed pendulum is in the capture band, then LQR hold.",
    "r3_flip_hold": "LIVE TORQUE: swing-up by energy shaping, switch on |s|, then LQR hold.",
}


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True, choices=STAGES)
    p.add_argument("--robot-ip", default=None, help="default: hardware.robot_ip from --config")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--params-json", type=Path, default=None, help="default: pendulum.params_json from --config")
    p.add_argument("--calibration", type=Path, default=None, help="PendulumCalibration JSON (required for r1+)")
    p.add_argument("--encoder-port", default=None, help="serial port; default auto-discover the Nano ESP32")
    p.add_argument("--duration-s", type=float, default=20.0, help=f"max {MAX_DURATION_S:.0f} s")
    p.add_argument("--expected-payload-kg", type=float, default=None,
                   help="expected rig payload (overrides pendulum.expected_payload_kg); REQUIRED for motion stages")
    p.add_argument("--payload-unverifiable-ok", action="store_true",
                   help="motion stages: proceed even if the robot payload cannot be read (logged loudly)")
    p.add_argument("--tcp-offset-in-flange-m", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                   help="PolyScope TCP position in the FLANGE frame (m); overrides hardware.tcp_offset_in_flange_m. "
                   "Pose/guards/x are corrected to the flange. 0 0 0 = TCP is the flange.")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--i-understand-this-moves-the-robot", dest="motion_opt_in", action="store_true")
    p.add_argument("--yes", action="store_true", help="skip the typed MOVE confirmation (motion stages)")
    p.add_argument("--dry-run", action="store_true", help="build everything, print the plan, connect to nothing")
    return p.parse_args(argv)


def _resolve(path: Path | None, config_value: str | None) -> Path | None:
    if path is not None:
        return Path(path)
    if config_value is None:
        return None
    pth = Path(config_value)
    return pth if pth.is_absolute() else REPO_ROOT / pth


def describe_plan(stage: str, config, envelope, duration_s: float, robot_ip: str) -> str:
    off = [float(v) for v in config.tcp_offset_in_flange_m]
    lim, sc = envelope.move_limits, envelope.safety_cfg
    lines = [
        f"STAGE {stage}: {STAGE_BLURB[stage]}",
        f"  robot_ip={robot_ip}  duration={duration_s:.1f} s  loop=500 Hz  dynamics={config.dynamics_source}  "
        f"friction_comp={config.friction_comp}  coriolis_ff={config.coriolis_feedforward}",
        f"  TCP offset in flange frame (corrected out of every RTDE tcp_pose): {off} m"
        + ("  [none: TCP assumed = flange]" if not any(off) else ""),
        "  pre-flight (before any torque): pose within 0.03 rad of pendulum.arm_q; flange-corrected TCP within "
        "5 mm of flange FK and TCP/FK rotation within 2 deg; encoder clean for 0.5 s; robot safety status normal; pendulum start angle "
        + ("(> 0.6 rad from upright)" if stage == "r3_catch" else "(within 15 deg of hanging)")
        + "; payload logged.",
    ]
    if stage == "r0_receive":
        lines.append("  abort conditions: none are commanded; the run ends on RTDE read error or duration.")
        return "\n".join(lines)
    mode = "LOG-ONLY (recorded, never stops)" if stage == "r1_shadow" else "ABORT: zero torque, safe stop, latch"
    tube_note = "" if sc.tube_trips else "  [ADVISORY ONLY under guard_profile=workspace: logged, never trips]"
    volume = sc.workspace_volume
    if volume is None:
        volume_line = "    workspace volume: NOT CONFIGURED (controller.safety.workspace_volume)"
    elif getattr(volume, "kind", None) == "x_line_cylinder":
        volume_line = (
            f"    workspace volume (base frame; tool point only): x_line_cylinder radius {volume.radius_m} m, "
            f"|x-x0| <= {volume.x_half_length_m} m, axis = X line through the tool point at run start"
        )
    else:
        planes = ", ".join(
            f"{p.name}: n={list(p.normal)} . p <= {p.offset_m:.4f}" for p in volume.planes
        )
        volume_line = (
            f"    workspace volume (base frame, margin {volume.margin_m} m; TCP and pendulum tip): {planes}"
        )
    _lf = (getattr(config, "raw", {}) or {}).get("controller", {}) or {}
    _lf = _lf.get("line_frame")
    if isinstance(_lf, dict) and _lf.get("enabled") is True:
        lines.append(
            f"  LINE FRAME ON (heading={_lf.get('heading', 'start_reach')}): line X = the arm's reach direction at "
            "run start; the controller, drift guards and drive travel use line axes; the workspace volume "
            "points and lab planes stay in the base frame."
        )
        lines.append(
            "  CART-POLE LAW TRANSFORM (line X): x_law = x_L/k, v_law = v_L/k, a_L = k*a_cmd with "
            "k = Re(c_ref,eff / c_L,eff) IDENTIFIED in a closed-loop sim (base X at the params bundle's arm_q = the pose "
            "the law was fitted at, line X at pendulum.arm_q; 0.06 m sinusoid at the bundle omega; about -0.87 at "
            "Goal 1; refused if |k| > 1, wrong sign / phase, or far from the static c_X/c_L). It runs at the START of "
            "the run, BEFORE any connection (about 15-30 s, offline) and is recorded as line_transform in summary.json. "
            "NOT run by --dry-run or r0_receive."
        )
    lines += [
        f"  guard profile: {sc.guard_profile}",
        f"  guards [{mode}]:",
        f"    joint speed |qd| > {sc.max_joint_velocity_radps} rad/s",
        f"    TCP speed > {lim.max_tcp_speed_mps} m/s; TCP accel > {lim.max_tcp_accel_mps2} m/s^2",
        volume_line,
        f"    tube{tube_note}:",
        f"      drift  |Y-Y0|,|Z-Z0| > {sc.max_abs_orthogonal_drift_m} m; orientation error > {sc.max_orientation_error_rad} rad",
        f"      waypoint jump > {lim.max_waypoint_jump_m} m per cycle; drive travel |x-x0| > {envelope.max_drive_travel_m} m",
        f"    pendulum fell (LQR phase, |phi_up| > {envelope.fall_phi_rad} rad)",
        f"    tip below floor (tip_z < {envelope.min_tip_z_m} m)",
        "    encoder stale / lost / out-of-range (PendulumSensorMonitor), loop deadline miss, stale RTDE state, "
        "robot safety status abnormal",
    ]
    if stage == "r2_damp":
        lines.append(
            f"    damp_pumping: pendulum energy rolling max ({envelope.damp_energy_window_s} s) > "
            f"{envelope.damp_energy_ratio}x its start value"
        )
    if stage == "r3_catch":
        lines.append(f"    catch timeout: no capture within {envelope.catch_timeout_s} s ends the run cleanly")
    lines.append(f"  cascade mode: {STAGE_CASCADE_MODE[stage]}")
    return "\n".join(lines)


def main(argv=None) -> int:
    args = parse_args(argv)
    stage = args.stage
    is_motion = stage in MOTION_STAGES

    # Opt-in BEFORE anything is built or connected.
    if is_motion and not args.dry_run and not args.motion_opt_in:
        print("Refusing motion stage without --i-understand-this-moves-the-robot", file=sys.stderr)
        return 2
    if stage != "r0_receive" and args.calibration is None:
        print(f"--calibration is required for stage {stage}", file=sys.stderr)
        return 2

    if not (0.0 < args.duration_s <= MAX_DURATION_S):
        print(f"--duration-s must be in (0, {MAX_DURATION_S:.0f}] (trace memory is bounded by it); "
              f"got {args.duration_s}", file=sys.stderr)
        return 2

    try:
        config = load_pendulum_osc_config(args.config, stage=stage)
        if args.tcp_offset_in_flange_m is not None:
            config = replace(config, tcp_offset_in_flange_m=tuple(args.tcp_offset_in_flange_m))
        envelope = config.envelope_for(stage)
        robot_ip = args.robot_ip or config.robot_ip
        if not robot_ip:
            print("no robot IP: pass --robot-ip or set hardware.robot_ip in the config", file=sys.stderr)
            return 2
        calibration = None if args.calibration is None else PendulumCalibration.from_json(args.calibration)
        params_path = _resolve(args.params_json, config.params_json)
        cascade_factory = estimator = None
        params = None
        if stage != "r0_receive":
            params = load_params_bundle(params_path)
            cascade_factory = cascade_factory_from_params(params, calibration, 1.0 / config.frequency_hz)
            estimator = estimator_from_params(params)
            print(f"params bundle: {params_path}  flip_hold_validated_robust="
                  f"{params.get('flip_hold_validated_robust') is True}")
        # Everything a real run constructs (dynamics, FK, controller, cascade, encoder monitor, stage
        # monitors) is built NOW, before any connection, so --dry-run fails exactly where a run would.
        objs = construct_run_objects(stage, config, cascade_factory=cascade_factory, estimator=estimator)
        # Refusals that need no connection (payload, omega gate, robust-bundle gate).
        check_motion_prerequisites(
            stage, config, calibration=calibration, params_bundle=params,
            expected_payload_kg=args.expected_payload_kg,
        )
    except Exception as exc:  # noqa: BLE001 - any setup failure must be a clear message BEFORE connect
        print(f"setup failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    wrist_2 = float(config.arm_q[4])
    if min(abs(wrist_2), abs(abs(wrist_2) - np.pi)) < 0.05:
        print("WARNING: config arm_q wrist_2 is at the wrist singularity; this experiment expects wrist_2=-90 deg",
              file=sys.stderr)

    print(describe_plan(stage, config, envelope, args.duration_s, robot_ip))
    if args.dry_run:
        print(f"DRY RUN: constructed {sorted(objs)}; nothing was connected, no sensor was opened, "
              "no torque was computed.")
        return 0

    if is_motion and not args.yes:
        typed = input(f"Type MOVE to run live torque stage {stage}: ").strip()
        if typed != "MOVE":
            print("Aborted.", file=sys.stderr)
            return 2

    from hardware.direct_torque_link import UR5eDirectTorqueLink  # noqa: E402
    from hardware.link import RTDELinkError  # noqa: E402
    from hardware.pendulum_sidecar import configure_sidecar  # noqa: E402

    output_dir = args.output_dir or (
        REPO_ROOT / "outputs" / "real_pendulum" / f"{stage}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    link = UR5eDirectTorqueLink(robot_ip, frequency_hz=config.frequency_hz)
    # The cart-pole loop NEEDS the encoder: `require` refuses (from link.connect, before RTDE) if it is missing.
    # The link starts the shared reader; this sensor is a view of that SAME reader (the port opens once).
    sensor = configure_sidecar(mode="require", port=args.encoder_port).sensor()
    try:
        # SIGTERM/SIGHUP raise inside the loop so its finally runs (zero torque, stop, sensor close).
        with termination_signal_handlers():
            result = run_pendulum_osc(
                link, sensor, stage=stage, config_path=args.config, calibration=calibration,
                cascade_factory=cascade_factory, estimator=estimator, duration_s=args.duration_s,
                output_dir=output_dir, motion_opt_in=bool(args.motion_opt_in), params_path=params_path,
                dynamics=objs.get("dynamics"), fk_fn=objs["fk_fn"], params_bundle=params,
                expected_payload_kg=args.expected_payload_kg,
                payload_unverifiable_ok=args.payload_unverifiable_ok,
                tcp_offset_in_flange_m=config.tcp_offset_in_flange_m,
            )
    except KeyboardInterrupt:
        print(f"interrupted: torque zeroed and stop sent; artifacts in {output_dir}", file=sys.stderr)
        return 130
    except (RTDELinkError, ValueError) as exc:
        print(f"run failed before/while connecting: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({k: result.summary.get(k) for k in (
        "stage", "termination_reason", "ok", "success", "steps", "t_switch_s", "catch_achieved",
        "max_drive_travel_m", "max_abs_qd_radps", "would_have_tripped_log_only")}, indent=2, default=str))
    for c in result.summary["preflight"]["checks"]:
        print(f"  preflight {'OK  ' if c['ok'] else 'FAIL'} {c['name']}: {c['detail']}")
    print(f"output: {result.output_dir}")
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
