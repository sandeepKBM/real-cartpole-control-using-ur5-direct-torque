#!/usr/bin/env python3
"""Minimal RTDE control socket diagnostic (uses the same link layer as production CLIs).

Opens the CONTROL interface and streams ``directTorque(zeros)`` for 0.5 s. On a real arm zero
torque (PolyScope adds gravity) lets the arm float, so this is a motion command: it needs
``--i-understand-this-moves-the-robot``, and under the ``workspace`` guard profile of ``--config``
a closed ``controller.safety.workspace_volume`` (refused before any connection otherwise). With a
volume, the RTDE TCP must match FK(q) and the FK body points are checked every cycle; leaving the
volume stops the probe. Default robot is URSim on 127.0.0.1.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from hardware.dashboard import dashboard_command, query_remote_control  # noqa: E402
from hardware.direct_torque_link import UR5eDirectTorqueLink  # noqa: E402
from hardware.link import UR5eLink  # noqa: E402
from hardware.safety import WorkspaceVolumeRequiredError  # noqa: E402
from hardware.workspace_guard import (  # noqa: E402
    DEFAULT_REAL_CONFIG,
    WorkspaceModelMismatchError,
    load_config_dict,
    preflight_workspace,
    require_start_state_inside,
)

FREQ = 125.0


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--robot-ip", default="127.0.0.1", help="default: URSim on localhost")
    p.add_argument("--config", type=Path, default=DEFAULT_REAL_CONFIG,
                   help="guard_profile / workspace_volume / pendulum: section for the workspace gate")
    p.add_argument("--i-understand-this-moves-the-robot", dest="motion_opt_in", action="store_true",
                   help="required: the control part streams directTorque(zeros)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if not args.motion_opt_in:
        print("Refusing: pass --i-understand-this-moves-the-robot (this opens control and streams directTorque).",
              file=sys.stderr)
        return 2
    try:
        workspace = preflight_workspace(
            entry_point="tools/_rtde_control_probe.py", cfg=load_config_dict(args.config), config_path=args.config
        )
    except WorkspaceVolumeRequiredError as exc:
        print(f"[BLOCKED] {exc}", file=sys.stderr)
        return 2
    robot_ip = args.robot_ip

    print("dashboard:")
    for cmd in ("robotmode", "is in remote control", "get operational mode", "safetymode", "programstate"):
        print(f"  {cmd}: {dashboard_command(robot_ip, cmd)}")
    print("  query_remote_control:", query_remote_control(robot_ip))

    print("\nTrying UR5eLink receive-only...")
    recv_link = UR5eLink(robot_ip, FREQ)
    try:
        recv_link.connect(with_control=False)
        st = recv_link.read_state()
        print(f"  receive OK q0={st.q[0]:.4f} tcp_x={st.tcp_pose[0]:.4f}")
    except Exception as exc:
        print("  receive FAILED:", exc)
        return 1
    finally:
        recv_link.disconnect()

    print("\nTrying UR5eDirectTorqueLink (control + directTorque)...")
    link = UR5eDirectTorqueLink(robot_ip, frequency_hz=FREQ)
    try:
        link.connect()
        st = link.read_state()
        require_start_state_inside(workspace, st.q, st.tcp_pose, entry_point="tools/_rtde_control_probe.py")
        print(f"  control OK q0={st.q[0]:.4f}")
        deadline = time.monotonic() + 0.5
        while time.monotonic() < deadline:
            if workspace.active:
                ws = workspace.volume.check(workspace.model.point_set(link.read_state().q))
                if not ws.ok:
                    print(f"  STOPPED: {ws.reason}")
                    return 1
            link.direct_torque([0.0] * 6, friction_comp=True)
            time.sleep(0.008)
        print("  directTorque(zeros) held for 0.5 s")
    except (WorkspaceVolumeRequiredError, WorkspaceModelMismatchError) as exc:
        print(f"  REFUSED: {exc}")
        return 1
    except Exception as exc:
        print("  control FAILED:", exc)
        return 1
    finally:
        link.safe_stop("probe_complete")

    print("\nRTDE CONTROL PROBE OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
