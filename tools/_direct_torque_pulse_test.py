#!/usr/bin/env python3
"""Apply a visible joint torque pulse to verify URSim physics responds.

15 Nm on shoulder_lift for 1 s: on a REAL arm this moves it. Gated: needs
``--i-understand-this-moves-the-robot``, and under the ``workspace`` guard profile of ``--config``
a closed ``controller.safety.workspace_volume`` (refused before any connection otherwise). With a
volume, the RTDE TCP must match FK(q) and every cycle reads the state and checks the FK body
points; leaving the volume ends the pulse. Default robot is URSim on 127.0.0.1.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from hardware.direct_torque_link import UR5eDirectTorqueLink  # noqa: E402
from hardware.safety import WorkspaceVolumeRequiredError  # noqa: E402
from hardware.workspace_guard import (  # noqa: E402
    DEFAULT_REAL_CONFIG,
    WorkspaceModelMismatchError,
    load_config_dict,
    preflight_workspace,
    require_start_state_inside,
)

FREQ = 500.0
DT = 1.0 / FREQ


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--robot-ip", default="127.0.0.1", help="default: URSim on localhost")
    p.add_argument("--config", type=Path, default=DEFAULT_REAL_CONFIG,
                   help="guard_profile / workspace_volume / pendulum: section for the workspace gate")
    p.add_argument("--i-understand-this-moves-the-robot", dest="motion_opt_in", action="store_true",
                   help="required: sends a 15 Nm shoulder torque pulse")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if not args.motion_opt_in:
        print("Refusing: pass --i-understand-this-moves-the-robot (15 Nm directTorque pulse).", file=sys.stderr)
        return 2
    try:
        workspace = preflight_workspace(
            entry_point="tools/_direct_torque_pulse_test.py", cfg=load_config_dict(args.config), config_path=args.config
        )
    except WorkspaceVolumeRequiredError as exc:
        print(f"[BLOCKED] {exc}", file=sys.stderr)
        return 2

    link = UR5eDirectTorqueLink(args.robot_ip, frequency_hz=FREQ)
    link.connect()
    try:
        s0 = link.read_state()
        try:
            require_start_state_inside(workspace, s0.q, s0.tcp_pose, entry_point="tools/_direct_torque_pulse_test.py")
        except (WorkspaceVolumeRequiredError, WorkspaceModelMismatchError) as exc:
            print(f"REFUSED: {exc}")
            return 1
        q0 = np.asarray(s0.q, dtype=float).copy()
        print("q0:", np.round(q0, 4).tolist())

        tau = np.zeros(6)
        tau[1] = 15.0  # shoulder pitch, Nm
        for friction_comp in (True, False):
            print(f"\nfriction_comp={friction_comp}: tau[1]=15 Nm for 1.0 s")
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                if workspace.active:
                    ws = workspace.volume.check(workspace.model.point_set(link.read_state().q))
                    if not ws.ok:
                        print(f"  STOPPED: {ws.reason}")
                        return 1
                link.direct_torque(tau, friction_comp=friction_comp)
                time.sleep(DT)
            s1 = link.read_state()
            dq = np.asarray(s1.q, dtype=float) - q0
            print("  max_abs_dq:", float(np.max(np.abs(dq))))
            if float(np.max(np.abs(dq))) > 1e-4:
                return 0
        print("\nNo joint motion detected. On URSim this is expected: direct_torque has no effect.")
        return 1
    finally:
        link.safe_stop("pulse_done")


if __name__ == "__main__":
    raise SystemExit(main())
