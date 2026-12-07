"""Step response of world-X at the Goal 1 start pose, two controller configs side by side.

Holds the arm (pendulum hanging, pinned still by a heavy-friction-free rig is NOT used:
the real composed model is used as is) then steps ``target_x`` by +-dx at t=0 and logs x(t).
Reports 10-90 rise time, overshoot, settling (2%), peak |y|,|z| deviation, final error.
Both signs of dx are run (CLAUDE.md section 7). Offline MuJoCo only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from simulation.ur5e_mujoco_torque import build_initial_state_and_adapter, build_mujoco_state  # noqa: E402
from simulation.ur5e_pendulum_compose import REALROD_PENDULUM_XML, compose_ur5e_pendulum_model  # noqa: E402
from tools.diagnostics.pendulum_flip_catch_hold import ARM_Q_W2NEG90  # noqa: E402
from tools.diagnostics.pendulum_swingup_energy_shaping import (  # noqa: E402
    CONTROL_DT, load_config, resolve_equilibria,
)

JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
          "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]


def step_response(config_path: Path, dx: float, duration_s: float = 3.0, controller_kind: str = "impedance",
                  move_s: float = 0.0) -> dict:
    model = compose_ur5e_pendulum_model(pendulum_xml=str(REALROD_PENDULUM_XML))
    config = load_config(config_path)
    arm_q = np.asarray(ARM_Q_W2NEG90, dtype=np.float64)
    hanging, _ = resolve_equilibria(model, arm_q)
    data = mujoco.MjData(model)
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINTS]
    pend_j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "/pendulum_hinge")
    if pend_j >= 0:
        data.qpos[int(model.jnt_qposadr[pend_j])] = hanging
    data.qpos[:6] = arm_q
    mujoco.mj_forward(model, data)
    state0, adapter = build_initial_state_and_adapter(
        model, data, site_id, joint_ids, controller_cfg=config["controller"], transport_axis_index=0,
        target_x_delta=0.0, controller_kind=controller_kind, force_hold_current_pose=False,
        gravity_mode=config["mujoco"].get("gravity_mode", "gravity_comp"),
        gravity_source=config["mujoco"].get("gravity_source", "pinocchio"),
        coriolis_feedforward=bool(config["mujoco"].get("coriolis_feedforward", True)),
        torque_limit_scale=1.0)
    p0 = np.array(state0.ee_pos, dtype=np.float64)
    n = int(duration_s / CONTROL_DT)
    xs, ys, zs, ts = [], [], [], []
    guard = None
    for k in range(n):
        t = k * CONTROL_DT
        if move_s > 0.0:   # min-jerk transport over move_s, then hold
            u = min(t / move_s, 1.0)
            sx = 10 * u**3 - 15 * u**4 + 6 * u**5
            sv = (30 * u**2 - 60 * u**3 + 30 * u**4) / move_s if u < 1.0 else 0.0
            tx, tv = float(p0[0] + dx * sx), float(dx * sv)
        else:
            tx, tv = float(p0[0] + dx), 0.0
        st = build_mujoco_state(model, data, site_id=site_id, joint_ids=joint_ids, time_s=t, dt_s=CONTROL_DT,
                                target_x=tx, target_x_vel=tv, target_x_accel=0.0,
                                reference_quat=state0.ee_quat, transport_axis_index=0, gravity_compensation=True)
        tau, diag = adapter.step(state=st)
        if not bool(diag.get("safety_ok", True)):
            guard = str(diag.get("safety_reason", "")); break
        data.ctrl[:6] = np.asarray(tau, dtype=np.float64).reshape(6)
        mujoco.mj_step(model, data)
        e = data.site_xpos[site_id]
        ts.append(t); xs.append(float(e[0] - p0[0])); ys.append(float(e[1] - p0[1])); zs.append(float(e[2] - p0[2]))
    ts = np.array(ts); xs = np.array(xs)
    frac = xs / dx
    def first(th):
        idx = np.nonzero(frac >= th)[0]
        return float(ts[idx[0]]) if idx.size else None
    t10, t90 = first(0.1), first(0.9)
    out_of_band = np.nonzero(np.abs(frac - 1.0) > 0.02)[0]
    return {
        "config": config_path.name, "dx": dx, "guard": guard,
        "rise_10_90_s": None if (t10 is None or t90 is None) else t90 - t10,
        "t90_s": t90, "overshoot_frac": float(max(frac.max() - 1.0, 0.0)),
        "move_s": move_s,
        "settle_2pct_s": float(ts[out_of_band[-1]]) if out_of_band.size else 0.0,
        "peak_abs_y_m": float(np.max(np.abs(ys))), "peak_abs_z_m": float(np.max(np.abs(zs))),
        "final_err_frac": float(1.0 - frac[-1]),
        "x_at": {f"{tt:.2f}s": float(frac[int(tt / CONTROL_DT)]) for tt in (0.1, 0.2, 0.3, 0.5, 1.0, 2.0) if int(tt / CONTROL_DT) < len(frac)},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--configs", type=Path, nargs="+", required=True)
    ap.add_argument("--dx", type=float, nargs="+", default=[0.02, -0.02])
    ap.add_argument("--duration-s", type=float, default=3.0)
    ap.add_argument("--move-s", type=float, default=0.0, help=">0: min-jerk transport of this duration instead of a step")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    rows = [step_response(c, dx, a.duration_s, move_s=a.move_s) for c in a.configs for dx in a.dx]
    txt = json.dumps(rows, indent=1)
    if a.out:
        a.out.write_text(txt)
    for r in rows:
        print(r["config"], f"dx={r['dx']:+.3f}", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k not in ("config", "dx", "x_at")})
        print("   x/dx at", {k: round(v, 3) for k, v in r["x_at"].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
