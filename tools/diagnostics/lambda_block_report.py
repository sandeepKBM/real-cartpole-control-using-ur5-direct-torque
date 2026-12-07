"""Report Lambda, nullspace leak and the behaviour-preserving gain rescale for
per-block Lambda regularization (controller.lambda_regularization_mode).

At a pose it builds A = J M^-1 J^T from the composed Goal-1 model (arm
inertia + pendulum, exactly what ``build_mujoco_state`` hands the controller)
and compares three Lambdas: scalar eps (today), per_block, and the true A^-1.

``rescale``: for a source config and a pose it prints, per axis,
G_old_ii = (A Lambda_old)_ii and G_new_ii = (A Lambda_new)_ii, the realized
task acceleration per unit commanded, and the factor G_old/G_new that keeps
kp*G and kd*G (hence the diagonal omega_n and zeta) unchanged.

Offline only: MuJoCo + numpy.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from controller_core.x_axis_cartesian_impedance import CartesianImpedanceConfig  # noqa: E402
from simulation.ur5e_mujoco_torque import build_mujoco_state  # noqa: E402
from simulation.ur5e_pendulum_compose import (  # noqa: E402
    REALROD_PENDULUM_XML,
    compose_ur5e_pendulum_model,
)

ARM_Q_W2NEG90 = (-2.3688, -2.1801, -1.8838, -0.7962, -1.5707963, 0.0206)
ARM_Q0 = (-2.3688, -2.1801, -1.8838, -0.7962, 0.004714693, 0.0206)
JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
          "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]


def jacobian_and_mass(arm_q) -> tuple[np.ndarray, np.ndarray]:
    model = compose_ur5e_pendulum_model(pendulum_xml=str(REALROD_PENDULUM_XML))
    data = mujoco.MjData(model)
    data.qpos[:6] = np.asarray(arm_q, dtype=np.float64)
    mujoco.mj_forward(model, data)
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINTS]
    st = build_mujoco_state(model, data, site_id=site_id, joint_ids=joint_ids,
                            time_s=0.0, dt_s=0.002, target_x=0.0)
    d = st.as_robot_state()
    return np.asarray(d["jacobian"], dtype=np.float64), np.asarray(d["mass_matrix"], dtype=np.float64).reshape(6, 6)


def a_matrix(arm_q) -> np.ndarray:
    jac, m = jacobian_and_mass(arm_q)
    return jac @ np.linalg.inv(m) @ jac.T


def block_eps(a: np.ndarray, ratio: float, floor: float, ceiling: float = 0.1) -> np.ndarray:
    eps = np.empty(6)
    for sl in (slice(0, 3), slice(3, 6)):
        eps[sl] = min(max(ratio * max(float(np.max(np.linalg.eigvalsh(a[sl, sl]))), 0.0), floor), ceiling)
    return eps


def lam_scalar(a: np.ndarray, eps: float) -> np.ndarray:
    return np.linalg.inv(a + eps * np.eye(6))


def lam_block(a: np.ndarray, ratio: float = 0.01, floor: float = 1.0e-4) -> np.ndarray:
    return np.linalg.inv(a + np.diag(block_eps(a, ratio, floor)))


def realized_diag(a: np.ndarray, lam: np.ndarray, diagonal: bool) -> np.ndarray:
    lw = np.diag(np.diag(lam)) if diagonal else lam
    return np.diag(a @ lw)


def leak_spectral(a: np.ndarray, eps_vec: np.ndarray, sl: slice) -> float:
    """Spectral norm of the leak operator eps(A+eps)^-1 restricted to a block's rows."""
    leak = np.diag(eps_vec) @ np.linalg.inv(a + np.diag(eps_vec))
    return float(np.linalg.norm(leak[sl, sl], 2))


def pose_report(name: str, arm_q, eps_scalar: float = 0.1, ratio: float = 0.01, floor: float = 1.0e-4) -> dict:
    jac, _ = jacobian_and_mass(arm_q)
    a = a_matrix(arm_q)
    out = {"pose": name, "cond_J": float(np.linalg.cond(jac)), "eig_A": np.sort(np.linalg.eigvalsh(a)).tolist()}
    eig_t = np.linalg.eigvalsh(a[:3, :3]); eig_r = np.linalg.eigvalsh(a[3:, 3:])
    out["eig_A_trans"] = eig_t.tolist(); out["eig_A_rot"] = eig_r.tolist()
    es = np.full(6, eps_scalar); eb = block_eps(a, ratio, floor)
    out["eps_block"] = eb.tolist()
    lt = np.linalg.inv(a) if np.linalg.cond(a) < 1e12 else None
    ls, lb = lam_scalar(a, eps_scalar), lam_block(a, ratio, floor)
    out["Lambda_diag_scalar"] = np.diag(ls).tolist()
    out["Lambda_diag_block"] = np.diag(lb).tolist()
    out["Lambda_diag_true"] = None if lt is None else np.diag(lt).tolist()
    out["max_Lambda_diag_scalar"] = float(np.max(np.diag(ls)))
    out["max_Lambda_diag_block"] = float(np.max(np.diag(lb)))
    out["leak_trans_scalar"] = leak_spectral(a, es, slice(0, 3))
    out["leak_trans_block"] = leak_spectral(a, eb, slice(0, 3))
    out["leak_rot_scalar"] = leak_spectral(a, es, slice(3, 6))
    out["leak_rot_block"] = leak_spectral(a, eb, slice(3, 6))
    out["G_diag_scalar"] = realized_diag(a, ls, False).tolist()
    out["G_diag_block"] = realized_diag(a, lb, False).tolist()
    return out


AXES = ["x", "y", "z", "rx", "ry", "rz"]


def linear_closed_loop(jac, m, gains, lam_w, lam_ns, kpost, kdpost, kdj):
    """Linearized task-space closed loop about the pose (J square and invertible there):
        xddot = -S (x - x_ref) - D xdot
    S, D include the wrench path (G_w = A Lambda_w), the nullspace-PROJECTED posture PD
    leak (I - A Lambda_ns) J M^-1 K J^-1, and the unprojected joint damping J M^-1 kdj J^-1.
    ``gains`` is the 6-vector (kp) and (kd) per task row.
    """
    minv = np.linalg.inv(m); jinv = np.linalg.inv(jac); a = jac @ minv @ jac.T
    g = a @ lam_w
    leak_op = jac @ minv - a @ lam_ns @ jac @ minv          # (I - A Lns) J M^-1
    s_lk = leak_op @ (kpost * np.eye(6)) @ jinv
    d_lk = leak_op @ (kdpost * np.eye(6)) @ jinv
    d_j = jac @ minv @ (kdj * np.eye(6)) @ jinv
    kp, kd = np.diag(gains["kp"]), np.diag(gains["kd"])
    return {"S": g @ kp + s_lk, "D": g @ kd + d_lk + d_j, "G": g, "S_leak": s_lk, "D_leak": d_lk, "D_joint": d_j}


def rescale(config_path: Path, arm_q, ratio: float, floor: float, scope: str = "both", match: str = "forcing") -> dict:
    """New gains so the linearized translational loop keeps the source's forcing gain G*kp and its
    TOTAL damping D (wrench + posture-leak + joint damping). The scalar-eps posture leak (stiffness
    toward q_rest, plus damping) is removed by per_block, so the total stiffness is a few % softer
    and the DC shortfall toward the reference vanishes; everything a reference excites is kept."""
    raw = yaml.safe_load(config_path.read_text())
    ctrl = raw["controller"]
    cfg = CartesianImpedanceConfig.from_controller_yaml_section(ctrl)
    eps = float(cfg.lambda_regularization)
    diagonal = bool(cfg.lambda_diagonal_shaping)
    jac, m = jacobian_and_mass(arm_q)
    a = jac @ np.linalg.inv(m) @ jac.T
    lam_old, lam_blk = lam_scalar(a, eps), lam_block(a, ratio, floor)
    lam_new = lam_blk if scope in ("both", "wrench") else lam_old      # wrench-path Lambda
    lam_ns_new = lam_blk if scope in ("both", "projector") else lam_old  # projector Lambda
    lw_old = np.diag(np.diag(lam_old)) if diagonal else lam_old
    lw_new = np.diag(np.diag(lam_new)) if diagonal else lam_new
    gains = ctrl["gains"]
    kp_old = np.array([gains["kp_x"], gains["kp_y"], gains["kp_z"], gains["kp_rot"], gains["kp_rot"], gains["kp_rot"]], float)
    kd_old = np.array([gains["kd_x"], gains["kd_y"], gains["kd_z"], gains["kd_rot"], gains["kd_rot"], gains["kd_rot"]], float)
    kpost, kdpost, kdj = float(gains["kp_posture"]), float(gains["kd_posture"]), float(gains["kd_joint"])
    old = linear_closed_loop(jac, m, {"kp": kp_old, "kd": kd_old}, lw_old, lam_old, kpost, kdpost, kdj)
    # Unknown new gains enter linearly: S_new_ii = G_new_ii*kp_i + S_leak_new_ii (same for D).
    zero = np.zeros(6)
    base = linear_closed_loop(jac, m, {"kp": zero, "kd": zero}, lw_new, lam_ns_new, kpost, kdpost, kdj)
    g_new = np.diag(base["G"])
    # Stiffness: match the FORCING gain G*kp (what a step/ramp reference excites). The posture leak is a
    # pull toward q_rest (not toward x_ref); it is removed by per_block, so total stiffness is ~3-8% softer
    # and the DC shortfall toward the reference disappears. Damping: match TOTAL D (leak damping + joint damping).
    if match == "forcing":
        kp_new = np.diag(old["G"]) * kp_old / g_new
    elif match == "total":     # match the TOTAL stiffness S too (leak included)
        kp_new = (np.diag(old["S"]) - np.diag(base["S"])) / g_new
    else:
        raise ValueError(match)
    kd_new = (np.diag(old["D"]) - np.diag(base["D"])) / g_new
    # kp_rot/kd_rot are ONE scalar for three axes: mean of the per-axis solutions.
    kp_rot, kd_rot = float(np.mean(kp_new[3:])), float(np.mean(kd_new[3:]))
    if float(gains["kp_rot"]) == 0.0:
        kp_rot = 0.0   # source deliberately has no rotational stiffness (singular-pose instability note)
    new = {"kp_x": kp_new[0], "kd_x": kd_new[0], "kp_y": kp_new[1], "kd_y": kd_new[1],
           "kp_z": kp_new[2], "kd_z": kd_new[2], "kp_rot": kp_rot, "kd_rot": kd_rot}
    new = {k: float(v) for k, v in new.items()}
    if scope == "projector" and match == "forcing":
        # The wrench law is bit-identical to scalar mode, so no gain's meaning moves: copy the gains.
        new = {k: float(gains[k]) for k in new}
    chk = linear_closed_loop(jac, m, {"kp": np.array([new["kp_x"], new["kp_y"], new["kp_z"]] + [kp_rot] * 3),
                                      "kd": np.array([new["kd_x"], new["kd_y"], new["kd_z"]] + [kd_rot] * 3)},
                             lw_new, lam_ns_new, kpost, kdpost, kdj)
    res = {"config": str(config_path), "scope": scope, "match": match, "eps_scalar": eps, "diagonal_shaping": diagonal,
           "G_old": dict(zip(AXES, np.diag(old["G"]).tolist())), "G_new": dict(zip(AXES, g_new.tolist())),
           "S_leak_old_diag": dict(zip(AXES, np.diag(old["S_leak"]).tolist())),
           "S_leak_new_diag": dict(zip(AXES, np.diag(base["S_leak"]).tolist())),
           "D_leak_old_diag": dict(zip(AXES, np.diag(old["D_leak"]).tolist())),
           "D_leak_new_diag": dict(zip(AXES, np.diag(base["D_leak"]).tolist())),
           "S_old_diag": dict(zip(AXES, np.diag(old["S"]).tolist())), "S_new_diag": dict(zip(AXES, np.diag(chk["S"]).tolist())),
           "D_old_diag": dict(zip(AXES, np.diag(old["D"]).tolist())), "D_new_diag": dict(zip(AXES, np.diag(chk["D"]).tolist())),
           "rot_axis_spread_kp": [float(kp_new[3:].min()), float(kp_new[3:].max())],
           "rot_axis_spread_kd": [float(kd_new[3:].min()), float(kd_new[3:].max())],
           "new_gains": new, "old_gains": {k: float(gains[k]) for k in new}}
    cl = {}
    for ax, i in (("x", 0), ("y", 1), ("z", 2)):
        for tag, mats in (("old", old), ("new", chk)):
            sii, dii = mats["S"][i, i], mats["D"][i, i]
            cl[f"{ax}_{tag}"] = {"omega_n": float(np.sqrt(sii)), "zeta": float(dii / (2 * np.sqrt(sii)))}
    res["closed_loop_diag"] = cl
    off_old = float(np.max(np.abs(old["S"][:3, :3] - np.diag(np.diag(old["S"][:3, :3])))))
    off_new = float(np.max(np.abs(chk["S"][:3, :3] - np.diag(np.diag(chk["S"][:3, :3])))))
    res["max_offdiag_S_trans_old_new"] = [off_old, off_new]
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ratio", type=float, default=0.01)
    ap.add_argument("--floor", type=float, default=1.0e-4)
    ap.add_argument("--rescale", nargs="*", default=[], help="config paths")
    ap.add_argument("--scopes", nargs="+", default=["projector", "both"], choices=["projector", "wrench", "both"])
    ap.add_argument("--match", choices=["forcing", "total"], default="forcing")
    ap.add_argument("--pose", choices=["goal1", "arm_q0"], default="goal1")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    result = {"poses": [pose_report("goal1_w2_-90", ARM_Q_W2NEG90, ratio=args.ratio, floor=args.floor),
                        pose_report("ARM_Q0_singular", ARM_Q0, ratio=args.ratio, floor=args.floor)],
              "rescale": [rescale(Path(p), ARM_Q_W2NEG90 if args.pose == "goal1" else ARM_Q0, args.ratio, args.floor, sc, args.match)
                          for p in args.rescale for sc in args.scopes]}
    txt = json.dumps(result, indent=1)
    if args.out:
        args.out.write_text(txt)
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
