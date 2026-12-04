"""Kinematic closed-loop harness: CartesianVelocityController twist -> qd = pinv(J) xd -> Euler q.

Mirrors tools/diagnostics/ur5e_velocity_control_kinematic_sim.py (the repo's velocity-mode sim:
speedL resolved by a pseudo-inverse) but starts from an ORIENTATION-perturbed state instead of a
move. mj_jacSite's angular rows and site_xmat are both in the WORLD frame, which is the frame
speedL's twist is expressed in.
"""

from __future__ import annotations

import numpy as np


def rot_axis(axis: int, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    if axis == 0:
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)
    if axis == 1:
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def rotvec_from_matrix(R: np.ndarray) -> np.ndarray:
    ang = np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    if ang < 1e-12:
        return np.zeros(3)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2.0 * np.sin(ang))
    return ang * v


class Kin:
    def __init__(self):
        import mujoco

        from hardware.local_dynamics import LocalMujocoDynamics

        self.mj = mujoco
        self.dyn = LocalMujocoDynamics()

    def fk(self, q):
        pos, quat, jac = self.dyn.fk_and_jacobian(q)
        R = np.zeros(9)
        self.mj.mju_quat2Mat(R, quat)
        return pos, quat, R.reshape(3, 3), jac

    def perturbed_q(self, q0, axis: int, angle: float, iters: int = 60):
        """q whose pose is Rot_world(axis, angle) @ R0 at the SAME position as q0 (6D IK)."""
        p0, _, R0, _ = self.fk(q0)
        R_t = rot_axis(axis, angle) @ R0
        q = np.array(q0, dtype=np.float64)
        for _ in range(iters):
            p, _, R, J = self.fk(q)
            err = np.concatenate([p0 - p, rotvec_from_matrix(R_t @ R.T)])
            if np.linalg.norm(err) < 1e-12:
                break
            q = q + np.linalg.pinv(J) @ err
        return q


def run_loop(kin: Kin, cfg, q0, axis: int, angle: float, duration_s: float = 6.0, dt: float = 0.008):
    """Returns the (n+1, 3) history of the WORLD-frame rotation vector R_cur @ R0.T."""
    from controller_core.cartesian_velocity_controller import CartesianVelocityController

    p0, quat0, R0, _ = kin.fk(q0)
    ctrl = CartesianVelocityController(cfg)
    ctrl.reset_from_state(
        {"time": 0.0, "q": np.array(q0), "qd": np.zeros(6), "ee_pos": p0, "ee_quat": quat0, "target_x": float(p0[0])}
    )
    q = kin.perturbed_q(q0, axis, angle)
    n = int(round(duration_s / dt))
    err_hist = []
    for k in range(n + 1):
        pos, quat, R, J = kin.fk(q)
        err_hist.append(rotvec_from_matrix(R @ R0.T))
        if k == n:
            break
        st = {
            "time": k * dt,
            "q": q,
            "qd": np.zeros(6),
            "ee_pos": pos,
            "ee_quat": quat,
            "target_x": float(p0[0]),
            "target_ee_pos": p0,
            "target_ee_vel": np.zeros(3),
            "jacobian": J,
            "fk_jacobian_fn": lambda qa: kin.dyn.fk_and_jacobian(qa),
        }
        xd = ctrl.compute(st)
        q = q + dt * (np.linalg.pinv(J) @ xd)
    return np.asarray(err_hist)
