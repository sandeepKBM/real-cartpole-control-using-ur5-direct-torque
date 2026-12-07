"""Closed-loop check of the rotation-PD sign/frame fix (2026-12-07).

Goal 1 pose (ARM_Q0 with wrist_2=-90 deg, realrod asset), OSC with ``kp_rot`` overridden to
400 and a 0.3 rad/s wrist kick. Fixed formula must hold orientation < 0.02 rad with no guard;
the legacy formula (``rotation_pd_legacy_sign: true``) is clearly worse.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("pinocchio")

from controller_core.kinematics_utils import orientation_error_vec_wxyz  # noqa: E402
from simulation.ur5e_mujoco_torque import build_initial_state_and_adapter, build_mujoco_state  # noqa: E402
from tools.diagnostics import pendulum_goal1_cascade_sim as g1  # noqa: E402

CFG = ROOT / "config/ur5e_mujoco_torque_osc_tuned_friction_ff.yaml"


def _run(legacy: bool, duration_s: float = 4.0):
    rig = g1.make_rig()
    m = rig["model"]
    cfg = yaml.safe_load(open(CFG))
    c = copy.deepcopy(cfg["controller"])
    c["gains"]["kp_rot"] = 400.0
    if legacy:
        c["rotation_pd_legacy_sign"] = True
    jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in g1._JOINTS]
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    pj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "/pendulum_hinge")
    d = mujoco.MjData(m)
    d.qpos[:6] = g1.ARM_Q_W2NEG90
    d.qpos[m.jnt_qposadr[pj]] = rig["hanging_angle"]
    mujoco.mj_forward(m, d)
    s0, ad = build_initial_state_and_adapter(
        m, d, sid, jids, controller_cfg=c, transport_axis_index=0, target_x_delta=0.0,
        controller_kind="impedance", force_hold_current_pose=False, gravity_mode="gravity_comp",
        gravity_source="pinocchio", coriolis_feedforward=True, torque_limit_scale=1.0,
    )
    assert ad.controller.cfg.rotation_pd_legacy_sign is legacy  # the flag reached the controller
    assert ad.controller.cfg.kp_rot == 400.0
    x0 = float(s0.ee_pos[0])
    d.qvel[3:6] = [0.3, -0.3, 0.3]
    scratch = mujoco.MjData(m)
    max_e, guard = 0.0, None
    for k in range(int(duration_s / 0.002)):
        st = build_mujoco_state(
            m, d, site_id=sid, joint_ids=jids, time_s=k * 0.002, dt_s=0.002, target_x=x0,
            reference_quat=s0.ee_quat, gravity_scratch_data=scratch,
        )
        tau, diag = ad.step(state=st)
        max_e = max(max_e, float(np.linalg.norm(orientation_error_vec_wxyz(s0.ee_quat, st.ee_quat))))
        if not diag["safety_ok"] and guard is None:
            guard = (k * 0.002, diag["safety_reason"])
            break
        d.ctrl[:6] = tau
        mujoco.mj_step(m, d)
    return max_e, guard


@pytest.mark.slow
def test_fixed_holds_legacy_is_worse():
    e_fix, g_fix = _run(legacy=False)
    e_old, g_old = _run(legacy=True)
    assert g_fix is None, g_fix
    assert e_fix < 0.02, e_fix
    assert g_old is not None or e_old > 2.0 * e_fix, (e_old, g_old, e_fix)
