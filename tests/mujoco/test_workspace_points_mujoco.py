"""MuJoCo truth for controller_core.workspace_points (review WP-S C1/C3, Do item 1):
FK frames, the pendulum tip vs ``pendulum_tip_site`` (< 2 mm), and ball coverage of every
visual mesh vertex / pendulum geom."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from controller_core.workspace_points import (  # noqa: E402
    DEFAULT_UR5E_MJCF,
    PendulumGeometry,
    UR5eForwardKinematics,
    WorkspacePointModel,
)
from simulation.ur5e_pendulum_compose import REALROD_PENDULUM_XML, compose_ur5e_pendulum_model  # noqa: E402

GOAL1_Q = np.array([-2.3688, -2.1801, -1.8838, -0.7962, -1.5707963, 0.0206])


@pytest.fixture(scope="module")
def rig():
    m = compose_ur5e_pendulum_model(pendulum_xml=str(REALROD_PENDULUM_XML))
    d = mujoco.MjData(m)
    hinge = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "/pendulum_hinge")
    return {"m": m, "d": d, "hinge_adr": int(m.jnt_qposadr[hinge]),
            "tip": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "/pendulum_tip_site"),
            "pm": WorkspacePointModel(pendulum=PendulumGeometry())}


def _poses(n, seed=0):
    rng = np.random.default_rng(seed)
    return [GOAL1_Q] + [rng.uniform(-np.pi, np.pi, 6) for _ in range(n)]


def _forward(rig, q, th=0.0):
    m, d = rig["m"], rig["d"]
    d.qpos[:] = 0.0
    d.qpos[:6] = q
    d.qpos[rig["hinge_adr"]] = th
    mujoco.mj_forward(m, d)
    return m, d


def test_fk_frames_match_mujoco_on_the_bare_arm_model():
    m = mujoco.MjModel.from_xml_path(str(DEFAULT_UR5E_MJCF))
    d = mujoco.MjData(m)
    fk = UR5eForwardKinematics()
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    for q in _poses(20):
        d.qpos[:6] = q
        mujoco.mj_forward(m, d)
        fr = fk.frames(q)
        for name in fk.frame_names:
            if name == "flange":
                p_mj, R_mj = d.site_xpos[site], d.site_xmat[site].reshape(3, 3)
            else:
                b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
                p_mj, R_mj = d.xpos[b], d.xmat[b].reshape(3, 3)
            assert np.allclose(fr[name][0], p_mj, atol=1e-9), name
            assert np.allclose(fr[name][1], R_mj, atol=1e-9), name


def test_pendulum_tip_matches_mujoco_site_within_2mm_over_theta_and_random_poses(rig):
    worst = 0.0
    for q in _poses(15, seed=1):
        for th in np.linspace(-np.pi, np.pi, 19):
            _, d = _forward(rig, q, th)
            tip = rig["pm"].point_set(q, th).get("pendulum_tip")
            worst = max(worst, float(np.linalg.norm(tip - d.site_xpos[rig["tip"]])))
    assert worst < 2e-3, worst


def _hull_excess(v, a, ra, b, rb, n=401):
    """Max over vertices of the distance outside the convex hull of balls (a, ra) and (b, rb):
    hull = union over t of the ball (a + t (b - a), ra + t (rb - ra))."""
    t = np.linspace(0.0, 1.0, n)
    c = a[None, :] + t[:, None] * (b - a)[None, :]
    r = ra + t * (rb - ra)
    dist = np.linalg.norm(v[:, None, :] - c[None, :, :], axis=2) - r[None, :]
    return dist.min(axis=1)


def _mesh_vertices_world(m, d, body):
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
    out = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != b or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = m.geom_dataid[g]
        a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        out.append(d.geom_xpos[g] + m.mesh_vert[a:a + n] @ d.geom_xmat[g].reshape(3, 3).T)
    return np.vstack(out)


def _cylinder_surface_world(m, d, body, n=24):
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
    g = next(i for i in range(m.ngeom) if m.geom_bodyid[i] == b and m.geom_type[i] == mujoco.mjtGeom.mjGEOM_CYLINDER)
    r, h = m.geom_size[g][0], m.geom_size[g][1]
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = np.array([[r * math.cos(a), r * math.sin(a), z] for a in ang for z in (-h, 0.0, h)])
    return d.geom_xpos[g] + pts @ d.geom_xmat[g].reshape(3, 3).T


COVER = {   # link -> ball pair whose convex hull must contain every visual vertex of that link
    "upper_arm_link": ("upper_arm_shoulder", "upper_arm_elbow"),
    "forearm_link": ("forearm_elbow", "forearm_wrist"),
    "wrist_1_link": ("wrist_1_inner", "wrist_1_outer"),
    "wrist_2_link": ("wrist_2_inner", "wrist_2_outer"),
    "wrist_3_link": ("wrist_3_inner", "flange"),
    "/pendulum_mount": ("flange", "pendulum_hub_root"),
}


@pytest.mark.parametrize("seed", [0, 1])
def test_balls_cover_every_visual_vertex_and_the_pendulum(rig, seed):
    """C3: with a CONVEX volume, both balls of a pair inside => their hull inside => the link inside."""
    report = {}
    for q in _poses(4, seed=seed):
        th = float(np.random.default_rng(seed).uniform(-np.pi, np.pi))
        m, d = _forward(rig, q, th)
        ps = rig["pm"].point_set(q, th)
        ball = {n: (ps.positions[i], float(ps.radii[i])) for i, n in enumerate(ps.names)}
        for link, (a, b) in COVER.items():
            ex = _hull_excess(_mesh_vertices_world(m, d, link), *ball[a], *ball[b]).max()
            report[link] = max(report.get(link, -1.0), float(ex))
        ex = _hull_excess(_cylinder_surface_world(m, d, "/pendulum_hub"), *ball["pendulum_hub_root"],
                          *ball["pendulum_hub_end"]).max()
        report["hub"] = max(report.get("hub", -1.0), float(ex))
        ex = _hull_excess(_cylinder_surface_world(m, d, "/pendulum_rod"), *ball["pendulum_hub_end"],
                          *ball["pendulum_tip"]).max()
        report["rod"] = max(report.get("rod", -1.0), float(ex))
    assert all(v <= 1e-6 for v in report.values()), report


def test_sweep_ball_covers_the_rod_at_every_angle(rig):
    q = GOAL1_Q
    ps = rig["pm"].point_set(q, None)
    c, r = ps.get("pendulum_sweep"), float(ps.radii[-1])
    for th in np.linspace(-np.pi, np.pi, 73):
        m, d = _forward(rig, q, th)
        pts = _cylinder_surface_world(m, d, "/pendulum_rod")
        assert np.max(np.linalg.norm(pts - c, axis=1)) <= r + 1e-9
