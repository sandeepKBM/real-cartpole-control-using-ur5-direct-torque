"""Line frame helper (controller_core/line_frame.py): numpy-only checks."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from controller_core.kinematics_utils import quat_to_rotmat, rotvec_to_quat_wxyz  # noqa: E402
from controller_core.line_frame import (  # noqa: E402
    LineFrame,
    line_frame_from_section,
    reach_heading_rad,
    rot_z,
)

RNG = np.random.default_rng(7)


def _rotvec_to_matrix(rv):
    return quat_to_rotmat(rotvec_to_quat_wxyz(np.asarray(rv, dtype=float)))


def test_identity_at_zero_heading():
    lf = LineFrame(0.0)
    p = RNG.normal(size=3)
    assert np.array_equal(lf.R, np.eye(3))
    assert np.array_equal(lf.pos_to_line(p), p)
    assert np.array_equal(lf.vec_to_base(p), p)
    q = rotvec_to_quat_wxyz([0.3, -0.2, 0.5])
    assert np.allclose(lf.quat_to_line(q), q, atol=1e-15)
    pose = np.concatenate([p, [0.3, -0.2, 0.5]])
    assert np.allclose(lf.rotvec_pose_to_line(pose), pose, atol=1e-12)
    jac = RNG.normal(size=(6, 6))
    assert np.array_equal(lf.jacobian_to_line(jac), jac)


@pytest.mark.parametrize("heading", [0.4, -2.3688, 3.0, -0.001])
def test_round_trips(heading):
    lf = LineFrame(heading)
    p = RNG.normal(size=3)
    assert np.allclose(lf.vec_to_base(lf.pos_to_line(p)), p, atol=1e-14)
    xd = RNG.normal(size=6)
    assert np.allclose(lf.twist_to_base(lf.twist_to_line(xd)), xd, atol=1e-14)
    # line X axis expressed in base is (cos, sin, 0)
    assert np.allclose(lf.vec_to_base([1.0, 0.0, 0.0]), [math.cos(heading), math.sin(heading), 0.0], atol=1e-15)
    # a point on the heading ray has zero line-Y/Z
    on_ray = 0.37 * np.array([math.cos(heading), math.sin(heading), 0.0]) + np.array([0, 0, 0.2])
    line = lf.pos_to_line(on_ray)
    assert line[0] == pytest.approx(0.37) and abs(line[1]) < 1e-15 and line[2] == pytest.approx(0.2)


@pytest.mark.parametrize("heading", [0.9, -2.3688])
def test_quaternion_and_rotvec_pose_are_R_T_times_ee(heading):
    lf = LineFrame(heading)
    rv = np.array([0.4, -1.1, 0.7])
    r_ee = _rotvec_to_matrix(rv)
    expect = rot_z(heading).T @ r_ee
    assert np.allclose(quat_to_rotmat(lf.quat_to_line(rotvec_to_quat_wxyz(rv))), expect, atol=1e-12)
    pose = np.concatenate([[0.1, -0.5, 0.3], rv])
    out = lf.rotvec_pose_to_line(pose)
    assert np.allclose(out[:3], rot_z(heading).T @ pose[:3], atol=1e-14)
    assert np.allclose(_rotvec_to_matrix(out[3:]), expect, atol=1e-10)


def test_jacobian_blocks_both_rotated_and_twist_consistent():
    lf = LineFrame(-2.3688)
    jac = RNG.normal(size=(6, 6))
    qd = RNG.normal(size=6)
    jl = lf.jacobian_to_line(jac)
    assert np.allclose(jl[:3], lf.R.T @ jac[:3]) and np.allclose(jl[3:], lf.R.T @ jac[3:])
    assert np.allclose(jl @ qd, lf.twist_to_line(jac @ qd), atol=1e-13)
    with pytest.raises(ValueError):
        lf.jacobian_to_line(np.zeros((3, 6)))


def test_reach_heading_sign_and_hint():
    # lift axis (-sin h, cos h, 0) <-> reach (cos h, sin h): cross(z, axis) = (-cos h .. check numerically
    h = 0.8
    axis = np.array([-math.sin(h), math.cos(h), 0.0])
    d = np.cross([0, 0, 1.0], axis)  # = (-cos h, -sin h, 0): the INWARD direction for this axis sign
    assert reach_heading_rad(axis) == pytest.approx(math.atan2(d[1], d[0]))
    outward = np.array([math.cos(h), math.sin(h)]) * 0.5
    assert reach_heading_rad(axis, outward) == pytest.approx(h)  # hint flips it outward
    assert reach_heading_rad(-axis, outward) == pytest.approx(h)  # either axis sign gives the same outward heading
    with pytest.raises(ValueError):
        reach_heading_rad([0.0, 0.0, 1.0])
    with pytest.raises(ValueError):
        reach_heading_rad(axis, [0.01, 0.0])


def test_section_parsing_defaults_off_and_refuses_unknown_keys():
    assert line_frame_from_section(None)[0] is None
    assert line_frame_from_section({})[0] is None
    frame, rec = line_frame_from_section({"enabled": False, "heading": 30})
    assert frame is None and rec["enabled"] is False and rec["source"] == "off"
    frame, rec = line_frame_from_section({"enabled": True, "heading": 90.0})
    assert frame.heading_rad == pytest.approx(math.pi / 2)
    assert rec == {"enabled": True, "heading_rad": pytest.approx(math.pi / 2), "heading_deg": pytest.approx(90.0),
                   "source": "degrees"}
    axis = np.array([-0.6981374, 0.71596381, 0.0])
    frame, rec = line_frame_from_section({"enabled": True, "heading": "start_reach"}, axis, [-0.5, -0.3])
    assert rec["source"] == "start_reach" and frame.heading_rad == pytest.approx(rec["heading_rad"])
    assert rec["heading_deg"] == pytest.approx(math.degrees(rec["heading_rad"]))
    with pytest.raises(ValueError, match="unknown controller.line_frame keys"):
        line_frame_from_section({"enabled": True, "headng": 3})
    with pytest.raises(ValueError):
        line_frame_from_section({"enabled": "yes"})
    with pytest.raises(ValueError):
        line_frame_from_section({"enabled": True, "heading": "sideways"})
    with pytest.raises(ValueError):
        line_frame_from_section({"enabled": True, "heading": float("nan")})
    with pytest.raises(ValueError, match="needs the start shoulder_lift axis"):
        line_frame_from_section({"enabled": True, "heading": "start_reach"})
    with pytest.raises(ValueError):
        line_frame_from_section([1, 2])
