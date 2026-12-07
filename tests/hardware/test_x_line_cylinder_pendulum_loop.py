"""``x_line_cylinder`` through the pendulum_osc loop (the loop that runs the two shipped cylinder configs).

Offline: the fake RTDE link of ``test_pendulum_osc_transport`` follows a scripted JOINT path (inverse
kinematics of a scripted flange displacement from the run start), so the loop's FK workspace points see
exactly that motion. User ruling 2026-12-07: tool point (flange) within 0.10 m radially of the X line
through its start and within +-0.40 m of its start X."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_pendulum_osc_transport as tpo  # noqa: E402
from controller_core.workspace_volume import XLineCylinderVolume  # noqa: E402
from hardware.local_dynamics import LocalMujocoDynamics, LocalPinocchioFastDynamics  # noqa: E402

pytestmark = pytest.mark.hardware

V3N = REPO / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v3n.yaml"
MODELRATE = REPO / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v2_modelrate.yaml"


@pytest.fixture(scope="module")
def dyn():
    return LocalPinocchioFastDynamics()


@pytest.fixture(scope="module")
def fk():
    d = LocalMujocoDynamics()
    return lambda q: np.asarray(d.fk_and_jacobian(q)[0], dtype=np.float64)


def _cfg(tmp_path: Path, src: Path) -> Path:
    """Shipped cylinder config with the fake link's zero TCP offset (volume and everything else untouched)."""
    cfg = yaml.safe_load(src.read_text())
    cfg["hardware"].pop("tcp_offset_in_flange_m", None)
    out = tmp_path / src.name
    out.write_text(yaml.safe_dump(cfg))
    return out


def _delta_q_fn(fk, direction, total_m, speed_mps):
    """``q_fn(t)`` -> joint offset from ARM_Q whose flange moves ``speed_mps * t`` (capped at total_m) along
    ``direction``; IK table precomputed so the per-read call is an interpolation."""
    direction = np.asarray(direction, float)
    ds = np.linspace(0.0, total_m, 61)
    q = tpo.ARM_Q.copy()
    p0 = fk(q)
    rows = []
    for d in ds:
        tgt = p0 + d * direction
        for _ in range(60):
            err = tgt - fk(q)
            if np.linalg.norm(err) < 1e-9:
                break
            J = np.column_stack([(fk(q + e) - fk(q - e)) / 2e-6 for e in np.eye(6) * 1e-6])
            q = q + J.T @ np.linalg.solve(J @ J.T + 1e-8 * np.eye(3), err)
        assert np.linalg.norm(tgt - fk(q)) < 1e-6, f"IK failed at {d}"
        rows.append(q - tpo.ARM_Q)
    rows = np.asarray(rows)

    def q_fn(t):
        d = min(max(speed_mps * (t - 0.3), 0.0), total_m)
        return np.array([np.interp(d, ds, rows[:, j]) for j in range(6)])

    return q_fn


def _run(fk, dyn, tmp_path, cfg_path, direction, total_m, speed_mps, duration):
    q_fn = _delta_q_fn(fk, direction, total_m, speed_mps)
    link = tpo.make_link(fk, q_fn=q_fn)
    res = tpo.run("r3_flip_hold", link, tpo.FakeSensor(), cfg_path, tmp_path, dyn=dyn, fk=fk, duration=duration)
    return link, res


@pytest.mark.parametrize("src", [V3N, MODELRATE], ids=lambda p: p.name)
def test_pendulum_loop_trips_on_11_cm_of_y_and_commands_no_torque_on_the_trip_cycle(fk, dyn, tmp_path, src):
    link, res = _run(fk, dyn, tmp_path, _cfg(tmp_path, src), [0, 1, 0], 0.16, 0.2, 3.0)
    reason = str(res.summary["termination_reason"])
    assert not res.ok
    assert "x_line_cylinder" in reason and "radial distance" in reason and "tool point flange" in reason, reason
    assert "(limit 0.1000 m)" in reason
    assert link.log["torque"] and np.all(link.log["torque"][-1][1] == 0.0)  # final command is the zero
    nonzero_after_trip = [t for t in link.log["torque"][:-1] if np.any(t[1] != 0.0)]
    assert nonzero_after_trip  # it did run live before the trip
    anchor = res.summary["workspace_anchor_m"]
    assert anchor is not None and np.allclose(anchor, fk(tpo.ARM_Q), atol=5e-3)  # the measured run start


@pytest.mark.parametrize("sign", [+1.0, -1.0])
def test_pendulum_loop_does_not_trip_on_30_cm_of_x(fk, dyn, tmp_path, sign):
    link, res = _run(fk, dyn, tmp_path, _cfg(tmp_path, V3N), [sign, 0, 0], 0.30, 0.15, 3.0)
    assert "x_line_cylinder" not in str(res.summary["termination_reason"]), res.summary["termination_reason"]
    assert abs(fk(tpo.ARM_Q + _delta_q_fn(fk, [sign, 0, 0], 0.30, 0.15)(99.0))[0] - fk(tpo.ARM_Q)[0]) > 0.29


def test_pendulum_loop_trips_on_41_cm_of_x(fk, dyn, tmp_path):
    # +X only: from the config's ARM_Q the arm cannot reach 41 cm in -X (IK out of reach past ~0.38 m); the
    # -X axial trip is covered from a start that reaches it in test_x_line_cylinder_transport.py.
    sign = 1.0
    link, res = _run(fk, dyn, tmp_path, _cfg(tmp_path, V3N), [sign, 0, 0], 0.45, 0.25, 4.0)
    reason = str(res.summary["termination_reason"])
    assert not res.ok and "x_line_cylinder" in reason and "axial" not in reason.split("|dx|")[0], reason
    assert "(limit 0.4000 m)" in reason
    assert np.all(link.log["torque"][-1][1] == 0.0)
    rec = res.summary["workspace_anchor_m"]
    assert rec is not None


def test_pendulum_loop_is_a_fresh_anchor_per_run_on_a_reused_config(fk, dyn, tmp_path):
    cfg = _cfg(tmp_path, V3N)
    _, a = _run(fk, dyn, tmp_path / "a", cfg, [0, 1, 0], 0.16, 0.2, 2.0)
    _, b = _run(fk, dyn, tmp_path / "b", cfg, [0, 1, 0], 0.16, 0.2, 2.0)
    assert np.allclose(a.summary["workspace_anchor_m"], b.summary["workspace_anchor_m"], atol=5e-3)
