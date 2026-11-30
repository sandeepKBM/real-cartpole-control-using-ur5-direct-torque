"""End-to-end test of tools/pendulum_calibrate.py on a log generated FROM the compiled
realrod model at the Goal 1 pose (arm welded still). Offline; no hardware."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from controller_core.cartpole.real_contracts import RAD_PER_COUNT, PendulumCalibration  # noqa: E402
from tools import pendulum_calibrate as pc  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
ASSET = REPO / "assets/ur5e_pendulum/pendulum_attachment_realrod.xml"
ARM_Q = np.array([-2.3688, -2.1801, -1.8838, -0.7962, -1.5707963, 0.0206])
TRUE_SIGN = -1          # encoder counts run opposite to the sim hinge angle
ZERO_OFF = 15000        # encoder count at hanging: near the 16384 seam on purpose
DT = 1e-3


def _make_model():
    from simulation.ur5e_pendulum_compose import compose_ur5e_pendulum_model
    model = compose_ur5e_pendulum_model(pendulum_xml=str(ASSET))
    model.opt.timestep = DT
    model.dof_armature[:6] = 1e6      # weld the arm still (inertia -> inf)
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "/pendulum_hinge")
    return model, int(model.jnt_qposadr[jid]), int(model.jnt_dofadr[jid])


def _release(model, qadr, dadr, theta0, hold_s, ring_s, rest_s=2.0):
    data = mujoco.MjData(model)
    data.qpos[:6] = ARM_Q
    data.qpos[qadr] = theta0
    th = []
    for k in range(int((hold_s + ring_s + rest_s) / DT)):
        t = k * DT
        if t < hold_s:                       # hand holds the rod at theta0
            data.qpos[qadr], data.qvel[dadr] = theta0, 0.0
        data.qpos[:6], data.qvel[:6] = ARM_Q, 0.0
        mujoco.mj_step(model, data)
        data.qpos[:6], data.qvel[:6] = ARM_Q, 0.0
        th.append(float(data.qpos[qadr]))
    return np.array(th)


def _counts_from_theta(theta, hanging):
    return np.round(ZERO_OFF + TRUE_SIGN * (theta - hanging) / RAD_PER_COUNT)


def _write_jsonl(path, counts, seq0=0):
    first = int(counts[0])
    rows = []
    for i, c in enumerate(counts):
        rows.append(json.dumps({"seq": seq0 + i, "t_ard_us": int(1_000_000 + i * 1000),
                                "t_rx_ns": int(5e9 + i * 1e6 + (i % 7) * 20_000),
                                "pos14": int(c) % 16384, "counts_unwrapped": int(c)}))
    Path(path).write_text("\n".join(rows) + "\n")


def test_cli_fit_end_to_end(tmp_path, capsys):
    ref = pc.sim_reference(str(ASSET), ARM_Q)
    hanging = ref["hanging_angle_sim"]
    assert ref["omega_sim_radps"] == pytest.approx(10.8334, rel=1e-3)
    model, qadr, dadr = _make_model()

    pieces = [_release(model, qadr, dadr, hanging + a, hold_s=0.6, ring_s=9.0)
              for a in (0.2, 0.6, 1.5)]
    ring = np.concatenate(pieces)
    _write_jsonl(tmp_path / "ring.jsonl", _counts_from_theta(ring, hanging))

    # sign log: push the rod toward world +X, i.e. towards theta with sign(d tipx/dtheta)
    d = ref["d_tipx_dtheta_sim"]
    push_theta = hanging + math.copysign(0.4, d)
    push = _release(model, qadr, dadr, push_theta, hold_s=0.5, ring_s=3.0)
    quiet = np.full(500, hanging)
    _write_jsonl(tmp_path / "sign.jsonl",
                 _counts_from_theta(np.concatenate([quiet, push]), hanging))
    # in the sign log the push is preceded by rest, so the excursion is that of the push
    out = tmp_path / "cal.json"
    rep = tmp_path / "rep.json"
    rc = pc.main(["fit", "--encoder-jsonl", str(tmp_path / "ring.jsonl"),
                  "--sign-jsonl", str(tmp_path / "sign.jsonl"), "--asset", str(ASSET),
                  "--out", str(out), "--report", str(rep)])
    assert rc == 0
    cal = PendulumCalibration.from_json(out)
    assert cal.sign == TRUE_SIGN
    # hanging rest of the log -> sim hanging angle
    assert abs(cal.theta_sim(ZERO_OFF) - hanging) < math.radians(0.5)
    assert cal.omega_measured_radps == pytest.approx(ref["omega_sim_radps"], rel=0.01)
    fit = cal.fit
    assert fit["n_segments"] == 3 and not fit["b_mu_degenerate"]
    assert not fit["omega_warn_gt_5pct"]
    for w in fit["segment_omega_radps"]:
        assert w == pytest.approx(ref["omega_sim_radps"], rel=0.02)
    assert json.loads(rep.read_text())["calibration"]["sign"] == TRUE_SIGN
    printed = capsys.readouterr().out
    assert "dead-band" in printed and "not separately identifiable" in printed

    # check subcommand: rest hanging reads ~0 from hanging, ~pi from inverted
    assert pc.main(["check", "--calibration", str(out),
                    "--encoder-jsonl", str(tmp_path / "ring.jsonl")]) == 0
    chk = capsys.readouterr().out
    assert "phi_from_hanging" in chk and "phi_from_inverted" in chk
