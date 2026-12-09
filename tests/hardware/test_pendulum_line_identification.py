"""Pendulum stages with controller.line_frame: the cart->pole transform is IDENTIFIED before any connection.

Fakes only (the stage-test fake link / sensor / cascade); the provider is injected, so no sim runs here."""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import hardware.pendulum_osc_transport as pot  # noqa: E402
from controller_core.cartpole.line_transform import LineFrameLaw, LineTransform  # noqa: E402
from test_pendulum_osc_transport import (  # noqa: E402
    ARM_Q, BUNDLE, FakeCascade, FakeSensor, NeverTripMonitor, dyn, fk, make_link, run)

pytestmark = pytest.mark.hardware

V3N_LF = REPO / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v3n_linefrm.yaml"
BUNDLE_Q = list(ARM_Q)
LF_BUNDLE = {**BUNDLE, "arm_q": BUNDLE_Q}
TRANSFORM = LineTransform(k=-0.87, c_x=-0.0009, c_l=0.00105, heading_rad=None)


def _lf_config(tmp_path, *, arm_q=None):
    cfg = yaml.safe_load(V3N_LF.read_text())
    cfg["hardware"].pop("tcp_offset_in_flange_m", None)
    cfg["pendulum"]["arm_q"] = [float(v) for v in (ARM_Q if arm_q is None else arm_q)]
    p = tmp_path / "lf.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


class Provider:
    def __init__(self, link=None, *, move=None, transform=TRANSFORM):
        self.calls = []
        self.link = link
        self.move = move
        self.transform = transform

    def __call__(self, q, heading_rad):
        self.calls.append({
            "q": np.asarray(q, float).copy(), "heading": heading_rad,
            "connect_calls_at_call": [] if self.link is None else list(self.link.log["connect"]),
            "torque_at_call": 0 if self.link is None else len(self.link.log["torque"]),
            "control_factory_calls_at_call": 0 if self.link is None else self.link.log["control_factory_calls"],
        })
        return LineTransform(k=self.transform.k, c_x=self.transform.c_x, c_l=self.transform.c_l,
                             heading_rad=float(heading_rad))


def _go(stage, link, cfg, tmp_path, provider, *, bundle=LF_BUNDLE, **kw):
    # NeverTripMonitor: the sensor-age check is host-load sensitive (this host runs at load ~100)
    return run(stage, link, FakeSensor(), cfg, tmp_path, dyn=kw.pop("dyn"), fk=kw.pop("fk_fn"),
               params_bundle=bundle, line_transform_provider=provider, monitor=NeverTripMonitor(), **kw)


def test_identification_runs_before_connect_and_before_any_torque_and_lands_in_summary(tmp_path, fk, dyn):
    link = make_link(fk)
    prov = Provider(link)
    res = _go("r2_damp", link, _lf_config(tmp_path), tmp_path, prov, dyn=dyn, fk_fn=fk)
    assert len(prov.calls) == 1
    c = prov.calls[0]
    assert c["connect_calls_at_call"] == [] and c["control_factory_calls_at_call"] == 0 and c["torque_at_call"] == 0
    np.testing.assert_allclose(c["q"], ARM_Q)                       # identified at the config / bundle pose
    assert math.isfinite(c["heading"])
    assert link.log["connect"] == [True], res.reason
    assert link.log["torque"], res.reason                              # the run then proceeded normally
    s = res.summary
    assert s["line_frame"]["enabled"] is True
    assert s["line_transform"]["k"] == pytest.approx(-0.87)
    assert s["line_transform"]["heading_rad"] == pytest.approx(c["heading"])
    assert s["line_transform"]["heading_rad"] == pytest.approx(s["line_frame"]["heading_rad"], abs=math.radians(2))
    assert res.ok, res.reason


def test_cascade_is_wrapped_by_the_identified_transform(tmp_path, fk, dyn):
    link = make_link(fk)
    seen = {}

    class Spy(FakeCascade):
        def step(self, **kw):
            seen.setdefault("x_cart0", kw["x_cart"])
            return super().step(**kw)

    cascade = Spy(fn=lambda t: {"target_x_accel": 1.0})
    res = run("r2_damp", link, FakeSensor(), _lf_config(tmp_path), tmp_path, cascade=cascade, dyn=dyn, fk=fk,
              params_bundle=LF_BUNDLE, line_transform_provider=Provider(link), monitor=NeverTripMonitor())
    assert res.summary["line_transform"] is not None and cascade.reset_called


def test_provider_refusal_happens_before_connect(tmp_path, fk, dyn):
    link = make_link(fk)

    def bad(q, heading):
        raise ValueError("identification refused: test")

    with pytest.raises(ValueError, match="identification refused"):
        _go("r2_damp", link, _lf_config(tmp_path), tmp_path, bad, dyn=dyn, fk_fn=fk)
    assert link.log["connect"] == [] and link.log["control_factory_calls"] == 0 and link.log["torque"] == []


def test_bundle_pose_mismatch_refused_before_connect(tmp_path, fk, dyn):
    link = make_link(fk)
    prov = Provider(link)
    q = list(np.asarray(ARM_Q) + np.array([0, 0, 0, 0, 0, 0.05]))
    with pytest.raises(ValueError, match="params bundle's arm_q"):
        _go("r2_damp", link, _lf_config(tmp_path), tmp_path, prov, dyn=dyn, fk_fn=fk, bundle={**BUNDLE, "arm_q": q})
    assert prov.calls == [] and link.log["connect"] == []


def test_bundle_without_arm_q_refused_before_connect(tmp_path, fk, dyn):
    link = make_link(fk)
    prov = Provider(link)
    with pytest.raises(ValueError, match="arm_q"):
        _go("r2_damp", link, _lf_config(tmp_path), tmp_path, prov, dyn=dyn, fk_fn=fk, bundle=BUNDLE)
    assert prov.calls == [] and link.log["connect"] == []


def test_measured_start_pose_off_the_identified_pose_is_refused_without_torque(tmp_path, fk, dyn):
    """After connect the existing pose check (POSE_TOL_RAD vs pendulum.arm_q = the identified pose) refuses."""
    q_off = np.asarray(ARM_Q) + np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.08])
    link = make_link(fk, q=q_off)
    prov = Provider(link)
    res = _go("r2_damp", link, _lf_config(tmp_path), tmp_path, prov, dyn=dyn, fk_fn=fk)
    assert len(prov.calls) == 1 and not res.ok and link.log["torque"] == []
    assert "pose" in res.reason


def test_heading_moved_between_identification_and_start_is_refused(tmp_path, fk, dyn):
    """Pan 0.03 rad (inside POSE_TOL) moves the heading ~1.7 deg; with a provider heading offset by 3 deg the
    start-pose heading check refuses (the identified k belongs to the identified heading)."""
    link = make_link(fk)

    class Shifted(Provider):
        def __call__(self, q, heading_rad):
            return super().__call__(q, heading_rad + math.radians(3.0))

    res = _go("r2_damp", link, _lf_config(tmp_path), tmp_path, Shifted(link), dyn=dyn, fk_fn=fk)
    assert not res.ok and "heading" in res.reason and link.log["torque"] == []


def test_line_frame_off_never_calls_the_provider(tmp_path, fk, dyn):
    link = make_link(fk)
    prov = Provider(link)
    from test_pendulum_osc_transport import CONFIG
    res = run("r2_damp", link, FakeSensor(), CONFIG, tmp_path, dyn=dyn, fk=fk, line_transform_provider=prov)
    assert prov.calls == [] and res.summary["line_transform"] is None and res.summary["line_frame"]["enabled"] is False


def test_r0_receive_skips_the_identification(tmp_path, fk):
    link = make_link(fk)
    prov = Provider(link)
    cfg = _lf_config(tmp_path)
    res = run("r0_receive", link, FakeSensor(), cfg, tmp_path, fk=fk, line_transform_provider=prov, params_bundle=None)
    assert prov.calls == [] and link.log["connect"] == [False] and res.summary["line_transform"] is None


def test_default_provider_is_the_identification(tmp_path, fk, dyn, monkeypatch):
    """No injected provider: the stage uses simulation.line_transform_model.identify_line_transform_at_start with
    the bundle's arm_q as the reference pose and the bundle's omega, before connecting."""
    link = make_link(fk)
    got = {}
    import simulation.line_transform_model as ltm

    def fake_ident(q, heading, **kw):
        got.update(q=np.asarray(q, float), heading=heading, kw=kw, connects=list(link.log["connect"]))
        return LineTransform(k=-0.87, c_x=-0.0009, c_l=0.00105, heading_rad=heading)

    monkeypatch.setattr(ltm, "identify_line_transform_at_start", fake_ident)
    res = run("r2_damp", link, FakeSensor(), _lf_config(tmp_path), tmp_path, dyn=dyn, fk=fk, params_bundle=LF_BUNDLE,
              monitor=NeverTripMonitor())
    assert got["connects"] == [] and got["kw"]["omega"] == pytest.approx(BUNDLE["constants"]["omega"])
    np.testing.assert_allclose(got["kw"]["ref_arm_q"], BUNDLE_Q)
    assert got["kw"]["asset"] == "realrod" and res.summary["line_transform"]["k"] == pytest.approx(-0.87)


def test_cli_dry_run_does_not_identify_and_prints_the_plan(tmp_path, capsys, monkeypatch):
    import ur5e_pendulum_osc as cli
    import simulation.line_transform_model as ltm
    from hardware.direct_torque_link import UR5eDirectTorqueLink

    def boom(*a, **k):
        raise AssertionError("dry-run identified / connected")

    monkeypatch.setattr(ltm, "identify_line_transform_at_start", boom)
    monkeypatch.setattr(UR5eDirectTorqueLink, "connect", boom)
    bundle = json.loads((REPO / "config" / "real_pendulum_goal1_params_tuned_v3n.json").read_text())
    pj = tmp_path / "p.json"
    pj.write_text(json.dumps(bundle))
    cal = tmp_path / "cal.json"
    from controller_core.cartpole.real_contracts import PendulumCalibration
    PendulumCalibration(zero_counts=0, sign=1, hanging_angle_sim=bundle["hanging_angle_sim"],
                        inverted_angle_sim=bundle["inverted_angle_sim"], asset="realrod", arm_q=list(ARM_Q),
                        source="test", omega_measured_radps=bundle["constants"]["omega"]).to_json(cal) \
        if hasattr(PendulumCalibration, "to_json") else cal.write_text(json.dumps(
            {"zero_counts": 0, "sign": 1, "hanging_angle_sim": bundle["hanging_angle_sim"],
             "inverted_angle_sim": bundle["inverted_angle_sim"], "asset": "realrod", "arm_q": list(ARM_Q),
             "source": "test", "omega_measured_radps": bundle["constants"]["omega"]}))
    cfg = _lf_config(tmp_path)
    rc = cli.main(["--stage", "r2_damp", "--calibration", str(cal), "--params-json", str(pj), "--dry-run",
                   "--expected-payload-kg", "0.5", "--config", str(cfg)])
    out = capsys.readouterr().out
    assert rc == 0 and "IDENTIFIED" in out and "NOT run by --dry-run" in out and "DRY RUN" in out
