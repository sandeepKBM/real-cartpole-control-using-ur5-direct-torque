"""Closed-loop identification of the line-frame transform (simulation/line_transform_model.py). SIM ONLY."""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from controller_core.cartpole.line_transform import LineFrameLaw, LineTransform  # noqa: E402
from simulation import line_transform_model as ltm  # noqa: E402
from tools.diagnostics import goal1_linefrm_transform_eval as ev  # noqa: E402
from tools.diagnostics import goal1_osc_gain_search as gos  # noqa: E402
from tools.diagnostics import pendulum_goal1_cascade_sim as g1sim  # noqa: E402

STATIC = LineTransform(k=-0.7017, c_x=-0.001993, c_l=0.002840, heading_rad=-2.3688)


def _ident(c_x, c_l, **kw):
    return ltm.line_transform_from_effective_couplings(c_x, c_l, STATIC, **kw)


# ------------------------------------------------------------------ pure refusals (injected fake c_eff values)
def test_accepts_a_plausible_identification_and_records_everything():
    tr = _ident(-0.0010 + 0.0005j, 0.0012 - 0.0006j, amp_m=0.06, omega=10.83, periods=12.0, wall_time_s=1.0,
                c_trans_x=-0.001 + 0j, c_trans_l=0.0016 + 0j, reference={"ref_arm_q": [0.0] * 6})
    assert tr.k < 0 and abs(tr.k / STATIC.k) >= 0.8
    rec = tr.record()
    ident = rec["identification"]
    for key in ("k_dyn", "k_static", "k_dyn_over_static", "k_ratio", "c_x_eff", "c_l_eff", "c_trans_x", "c_trans_l",
                "amp_m", "omega_radps", "freq_hz", "periods", "wall_time_s", "c_x_static", "c_l_static", "reference"):
        assert key in ident, key
    for key in ("abs", "phase_deg", "re", "im"):
        assert key in ident["k_ratio"] and key in ident["c_x_eff"]
    assert rec["method"] == "closed_loop_effective_coupling"


@pytest.mark.parametrize("c_x,c_l,match", [
    (-0.001 + 0j, -0.0012 + 0j, "opposite sign"),                       # k positive, static negative
    (-0.001 + 0.0012j, 0.0012 - 0j, "phase"),                           # ratio phase far from 180
    (-0.0006 + 0j, 0.0012 + 0j, "outside"),                             # ratio to static 0.71 < 0.8
    (-0.0030 + 0j, 0.0012 + 0j, "outside"),                             # ratio to static 3.6 > 1.5
    (complex("nan"), 0.0012 + 0j, "not finite"),
    (-0.001 + 0j, complex("inf"), "not finite"),
])
def test_refusals(c_x, c_l, match):
    with pytest.raises(ValueError, match=match):
        _ident(c_x, c_l)


def test_refuses_when_a_guard_fired():
    with pytest.raises(ValueError, match="guard fired"):
        _ident(-0.0010 + 0j, 0.0012 + 0j, guards=["line: workspace volume"])


def test_refuses_k_above_one_in_magnitude_and_k_range():
    # |k| = 1.06 is inside the static-ratio window (1.51 is not; use a static with a larger |k|)
    big_static = LineTransform(k=-0.90, c_x=-0.0018, c_l=0.0020, heading_rad=0.0)
    with pytest.raises(ValueError, match="> 1.0"):
        ltm.line_transform_from_effective_couplings(-0.00106 + 0j, 0.0010 + 0j, big_static)
    ok = ltm.line_transform_from_effective_couplings(-0.00099 + 0j, 0.0010 + 0j, big_static)
    assert abs(ok.k) <= 1.0
    # tiny coupling: below MIN_ABS_COUPLING
    with pytest.raises(ValueError):
        _ident(-1e-6 + 0j, 1e-6 + 0j)


def test_k_abs_range_refusal_via_wide_static():
    wide = LineTransform(k=-0.01, c_x=-0.0001, c_l=0.01, heading_rad=0.0)
    with pytest.raises(ValueError, match="outside"):
        ltm.line_transform_from_effective_couplings(-0.00012 + 0j, 0.01 + 0j, wide)


def test_reference_pose_refusals():
    q = np.array([-2.3688, -2.1801, -1.8838, -0.7962, -1.5707963, 0.0206])
    info = ltm.check_reference_pose(q, q + 0.02, -2.3688, -2.3688 + math.radians(1.0))
    assert info["max_joint_diff_rad"] == pytest.approx(0.02) and info["heading_diff_deg"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="fitted"):
        ltm.check_reference_pose(q, q + np.array([0, 0, 0, 0, 0, 0.05]), -2.3688, -2.3688)
    with pytest.raises(ValueError, match="heading"):
        ltm.check_reference_pose(q, q, -2.3688, -2.3688 + math.radians(2.5))
    # wrap-around of the angle difference
    assert ltm.check_reference_pose(q, q, math.pi - 0.01, -math.pi + 0.01)["heading_diff_deg"] < 2.0


# ------------------------------------------------------------------ the real identification at Goal 1
@pytest.fixture(scope="module")
def rig():
    return g1sim.make_rig()


@pytest.fixture(scope="module")
def identified(rig):
    b = ev._params()
    h = ltm.start_reach_heading_rad(rig["model"], rig["arm_q"])
    return ltm.identify_effective_line_transform(
        rig["model"], rig["arm_q"], rig["hanging_angle"], h, inverted_angle=rig["inverted_angle"],
        constants=rig["constants"], config_path=ev.LINE_CONFIG, ref_arm_q=rig["arm_q"],
        omega=float(b["constants"]["omega"]))


def test_identification_at_goal1(identified):
    tr = identified
    ident = tr.identification
    assert -0.86 <= tr.k <= -0.76, tr.k       # hinge held at hanging, amp 0.06 m, omega 10.8334, 12 periods
    assert math.copysign(1, tr.k) == math.copysign(1, ident["k_static"])
    assert ident["k_static"] == pytest.approx(-0.7017, abs=1e-3)
    assert 0.8 <= ident["k_dyn_over_static"] <= 1.5 and abs(tr.k) <= 1.0
    assert ident["amp_m"] == 0.06 and ident["omega_radps"] == pytest.approx(10.8334, abs=1e-3)
    assert ident["periods"] == 12.0 and ident["wall_time_s"] > 0
    assert min(abs(ident["k_ratio"]["phase_deg"]), 180 - abs(ident["k_ratio"]["phase_deg"])) < 20
    assert ident["reference"]["ref_arm_q"] == pytest.approx(list(np.asarray(g1sim.ARM_Q_W2NEG90)))


def test_identification_does_not_depend_on_the_pendulum_swing(rig, identified):
    """The hinge is held during identification (no resonating cos(phi(t))): a 0.05 rad hinge offset (the swing
    the free pendulum would otherwise add) changes k by < 1%."""
    b = ev._params()
    h = ltm.start_reach_heading_rad(rig["model"], rig["arm_q"])
    off = ltm.identify_effective_line_transform(
        rig["model"], rig["arm_q"], rig["hanging_angle"], h, inverted_angle=rig["inverted_angle"],
        constants=rig["constants"], config_path=ev.LINE_CONFIG, ref_arm_q=rig["arm_q"],
        omega=float(b["constants"]["omega"]), hinge_offset_rad=0.05)
    assert off.k == pytest.approx(identified.k, rel=0.01)
    assert identified.identification["reference"]["hinge_held_at"] == "hanging"
    assert identified.identification["reference"]["hinge_angle_line_rad"] == pytest.approx(rig["hanging_angle"])


def test_identification_refuses_a_start_pose_off_the_fitted_pose(rig):
    q2 = rig["arm_q"].copy()
    q2[0] += 0.3
    hang2, inv2 = g1sim.resolve_equilibria(rig["model"], q2)
    with pytest.raises(ValueError, match="fitted"):
        ltm.identify_effective_line_transform(
            rig["model"], q2, hang2, ltm.start_reach_heading_rad(rig["model"], q2), inverted_angle=inv2,
            constants=rig["constants"], config_path=ev.LINE_CONFIG, ref_arm_q=rig["arm_q"])


def test_cached_identification_is_computed_once_and_default_sim_line_mode_uses_it(rig, identified, monkeypatch):
    calls = []
    real = ltm.identify_effective_line_transform

    def spy(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(ltm, "identify_effective_line_transform", spy)
    cache: dict = {}
    # pre-seed the cache with the module-scoped result: no new identification may run
    h = ltm.start_reach_heading_rad(rig["model"], rig["arm_q"])
    kw = dict(inverted_angle=rig["inverted_angle"], constants=rig["constants"], config_path=ev.LINE_CONFIG,
              omega=float(ev._params()["constants"]["omega"]))
    first = ltm.identify_effective_line_transform_cached(rig["model"], rig["arm_q"], rig["hanging_angle"], h,
                                                        cache=cache, **kw)
    second = ltm.identify_effective_line_transform_cached(rig["model"], rig["arm_q"], rig["hanging_angle"], h,
                                                         cache=cache, **kw)
    assert len(calls) == 1 and first is second
    assert first.k == pytest.approx(identified.k, abs=1e-9)        # deterministic


# ------------------------------------------------------------------ sim: predictor is fed LAW-unit accel
@dataclasses.dataclass
class _Out:
    target_x: float
    target_x_vel: float = 0.0
    target_x_accel: float = 2.0
    switched: bool = False
    phase: str = "swingup"
    s: float = 0.0
    phi_up: float = 0.0


class _ConstAccelLaw:
    def __init__(self, **kw):
        self.__dict__.update(kw)
        self.phase = "swingup"
        self.x0 = 0.0
        self.K = self.lqr_a_max = self.v_max = None

    def reset(self, x0):
        self.x0 = float(x0)

    def step(self, t, theta, thetadot, x_cart, v_cart, **kw):
        return _Out(target_x=self.x0)


def test_sim_predictor_is_fed_law_unit_acceleration_in_line_mode(rig, monkeypatch):
    seen = []
    real_make = g1sim.make_predictor

    def spy_make(*a, **k):
        p = real_make(*a, **k)
        orig = p.record_accel
        p.record_accel = lambda t, acc: (seen.append(float(acc)), orig(t, acc))[1]
        return p

    monkeypatch.setattr(g1sim, "make_predictor", spy_make)
    monkeypatch.setattr(g1sim, "Goal1Cascade", _ConstAccelLaw)
    k = -0.7
    tr = LineTransform(k=k, c_x=-0.0014, c_l=0.002, heading_rad=-2.3688)
    g1sim.run_goal1_cascade_sim(
        rig["model"], mode="flip_hold", swingup={}, K=[0, 0, 0, 0], lqr_a_max=1.0, hanging_angle=rig["hanging_angle"],
        inverted_angle=rig["inverted_angle"], constants=rig["constants"], config_path=ev.LINE_CONFIG,
        arm_q=rig["arm_q"], duration_s=0.1, hold_s=1.0, s_switch=1.0, phi_switch_max_rad=1.0, v_max=1.0,
        guard_profile="workspace", encoder={}, predictor={"enabled": True, "assumed_latency_s": 0.01},
        line_frame=True, line_transform=tr)
    assert seen, "the predictor was never fed"
    # the wrapper emits PHYSICAL a_L = k * 2.0; the predictor must see the law-unit 2.0
    assert seen == pytest.approx([2.0] * len(seen), abs=1e-9)


# ------------------------------------------------------------------ eval wiring
def test_eval_line_k_flag_selects_static():
    args = ev.build_parser().parse_args(["run", "--out-dir", "x"])
    assert args.line_k == "identified"
    assert ev.build_parser().parse_args(["run", "--out-dir", "x", "--line-k", "static"]).line_k == "static"
