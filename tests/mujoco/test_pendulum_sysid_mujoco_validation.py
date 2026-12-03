"""Validate the EXISTING free-swing sysid (``controller_core/cartpole/pendulum_sysid.py``,
as driven by ``tools/pendulum_calibrate.py``) against KNOWN parameters of the compiled MuJoCo
realrod asset. Offline; no hardware.

Reference swings: realrod asset on the composed model at the Goal 1 pose, arm pinned (huge
armature + per-step qpos pin), hinge limit removed, 5e-4 s timestep, then sampled as the real
encoder log would be: 14-bit quantisation, 1 kHz grid, 100 us host-stamp jitter (``t_rx_ns``).
Written in the ``encoder.jsonl`` format ``pendulum_calibrate.load_encoder_jsonl`` reads.

The calibrate ``fit`` CLI needs a ``--sign-jsonl`` push log, which is irrelevant to the swing fit,
so these tests call the library path the CLI uses (``load_encoder_jsonl`` -> ``align_turns`` ->
``segment_releases`` -> ``fit_free_swing``) directly.

Truth comes from the model, not from the fit: omega0 from ``derive_pendulum_constants``
(gravity-torque sinusoid / hinge inertia), b/I and Fc/I from the joint's ``damping`` /
``frictionloss`` divided by the hinge inertia.

Why two friction variants: MuJoCo's stock frictionloss constraint (solref 0.02 s) is a SOFT
constraint, so the friction force flips sign before the velocity reverses and the sim hinge is
NOT an ideal Coulomb element. The reference cases therefore set the hinge ``dof_solref`` to ~2
timesteps (near-ideal Coulomb). One informational case keeps the stock solref: omega0 must still
be within 2%, but b/I and Fc/I are only bounded loosely (the model class cannot represent the
soft constraint, so the Coulomb/viscous split absorbs the misfit).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from controller_core.cartpole.pendulum_sysid import (  # noqa: E402
    RAD_PER_COUNT, fit_free_swing, segment_releases,
)
from tools import pendulum_calibrate as pc  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
ASSET = REPO / "assets/ur5e_pendulum/pendulum_attachment_realrod.xml"
ARM_Q = np.array(pc.GOAL1_ARM_Q, dtype=float)
AMPS_DEG = (30.0, -28.0, 32.0, -30.0, 27.0)
JITTER_S = 1e-4
ZERO_COUNTS = 6000
DT = 5e-4

TOL_OMEGA_REL = 0.02
TOL_B_ABS = 0.10          # 1/s
TOL_MU_REL = 0.10         # when truth > 0
TOL_MU_ABS_ZERO = 0.3     # rad/s^2 when truth == 0


# --------------------------------------------------------------------------- generator
def _make_model(fric_scale: float, visc_scale: float, stiff_friction: bool):
    from simulation.ur5e_pendulum_compose import compose_ur5e_pendulum_model, derive_pendulum_constants

    model = compose_ur5e_pendulum_model(pendulum_xml=str(ASSET))
    consts = derive_pendulum_constants(model, ARM_Q)  # truth, before any scaling
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "/pendulum_hinge")
    dof, qadr = int(model.jnt_dofadr[jid]), int(model.jnt_qposadr[jid])
    model.jnt_limited[jid] = 0              # the asset's +-pi range would clip nothing here, but be explicit
    model.dof_frictionloss[dof] *= fric_scale
    model.dof_damping[dof] *= visc_scale
    model.dof_armature[:6] = 1e6            # arm pinned
    model.opt.timestep = DT
    if stiff_friction:
        model.dof_solref[dof] = [2.0 * DT, 1.0]
    truth = {
        "omega0": float(consts.omega_natural_radps),
        "b_over_I": float(model.dof_damping[dof]) / consts.i_pivot_kgm2,
        "mu_over_I": float(model.dof_frictionloss[dof]) / consts.i_pivot_kgm2,
    }
    return model, dof, qadr, truth


def _hanging_angle(model, dof, qadr) -> float:
    """Stable equilibrium of the hinge from the gravity-torque zero crossing (tau' > 0)."""
    data = mujoco.MjData(model)
    th = np.linspace(-math.pi, math.pi, 7201)
    tau = np.empty(len(th))
    for i, a in enumerate(th):
        data.qpos[:6] = ARM_Q
        data.qpos[qadr] = a
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        tau[i] = data.qfrc_bias[dof]
    idx = np.nonzero((tau[:-1] < 0) & (tau[1:] >= 0))[0]
    assert len(idx), "no stable equilibrium found"
    i = idx[0]
    return float(th[i] - tau[i] * (th[i + 1] - th[i]) / (tau[i + 1] - tau[i]))


def write_mujoco_encoder_log(path: Path, *, fric_scale=1.0, visc_scale=1.0, stiff_friction=True,
                             amps_deg=AMPS_DEG, seed=0,
                             lead_s=0.6, ramp_s=0.5, hold_s=0.7, rest_s=1.0, max_swing_s=10.0) -> dict:
    """Each release: rest -> cosine ramp to the release angle (hand) -> hold -> release ->
    ring-down until stuck -> rest. Returns the TRUE parameters."""
    rng = np.random.default_rng(seed)
    model, dof, qadr, truth = _make_model(fric_scale, visc_scale, stiff_friction)
    th_h = _hanging_angle(model, dof, qadr)
    data = mujoco.MjData(model)
    sub = int(round(1e-3 / DT))
    theta: list[float] = []

    def pin():
        data.qpos[:6] = ARM_Q
        data.qvel[:6] = 0.0

    for a_deg in amps_deg:
        A = math.radians(a_deg)
        theta += [th_h + rng.normal(0, 0.5 * RAD_PER_COUNT) for _ in range(int(lead_s * 1000))]
        n_r = int(ramp_s * 1000)
        theta += [th_h + A * 0.5 * (1 - math.cos(math.pi * (k + 1) / n_r)) for k in range(n_r)]
        theta += [th_h + A] * int(hold_s * 1000)
        pin()
        data.qpos[qadr] = th_h + A
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        still = 0
        for _ in range(int(max_swing_s * 1000)):
            for _ in range(sub):
                pin()
                mujoco.mj_step(model, data)
            theta.append(float(data.qpos[qadr]))
            still = still + 1 if abs(data.qvel[dof]) < 1e-4 else 0
            if still > 400:
                break
        theta += [theta[-1]] * int(rest_s * 1000)

    counts = np.round(np.asarray(theta) / RAD_PER_COUNT).astype(np.int64) + ZERO_COUNTS
    n = len(counts)
    t_true = np.arange(n) * 1e-3
    t_rx = np.maximum.accumulate(t_true + 0.5 + rng.normal(0.0, JITTER_S, n) + 1e-6 * np.arange(n))
    with Path(path).open("w", encoding="utf-8") as fh:
        for i in range(n):
            fh.write(json.dumps({"seq": i, "t_ard_us": int(round(t_true[i] * 1e6)) + 123456,
                                 "t_rx_ns": int(round(t_rx[i] * 1e9)),
                                 "pos14": int(counts[i] % 16384), "counts_unwrapped": int(counts[i])}) + "\n")
    return truth


# --------------------------------------------------------------------------- fit under test
def fit_log(path: Path, time_base: str):
    t, c, _, _ = pc.load_encoder_jsonl(path, time_base)
    c, _ = pc.align_turns(float(np.median(c)), c)
    segs = segment_releases(t, c)
    return segs, fit_free_swing(segs)


CASES = {  # name: (frictionloss scale, viscous scale, stiff solref)
    "f0_v1": (0.0, 1.0, True),
    "f1_v1": (1.0, 1.0, True),
    "f3_v1": (3.0, 1.0, True),
    "f1_v10": (1.0, 10.0, True),
    "f1_v1_stock_solref": (1.0, 1.0, False),
}
REFERENCE = [k for k in CASES if not k.endswith("stock_solref")]


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    wd = tmp_path_factory.mktemp("sysid_mj")
    out = {}
    for name, (fs, vs, stiff) in CASES.items():
        p = wd / f"{name}.jsonl"
        truth = write_mujoco_encoder_log(p, fric_scale=fs, visc_scale=vs, stiff_friction=stiff)
        for tb in ("rx", "ard"):
            segs, f = fit_log(p, tb)
            out[(name, tb)] = {
                "truth": truth, "n_seg": len(segs), "fit": f,
                "err_omega_pct": 100 * (f.omega0_radps / truth["omega0"] - 1),
                "err_b": f.b_over_I - truth["b_over_I"],
                "err_mu": f.mu_over_I - truth["mu_over_I"],
                "err_mu_pct": (100 * (f.mu_over_I / truth["mu_over_I"] - 1) if truth["mu_over_I"] > 0 else None),
            }
    print("\ncase                  tb   seg | omega true/fit  err%   | b/I true/fit   abs err | Fc/I true/fit    err | rms[cnt]")
    for (name, tb), r in out.items():
        t, f = r["truth"], r["fit"]
        mu_err = f"{r['err_mu_pct']:+.1f}%" if r["err_mu_pct"] is not None else f"{r['err_mu']:+.3f} abs"
        print(f"{name:20s} {tb:>4s} {r['n_seg']:3d} | {t['omega0']:.4f}/{f.omega0_radps:.4f} {r['err_omega_pct']:+.3f} | "
              f"{t['b_over_I']:.4f}/{f.b_over_I:.4f} {r['err_b']:+.4f} | "
              f"{t['mu_over_I']:.3f}/{f.mu_over_I:.3f} {mu_err:>11s} | {f.residual_rms_rad / RAD_PER_COUNT:.2f}")
    return out


# --------------------------------------------------------------------------- tests
@pytest.mark.parametrize("tb", ["rx", "ard"])
@pytest.mark.parametrize("name", REFERENCE)
def test_reference_swings_recover_parameters(results, name, tb):
    r = results[(name, tb)]
    t = r["truth"]
    assert r["n_seg"] == len(AMPS_DEG), "every release must be segmented"
    assert abs(r["err_omega_pct"]) < 100 * TOL_OMEGA_REL, r
    assert abs(r["err_b"]) < TOL_B_ABS, r
    if t["mu_over_I"] > 0:
        assert abs(r["err_mu_pct"]) < 100 * TOL_MU_REL, r
    else:
        assert abs(r["err_mu"]) < TOL_MU_ABS_ZERO, r


def test_truth_values_are_the_expected_sim_bundle_values(results):
    t = results[("f1_v1", "rx")]["truth"]
    assert abs(t["omega0"] - 10.8334) < 1e-3
    assert results[("f0_v1", "rx")]["truth"]["mu_over_I"] == 0.0
    assert abs(results[("f3_v1", "rx")]["truth"]["mu_over_I"] / t["mu_over_I"] - 3.0) < 1e-9
    assert abs(results[("f1_v10", "rx")]["truth"]["b_over_I"] / t["b_over_I"] - 10.0) < 1e-9


def test_frictionloss_scaling_is_recovered(results):
    ratio = results[("f3_v1", "rx")]["fit"].mu_over_I / results[("f1_v1", "rx")]["fit"].mu_over_I
    assert abs(ratio / 3.0 - 1) < 0.10


def test_stock_soft_friction_solref_informational(results):
    """INFORMATIONAL: stock solref is not ideal Coulomb. omega0 must still be within 2%; b/I and
    Fc/I get a loose bound (the model class cannot represent the soft constraint)."""
    r = results[("f1_v1_stock_solref", "rx")]
    assert r["n_seg"] == len(AMPS_DEG)
    assert abs(r["err_omega_pct"]) < 100 * TOL_OMEGA_REL, r
    assert abs(r["err_b"]) < 0.15, r        # measured -0.04
    assert abs(r["err_mu_pct"]) < 20.0, r   # measured +0.3%


def test_switch_implication_printout():
    sim = 10.8334
    same = pc.switch_implication(sim, sim)
    assert "= 1.0000" in same and "sim -0.849 -> real -0.849" in same and "INSIDE" in same
    stiff = pc.switch_implication(1.1 * sim, sim)  # faster real pendulum: s shifts by 0.1*omega*phi
    assert "shift -0.27" in stiff and "(omega_real/omega_sim)^2 = 1.2100" in stiff
