"""expand_mass_matrix picks a dense-mass-matrix method that is correct on the installed MuJoCo, and
survives bindings where MjData has no ``qM`` field (thinkrobot's MuJoCo raised AttributeError there)."""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import simulation.ur5e_mujoco_torque as sim  # noqa: E402

SCENE = REPO_ROOT / "assets" / "ur5e_torque" / "scene.xml"


def _ur5e_at(q):
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    data.qpos[:6] = q
    mujoco.mj_forward(model, data)
    return model, data


def test_expand_mass_matrix_matches_mulm_reference_on_the_ur5e():
    model, data = _ur5e_at([-2.3688, -2.1801, -1.8838, -0.7962, -1.5707963267948966, 0.0206])
    full = sim.expand_mass_matrix(model, data)
    ref = sim._mass_matrix_by_mulm(model, data)
    assert np.allclose(full, ref, rtol=1e-10, atol=1e-12)
    assert np.allclose(full, full.T, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(full) > 0.0)


def _detect_with(monkeypatch, calls):
    monkeypatch.setattr(sim, "_FULLM_CALLS", calls)
    return sim._detect_fullm_signature()


def _missing_qm(model, data, dst):
    raise AttributeError("'mujoco._structs.MjData' object has no attribute 'qM'")


def test_a_binding_without_qm_falls_through_to_the_next_spelling(monkeypatch):
    good = lambda model, data, dst: dst.__setitem__(slice(None), sim._mass_matrix_by_mulm(model, data))  # noqa: E731
    assert _detect_with(monkeypatch, {"no_qm": _missing_qm, "good": good}) == "good"


def test_a_spelling_that_fills_the_wrong_matrix_is_rejected(monkeypatch):
    wrong = lambda model, data, dst: dst.__setitem__(slice(None), np.eye(model.nv))  # noqa: E731
    assert _detect_with(monkeypatch, {"wrong": wrong, "no_qm": _missing_qm}) == "mulm_columns"


def test_mulm_column_fallback_is_used_by_expand_mass_matrix(monkeypatch):
    model, data = _ur5e_at([0.1, -1.2, 1.0, -0.5, 0.4, 0.2])
    monkeypatch.setattr(sim, "_FULLM_SIGNATURE", "mulm_columns")
    full = sim.expand_mass_matrix(model, data)
    assert np.allclose(full, sim._mass_matrix_by_mulm(model, data), rtol=0, atol=0)
    assert full.shape == (model.nv, model.nv)
