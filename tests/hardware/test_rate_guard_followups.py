"""Rate-guard follow-ups from review SR1 (2026-12-03): L3 non-finite dt, L6 seeded model accel
window, M2 model/measured consistency, M1 joint-velocity oscillation guard, L4 refusal.

Offline only: synthetic monitors, fakes, and (when present) saved real captures."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hardware.safety import CartesianMoveLimits, CartesianMoveMonitor  # noqa: E402

DT = 0.002
# J: joints 0..2 drive the reference point linearly along x, y, z; no rotation.
J_LIN = np.zeros((6, 6))
J_LIN[:3, :3] = np.eye(3)
POSE0 = np.array([0.4, -0.3, 0.3, 0.0, 0.0, 0.0])

REAL = Path("/common/users/ss5772/real_Cartpole/outputs/real_pendulum")
CAPTURES = {
    "still": REAL / "state_noise_goal1_still.jsonl",
    "tq_p05": REAL / "xport_tq_p05" / "trace.jsonl",
    "tunedv1_p05": REAL / "xport_tunedv1_p05" / "trace.jsonl",
    "vel_p02": REAL / "xport_vel_p02" / "trace.jsonl",
    "vel_p02_nr": REAL / "xport_vel_p02_nr" / "trace.jsonl",
}
MODELRATE_CONFIG = REPO / "config" / "ur5e_real_pendulum_goal1_osc_tuned_v2_modelrate.yaml"


def _limits(**kw):
    base = dict(max_off_axis_drift_m=10.0, max_waypoint_jump_m=10.0, qd_max_radps=10.0,
                max_tcp_speed_mps=10.0, max_tcp_accel_mps2=50.0)
    base.update(kw)
    return CartesianMoveLimits(**base)


def _check(m, pose, qd, dt=DT, jacobian=None):
    return m.check(q=np.zeros(6), qd=qd, tcp_pose=pose, target_tcp_pose=pose, orientation_error_rad=0.0,
                   axis_target_moving=True, dt_s=dt, jacobian=jacobian)


# ---------------------------------------------------------------- L3: non-finite dt
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("source", ["finite_difference", "model"])
def test_non_finite_dt_trips_and_does_not_poison_later_cycles(bad, source):
    m = CartesianMoveMonitor(_limits(tcp_rate_source=source, accel_max_consecutive_violations=1,
                                     speed_max_consecutive_violations=1, max_tcp_speed_mps=0.5))
    model_kw = {"model_reference_position": POSE0[:3]} if source == "model" else {}
    m.set_start(POSE0, 0, **model_kw)
    pose = POSE0.copy()
    jac = J_LIN if source == "model" else None
    assert _check(m, pose, np.zeros(6), jacobian=jac).ok
    d = _check(m, pose, np.zeros(6), dt=bad, jacobian=jac)
    assert not d.ok and "dt_s is not finite" in d.reason
    assert np.isfinite(m._corrected_clock_s)
    # a later runaway still trips: 1 m/s along x (speed limit 0.5)
    v = 1.0
    tripped = False
    for _ in range(10):
        pose = pose.copy()
        pose[0] += v * DT
        d = _check(m, pose, np.array([v, 0, 0, 0, 0, 0]), jacobian=jac)
        if not d.ok and ("speed" in d.reason.lower() or "accel" in d.reason.lower()):
            tripped = True
            break
    assert tripped, d.reason


def test_non_numeric_dt_trips():
    m = CartesianMoveMonitor(_limits())
    m.set_start(POSE0, 0)
    d = _check(m, POSE0, np.zeros(6), dt=None)
    assert not d.ok and "not finite" in d.reason


# ---------------------------------------------------------------- L6: seeded model accel window
def test_model_accel_window_seeded_with_start_velocity_is_live_on_cycle_one():
    lim = _limits(tcp_rate_source="model", accel_gap_cycles=5, max_tcp_accel_mps2=2.0,
                  accel_max_consecutive_violations=1)
    qd0 = np.array([0.2, 0, 0, 0, 0, 0])   # moving at 0.2 m/s when the monitor starts
    seeded = CartesianMoveMonitor(lim)
    seeded.set_start(POSE0, 0, model_reference_position=POSE0[:3], start_qd=qd0, start_jacobian=J_LIN,
                     nominal_dt_s=DT)
    unseeded = CartesianMoveMonitor(lim)
    unseeded.set_start(POSE0, 0, model_reference_position=POSE0[:3])
    # cycle 1: the arm reads stopped dead -> 0.2 m/s change in one cycle (100 m/s^2 over 2 ms, 20 over 10 ms)
    d_seeded = _check(seeded, POSE0, np.zeros(6), jacobian=J_LIN)
    d_unseeded = _check(unseeded, POSE0, np.zeros(6), jacobian=J_LIN)
    assert d_seeded.details["tcp_accel_mps2"] is not None and d_seeded.details["tcp_accel_mps2"] > 2.0
    assert not d_seeded.ok and "acceleration" in d_seeded.reason.lower()
    assert d_unseeded.details["tcp_accel_mps2"] is None and d_unseeded.ok


def test_seeded_window_at_steady_velocity_reads_zero_accel():
    lim = _limits(tcp_rate_source="model", accel_gap_cycles=5)
    qd0 = np.array([0.1, 0, 0, 0, 0, 0])
    m = CartesianMoveMonitor(lim)
    m.set_start(POSE0, 0, model_reference_position=POSE0[:3], start_qd=qd0, start_jacobian=J_LIN, nominal_dt_s=DT)
    pose = POSE0.copy()
    pose[0] += 0.1 * DT
    d = _check(m, pose, qd0, jacobian=J_LIN)
    assert d.ok and d.details["tcp_accel_mps2"] == pytest.approx(0.0, abs=1e-9)


def test_seeding_needs_all_three_arguments():
    m = CartesianMoveMonitor(_limits(tcp_rate_source="model"))
    with pytest.raises(ValueError, match="needs start_qd, start_jacobian and nominal_dt_s"):
        m.set_start(POSE0, 0, model_reference_position=POSE0[:3], start_qd=np.zeros(6), start_jacobian=J_LIN)
    with pytest.raises(ValueError, match="nominal_dt_s must be positive"):
        m.set_start(POSE0, 0, model_reference_position=POSE0[:3], start_qd=np.zeros(6), start_jacobian=J_LIN,
                    nominal_dt_s=float("nan"))


# ---------------------------------------------------------------- M2: model/measured consistency
def _drive(m, v_true, qd_reported, n):
    pose = POSE0.copy()
    out = []
    for _ in range(n):
        pose = pose.copy()
        pose[:3] += np.asarray(v_true) * DT
        out.append(_check(m, pose, qd_reported, jacobian=J_LIN))
    return out


def test_consistent_model_motion_does_not_trip():
    m = CartesianMoveMonitor(_limits(tcp_rate_source="model"))
    m.set_start(POSE0, 0, model_reference_position=POSE0[:3])
    v = np.array([0.3, -0.1, 0.05])
    ds = _drive(m, v, np.r_[v, 0, 0, 0], 200)
    assert all(d.ok for d in ds), [d.reason for d in ds if not d.ok][:1]
    assert max(d.details.get("model_measured_mismatch_m", 0.0) for d in ds) < 1e-9


def test_zeroed_qd_while_tcp_moves_trips_mismatch():
    lim = _limits(tcp_rate_source="model")
    m = CartesianMoveMonitor(lim)
    m.set_start(POSE0, 0, model_reference_position=POSE0[:3])
    ds = _drive(m, [0.2, 0, 0], np.zeros(6), 40)   # TCP moves at 0.2 m/s; the model says 0
    first = next(i for i, d in enumerate(ds) if not d.ok)
    assert "model/measured TCP motion mismatch" in ds[first].reason
    # 0.2 m/s * 2 ms * 20 cycles = 8 mm > 3 mm: trips as soon as the window fills
    assert first == lim.model_consistency_window_cycles - 1
    # and the speed guard alone would never have seen it (model speed is 0)
    assert ds[first].details["tcp_speed_mps"] == 0.0


def test_slow_unmodelled_drift_below_threshold_does_not_trip():
    m = CartesianMoveMonitor(_limits(tcp_rate_source="model"))
    m.set_start(POSE0, 0, model_reference_position=POSE0[:3])
    ds = _drive(m, [0.05, 0, 0], np.zeros(6), 100)   # 2 mm per 20-cycle window < 3 mm
    assert all(d.ok for d in ds)


def test_consistency_check_off_under_finite_difference():
    m = CartesianMoveMonitor(_limits())
    m.set_start(POSE0, 0)
    ds = _drive(m, [0.2, 0, 0], np.zeros(6), 40)
    assert all("mismatch" not in (d.reason or "") for d in ds)


# ---------------------------------------------------------------- M1: oscillation guard
def _qd_series(f_hz, amp, n, drift=0.0):
    t = np.arange(n) * DT
    qd = np.zeros((n, 6))
    qd[:, 3] = amp * np.sin(2 * np.pi * f_hz * t) + drift * t
    return qd


def _osc_monitor(limit=0.02, **kw):
    m = CartesianMoveMonitor(_limits(max_qd_hf_rms_radps=limit, **kw))
    m.set_start(POSE0, 0)
    return m


def test_40hz_oscillation_trips_and_slow_motion_does_not():
    m = _osc_monitor()
    reasons = [(_check(m, POSE0, r)).reason for r in _qd_series(40.0, 0.05, 200)]
    assert any(r and "joint velocity oscillation" in r for r in reasons)
    m = _osc_monitor()
    # 2 Hz, 2 rad/s swing: large but low-frequency -> HF RMS ~0.01, below 0.02
    reasons = [(_check(m, POSE0, r)).reason for r in _qd_series(2.0, 2.0, 1000)]
    assert not any(r and "oscillation" in r for r in reasons)


def test_oscillation_guard_off_by_default():
    m = CartesianMoveMonitor(_limits())
    m.set_start(POSE0, 0)
    ds = [_check(m, POSE0, r) for r in _qd_series(40.0, 0.5, 200)]
    assert all("qd_hf_rms_radps" not in d.details for d in ds)


def test_oscillation_metric_matches_a_direct_computation():
    rng = np.random.default_rng(0)
    qd = rng.normal(0, 0.01, (300, 6))
    m = _osc_monitor(limit=1e9, qd_hf_avg_cycles=13, qd_hf_window_cycles=50)
    got = [_check(m, POSE0, r).details.get("qd_hf_rms_radps") for r in qd]
    # hf_osc_rms (centered 13-sample mean removed), delayed 6 samples: hp[i] belongs to sample i-6
    hp = {i: qd[i - 6] - qd[i - 12: i + 1].mean(axis=0) for i in range(12, len(qd))}
    for i in (61, 120, 299):
        want = np.sqrt(np.mean([hp[k] ** 2 for k in range(i - 49, i + 1)], axis=0)).max()
        assert got[i] == pytest.approx(want, rel=1e-9)
    assert got[60] is None


def test_oscillation_metric_equals_offline_hf_osc_rms_on_its_interior():
    """Same numbers as tools/diagnostics/goal1_osc_gain_search.py::hf_osc_rms (window 50 here)."""
    rng = np.random.default_rng(1)
    qd = rng.normal(0, 0.02, (400, 6)) + np.sin(np.arange(400) * 0.01)[:, None]
    m = _osc_monitor(limit=1e9)
    got = np.array([_check(m, POSE0, r).details.get("qd_hf_rms_radps") or np.nan for r in qd])
    k = 13
    c = np.cumsum(np.vstack([np.zeros((1, 6)), qd]), axis=0)
    hp_off = qd[6:-6] - (c[k:] - c[:-k]) / k              # centered, interior samples 6..393
    i = 300                                               # monitor index; its window = samples 300-6-49 .. 300-6
    want = np.sqrt(np.mean(hp_off[i - 6 - 49 - 6: i - 6 + 1 - 6] ** 2, axis=0)).max()
    assert got[i] == pytest.approx(want, rel=1e-9)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan")])
def test_oscillation_limit_validated(bad):
    with pytest.raises(ValueError, match="max_qd_hf_rms_radps"):
        CartesianMoveLimits(max_qd_hf_rms_radps=bad).validate()


def test_mismatch_limit_validated():
    with pytest.raises(ValueError, match="max_model_measured_mismatch_m"):
        CartesianMoveLimits(max_model_measured_mismatch_m=0.0).validate()
    with pytest.raises(ValueError, match="model_consistency_window_cycles"):
        CartesianMoveLimits(model_consistency_window_cycles=0).validate()


# ---------------------------------------------------------------- envelopes in the modelrate config
def _modelrate_stage_limits():
    from hardware import pendulum_osc_transport as pot

    cfg = pot.load_pendulum_osc_config(MODELRATE_CONFIG)
    return {s: cfg.envelope_for(s).move_limits for s in ("r2_damp", "r3_catch", "r3_flip_hold", "r1_shadow")}


def test_modelrate_envelopes_enable_the_oscillation_guard():
    lims = _modelrate_stage_limits()
    for stage, lim in lims.items():
        assert lim.max_qd_hf_rms_radps is not None, stage
        assert lim.qd_hf_avg_cycles == 13 and lim.qd_hf_window_cycles == 50
        CartesianMoveMonitor(lim)
    raw = yaml.safe_load(MODELRATE_CONFIG.read_text())
    text = MODELRATE_CONFIG.read_text()
    assert "max_qd_hf_rms_radps" in text and text.count("# ASSUMED: oscillation guard") >= 1
    assert all("max_qd_hf_rms_radps" in raw["envelopes"][s] for s in lims)


# ---------------------------------------------------------------- real captures (saved data, offline)
def _load_capture(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    t = np.array([r.get("time_s", r.get("t_s")) for r in rows], float)
    return t - t[0], rows


class _TraceClock:
    """Stands in for hardware.safety's ``time`` module: monotonic_ns follows the capture's own
    timestamps, so a replay is not affected by how loaded the test host is."""

    def __init__(self):
        import time as _real
        self._real = _real
        self.ns = 0

    def monotonic_ns(self):
        return self.ns

    def __getattr__(self, name):
        return getattr(self._real, name)


def _replay(name, lim):
    from hardware import safety as hw_safety
    from hardware.local_dynamics import LocalPinocchioFastDynamics

    path = CAPTURES[name]
    if not path.exists():
        pytest.skip(f"real capture not present: {path}")
    dyn = LocalPinocchioFastDynamics()
    t, rows = _load_capture(path)
    clock = _TraceClock()
    mp = pytest.MonkeyPatch()
    mp.setattr(hw_safety, "time", clock)
    try:
        return _replay_rows(t, rows, lim, dyn, clock)
    finally:
        mp.undo()


def _replay_rows(t, rows, lim, dyn, clock):
    m = CartesianMoveMonitor(lim)
    q0 = np.array(rows[0]["q"])
    m.set_start(rows[0]["tcp_pose"], 0, model_reference_position=dyn.site_position(q0), start_qd=rows[0]["qd"],
                start_jacobian=dyn.jacobian(q0), nominal_dt_s=float(np.median(np.diff(t))))
    out = []
    for i in range(1, len(rows)):
        clock.ns = int(round(t[i] * 1e9))
        q = np.array(rows[i]["q"])
        d = m.check(q=q, qd=rows[i]["qd"], tcp_pose=rows[i]["tcp_pose"], target_tcp_pose=rows[i]["tcp_pose"],
                    orientation_error_rad=0.0, axis_target_moving=True, dt_s=float(t[i] - t[i - 1]),
                    jacobian=dyn.jacobian(q))
        out.append((float(t[i]), d))
    return out


@pytest.mark.parametrize("name", sorted(CAPTURES))
def test_model_measured_consistency_has_no_false_trip_on_real_captures(name):
    pytest.importorskip("pinocchio")
    lim = CartesianMoveLimits(tcp_rate_source="model", max_tcp_speed_mps=100.0, max_tcp_accel_mps2=1e4,
                              max_off_axis_drift_m=10.0, max_waypoint_jump_m=10.0, qd_max_radps=10.0)
    res = _replay(name, lim)
    worst = max(d.details.get("model_measured_mismatch_m", 0.0) for _, d in res)
    assert all(d.ok for _, d in res), next(d.reason for _, d in res if not d.ok)
    assert worst < lim.max_model_measured_mismatch_m / 5.0, worst


@pytest.mark.parametrize("stage", ["r2_damp", "r3_catch", "r3_flip_hold", "r1_shadow"])
@pytest.mark.parametrize("name", ["still", "tq_p05", "tunedv1_p05", "vel_p02", "vel_p02_nr"])
def test_oscillation_guard_on_real_captures(name, stage):
    """tuned_v1 (the real 40 Hz oscillation, finite-difference accel trip at t=0.982 s) trips
    before that under every stage's threshold; the clean captures do not trip."""
    pytest.importorskip("pinocchio")
    lim = _modelrate_stage_limits()[stage]
    lim = CartesianMoveLimits(tcp_rate_source="model", max_tcp_speed_mps=100.0, max_tcp_accel_mps2=1e4,
                              max_off_axis_drift_m=10.0, max_waypoint_jump_m=10.0, qd_max_radps=10.0,
                              max_qd_hf_rms_radps=lim.max_qd_hf_rms_radps,
                              qd_hf_avg_cycles=lim.qd_hf_avg_cycles, qd_hf_window_cycles=lim.qd_hf_window_cycles)
    res = _replay(name, lim)
    trips = [(t, d.reason) for t, d in res if not d.ok]
    if name == "tunedv1_p05":
        assert trips and "joint velocity oscillation" in trips[0][1]
        assert trips[0][0] < (0.93 if stage == "r2_damp" else 0.982), trips[0]
    else:
        assert not trips, trips[:1]


# ---------------------------------------------------------------- L4: refusal before connecting
@pytest.mark.parametrize("override", ["accel_gap_cycles_override", "speed_lowpass_alpha_override",
                                      "speed_limit_gap_cycles_override", "speed_limit_lowpass_alpha_override"])
def test_direct_torque_refuses_rate_filter_overrides_under_model(tmp_path, override):
    from hardware.direct_torque_transport import run_x_transport_direct_torque

    class NoConnect:
        def __getattr__(self, name):
            raise AssertionError(f"link.{name} touched before the refusal")

    value = 5 if "cycles" in override else 0.2
    with pytest.raises(ValueError, match="direct_torque transport refused: TCP rate filtering overrides"):
        run_x_transport_direct_torque(
            NoConnect(), config_path=MODELRATE_CONFIG, target_x_delta_m=0.0, move_duration_s=0.02,
            duration_s=0.03, output_dir=tmp_path, motion_opt_in=True, record_latency=False,
            dynamics_source="local", enable_residual_observer=False, **{override: value},
        )
