"""tools/workspace_teach_in.py: plane fitting, signs, margin, contradictions, YAML round trip,
replay, stillness rejection, trajectory check, receive-only source assertion. No robot, no network."""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools"))

import workspace_teach_in as wti  # noqa: E402
from controller_core.workspace_volume import workspace_volume_from_section  # noqa: E402

TS = "2026-12-03T12:00:00+00:00"
NOW = lambda: TS  # noqa: E731


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def clock(self):
        return self.t

    def sleep(self, dt):
        self.t += dt


def plane(name, normal, point):
    return wti.make_plane(name, normal, point, timestamp=TS)


def closing_planes(*, x=1.0, y=1.0, z_top=1.0, z_floor=None, skip=()):
    """Far planes that close a region (written volumes must be closed); names not in ``skip``."""
    zm = 0.5 * z_top  # side-plane points at mid height, inside any floor/ceiling used here
    out = [plane("far_x_max", (1, 0, 0), (x, 0, zm)), plane("far_x_min", (-1, 0, 0), (-x, 0, zm)),
           plane("far_y_max", (0, 1, 0), (0, y, zm)), plane("far_y_min", (0, -1, 0), (0, -y, zm)),
           plane("far_ceiling", (0, 0, 1), (0, 0, z_top))]
    if z_floor is not None:
        out.append(plane("far_floor", (0, 0, -1), (0, 0, z_floor)))
    return [p for p in out if p.name not in skip]


def volume_for(planes, margin=0.0):
    text = wti.render_yaml(planes, margin, generated_at=TS)
    return wti.verify_roundtrip(text, planes, margin)


# ------------------------------------------------------------------ parsing / plane fitting / signs
@pytest.mark.parametrize(
    "kw,expected",
    [("+x", (1, 0, 0)), ("-x", (-1, 0, 0)), ("+y", (0, 1, 0)), ("-y", (0, -1, 0)), ("+z", (0, 0, 1)), ("-Z", (0, 0, -1))],
)
def test_keyword_normals(kw, expected):
    assert wti.normal_from_keyword(kw) == tuple(float(v) for v in expected)


def test_parse_command_variants():
    assert wti.parse_command("wall +y") == ("add", ("wall", (0.0, 1.0, 0.0)))
    assert wti.parse_command("floor -z") == ("add", ("floor", (0.0, 0.0, -1.0)))
    kind, (name, n) = wti.parse_command("side 0 3 4")
    assert (kind, name) == ("add", "side")
    assert n == pytest.approx((0.0, 0.6, 0.8))
    for word in ("undo", "list", "done", "quit", "help"):
        assert wti.parse_command(word) == (word, None)
    assert wti.parse_command("   ") == ("empty", None)


@pytest.mark.parametrize("bad", ["wall y", "wall +w", "wall 0 0 0 0", "done +x", "wall 0 0 0", "a b c", "w@ll +y", "wall 1 x 0"])
def test_parse_command_rejects(bad):
    with pytest.raises(wti.TeachInError):
        wti.parse_command(bad)


def test_offset_is_normal_dot_point_and_signs():
    wall = plane("wall", wti.normal_from_keyword("+y"), (0.1, 0.40, 0.3))
    floor = plane("floor", wti.normal_from_keyword("-z"), (0.0, 0.0, 0.05))
    assert wall.offset_m == pytest.approx(0.40)
    assert floor.offset_m == pytest.approx(-0.05)  # keep z >= 0.05
    vol = volume_for([wall, floor])
    assert vol.check({"p": (0.0, 0.0, 0.20)}).ok          # in front of the wall, above the floor
    assert not vol.check({"p": (0.0, 0.50, 0.20)}).ok     # beyond the wall (+y side)
    assert not vol.check({"p": (0.0, 0.0, 0.00)}).ok      # below the floor
    # the taught points lie exactly ON their planes
    assert vol.check({"w": wall.point}).clearances["w"]["wall"] == pytest.approx(0.0, abs=1e-9)
    assert vol.check({"f": floor.point}).clearances["f"]["floor"] == pytest.approx(0.0, abs=1e-9)


def test_free_normal_is_normalized_and_offset_uses_unit_normal():
    p = plane("diag", (0.0, 2.0, 2.0), (0.0, 0.5, 0.5))
    assert np.linalg.norm(p.normal) == pytest.approx(1.0)
    assert p.offset_m == pytest.approx(math.sqrt(0.5))
    vol = volume_for([p])
    assert vol.planes[0].offset_m == pytest.approx(math.sqrt(0.5), abs=1e-6)
    assert vol.check({"on": p.point}).clearances["on"]["diag"] == pytest.approx(0.0, abs=1e-6)


def test_margin_shrinks_inward():
    floor = plane("floor", (0, 0, -1), (0.0, 0.0, 0.05))
    vol = volume_for([floor], margin=0.03)
    assert vol.margin_m == pytest.approx(0.03)
    assert vol.check({"p": (0, 0, 0.09)}).ok           # 4 cm above the floor plane: inside
    assert not vol.check({"p": (0, 0, 0.07)}).ok       # 2 cm above: inside the plane but within the margin
    assert vol.check({"p": (0, 0, 0.08)}).min_clearance_m == pytest.approx(0.0, abs=1e-9)


def test_name_validation():
    for bad in ("", "undo", "DONE", "has space", "a/b"):
        with pytest.raises(wti.TeachInError):
            wti.validate_name(bad)
    assert wti.validate_name("wall_2.east-1") == "wall_2.east-1"


# ------------------------------------------------------------------ contradictions
def test_contradiction_detected_between_opposed_planes():
    floor = plane("floor", (0, 0, -1), (0, 0, 0.30))      # keep z >= 0.30
    ceiling = plane("ceiling", (0, 0, 1), (0, 0, 0.10))   # keep z <= 0.10
    contra, _ = wti.check_contradictions([floor, ceiling], 0.03)
    assert {(c["point"], c["plane"]) for c in contra} == {("floor", "ceiling"), ("ceiling", "floor")}
    assert all(c["clearance_m"] < 0 for c in contra)


def test_consistent_planes_no_contradiction_and_margin_warning():
    wall = plane("wall", (0, 1, 0), (0.0, 0.40, 0.20))
    floor = plane("floor", (0, 0, -1), (0.0, 0.0, 0.05))
    far_point_floor = plane("floor", (0, 0, -1), (0.0, 0.39, 0.05))  # 1 cm inside the wall plane
    contra, warns = wti.check_contradictions([wall, floor], 0.03)
    assert contra == [] and warns == []
    contra, warns = wti.check_contradictions([wall, far_point_floor], 0.03)
    assert contra == []
    assert [(w["point"], w["plane"]) for w in warns] == [("floor", "wall")]
    assert warns[0]["clearance_m"] == pytest.approx(0.01)


def test_point_exactly_on_other_plane_is_not_a_contradiction():
    a = plane("a", (1, 0, 0), (0.5, 0.0, 0.0))
    b = plane("b", (0, 1, 0), (0.5, 0.3, 0.0))  # a's point is y=0 (inside b: y<=0.3); b's point x=0.5 is ON a
    contra, _ = wti.check_contradictions([a, b], 0.0)
    assert contra == []


# ------------------------------------------------------------------ YAML round trip / finalize
def test_yaml_round_trip_and_header():
    planes = [plane("wall", (0, 1, 0), (0.1, 0.4, 0.2)), plane("floor", (0, 0, -1), (0.0, 0.0, 0.05))]
    text = wti.render_yaml(planes, 0.03, generated_at=TS)
    assert TS in text and "# taught wall:" in text and "# taught floor:" in text
    doc = yaml.safe_load(text)
    sec = doc["controller"]["safety"]["workspace_volume"]
    assert sec["frame"] == "base" and sec["margin_m"] == 0.03
    vol = workspace_volume_from_section(sec)
    assert [p.name for p in vol.planes] == ["wall", "floor"]
    assert vol.planes[1].offset_m == pytest.approx(-0.05)
    wti.verify_roundtrip(text, planes, 0.03)


def test_roundtrip_detects_tampering():
    planes = [plane("wall", (0, 1, 0), (0.1, 0.4, 0.2))]
    text = wti.render_yaml(planes, 0.03, generated_at=TS).replace("offset_m: 0.4", "offset_m: 0.9")
    with pytest.raises(wti.TeachInError):
        wti.verify_roundtrip(text, planes, 0.03)


def test_finalize_writes_new_file_and_refuses_overwrite(tmp_path):
    planes = [plane("wall", (0, 1, 0), (0.1, 0.4, 0.2)), plane("floor", (0, 0, -1), (0.0, 0.0, 0.05))]
    planes += closing_planes(skip=("far_y_max",))
    out = tmp_path / "vol.yaml"
    msgs = []
    rep = wti.finalize(planes, margin_m=0.03, out_path=out, start_xyz=(0.0, 0.0, 0.3), start_source="t", print_fn=msgs.append)
    assert rep.ok and out.exists() and rep.start_check["status"] == "ok"
    first = out.read_text()
    rep2 = wti.finalize(planes, margin_m=0.03, out_path=out, start_xyz=(0.0, 0.0, 0.3), start_source="t", print_fn=msgs.append)
    assert not rep2.ok and out.read_text() == first
    rep3 = wti.finalize(planes, margin_m=0.03, out_path=out, start_xyz=(0.0, 0.0, 0.3), start_source="t", overwrite=True, print_fn=msgs.append)
    assert rep3.ok


def test_finalize_refuses_on_contradiction_and_writes_nothing(tmp_path):
    planes = [plane("floor", (0, 0, -1), (0, 0, 0.30)), plane("ceiling", (0, 0, 1), (0, 0, 0.10))]
    out = tmp_path / "vol.yaml"
    rep = wti.finalize(planes, margin_m=0.03, out_path=out, start_xyz=None, start_source="none", print_fn=lambda *_: None)
    assert not rep.ok and rep.contradictions and not out.exists()


def test_start_pose_must_be_inside_with_margin(tmp_path):
    planes = [plane("floor", (0, 0, -1), (0, 0, 0.05))] + closing_planes()
    out = tmp_path / "vol.yaml"
    # 2 cm above the floor plane < 3 cm margin -> fail, nothing written
    rep = wti.finalize(planes, margin_m=0.03, out_path=out, start_xyz=(0, 0, 0.07), start_source="t", print_fn=lambda *_: None)
    assert not rep.ok and rep.start_check["status"] == "outside" and not out.exists()
    assert rep.start_check["raw_clearance_m"] == pytest.approx(0.02)
    # exactly the margin passes
    rep = wti.finalize(planes, margin_m=0.03, out_path=out, start_xyz=(0, 0, 0.0801), start_source="t", print_fn=lambda *_: None)
    assert rep.ok and out.exists()


def test_start_pose_unchecked_is_fatal_and_writes_nothing(tmp_path):
    planes = [plane("floor", (0, 0, -1), (0, 0, 0.05))] + closing_planes()
    msgs = []
    out = tmp_path / "v.yaml"
    rep = wti.finalize(planes, margin_m=0.03, out_path=out, start_xyz=None, start_source="none",
                       start_note="no FK", print_fn=msgs.append)
    assert not rep.ok and rep.start_check["status"] == "unchecked" and not out.exists()
    assert any("UNCHECKED" in m for m in msgs)
    assert any("START POSE UNCHECKED" in m for m in rep.messages)


@pytest.mark.parametrize("n_planes", [1, 2, 5])
def test_finalize_refuses_an_open_volume_and_writes_nothing(tmp_path, n_planes):
    planes = ([plane("floor", (0, 0, -1), (0, 0, 0.05))] + closing_planes())[:n_planes]
    out = tmp_path / "v.yaml"
    msgs = []
    rep = wti.finalize(planes, margin_m=0.03, out_path=out, start_xyz=(0, 0, 0.3), start_source="t", print_fn=msgs.append)
    assert not rep.ok and not out.exists()
    assert any(m.startswith("NOT A CLOSED VOLUME: workspace volume is UNBOUNDED") for m in rep.messages), rep.messages
    # one more plane closes it -> written
    planes6 = [plane("floor", (0, 0, -1), (0, 0, 0.05))] + closing_planes()
    assert wti.finalize(planes6, margin_m=0.03, out_path=out, start_xyz=(0, 0, 0.3), start_source="t",
                        print_fn=msgs.append).ok


def test_start_q_checks_every_body_point_and_reports_them(tmp_path):
    q0 = np.array([-2.3688, -2.1801, -1.8838, -0.7962, -1.5707963, 0.0206])
    model = wti.point_model_for_config(wti.DEFAULT_CONFIG)  # pendulum section -> hub/tool/sweep balls
    pts = model.point_set(q0)
    lo = pts.positions - pts.radii[:, None]
    hi = pts.positions + pts.radii[:, None]
    # A box 5 cm around every body ball (each face 2 cm beyond the 3 cm margin): passes.
    c = 0.5 * (lo.min(axis=0) + hi.max(axis=0))

    def at(axis, value):
        pt = c.copy()
        pt[axis] = value
        return tuple(pt)

    box = [plane("x_max", (1, 0, 0), at(0, hi[:, 0].max() + 0.05)), plane("x_min", (-1, 0, 0), at(0, lo[:, 0].min() - 0.05)),
           plane("y_max", (0, 1, 0), at(1, hi[:, 1].max() + 0.05)), plane("y_min", (0, -1, 0), at(1, lo[:, 1].min() - 0.05)),
           plane("ceiling", (0, 0, 1), at(2, hi[:, 2].max() + 0.05)), plane("floor", (0, 0, -1), at(2, lo[:, 2].min() - 0.05))]
    msgs = []
    rep = wti.finalize(box, margin_m=0.03, out_path=tmp_path / "a.yaml", start_xyz=None, start_source="q",
                       start_q=q0, point_model=model, print_fn=msgs.append)
    assert rep.ok, rep.messages
    sc = rep.start_check
    assert sc["points_checked"] == "body" and sc["min_clearance_m"] == pytest.approx(0.02, abs=2e-6)  # offsets rounded to 1 um in the YAML
    assert {b["point"] for b in sc["body_points"]} == set(pts.names) and "pendulum_sweep" in pts.names
    assert sum(1 for m in msgs if " clearance " in m and " to " in m) == len(pts.names)  # one line per body point
    # Pull the floor up by 3 cm: the flange alone would still pass, a body ball does not.
    i_low = int(np.argmin(lo[:, 2]))
    box[-1] = plane("floor", (0, 0, -1), at(2, lo[:, 2].min() - 0.05 + 0.03))
    rep = wti.finalize(box, margin_m=0.03, out_path=tmp_path / "b.yaml", start_xyz=None, start_source="q",
                       start_q=q0, point_model=model, print_fn=lambda *_: None)
    assert not rep.ok and not (tmp_path / "b.yaml").exists()
    assert rep.start_check["worst_point"] == pts.names[i_low] and rep.start_check["worst_plane"] == "floor"
    flange_only = wti.start_pose_check(rep.volume, model.flange(q0)[0], source="t")
    assert flange_only["ok"]  # the flange-only check would have missed it


def test_cli_default_start_is_config_arm_q_with_body_points(tmp_path):
    f = tmp_path / "taught.jsonl"
    write_jsonl(f, [{"name": "floor", "normal": "-z", "tcp_pose": [0.0, 0.0, -0.3]}]
                + [{"name": p.name, "normal": list(p.normal), "tcp_pose": list(p.point)} for p in closing_planes(x=1.0, y=1.0, z_top=1.2)])  # corners < 2 m extent cap
    msgs = []
    out = tmp_path / "vol.yaml"
    assert wti.main(["--from-jsonl", str(f), "--out", str(out), "--tcp-offset-in-flange-m", "0", "0", "0"],
                    print_fn=msgs.append) == 0, msgs
    assert any("pendulum.arm_q of ur5e_real_pendulum_goal1_osc.yaml, body" in m for m in msgs)
    assert any(m.strip().startswith("pendulum_sweep") for m in msgs)
    assert any("FLANGE" in m for m in msgs)


def test_replay_q_rows_use_fk_flange(tmp_path):
    q = [-2.3688, -2.1801, -1.8838, -0.7962, -1.5707963, 0.0206]
    f = tmp_path / "taught.jsonl"
    write_jsonl(f, [{"name": "floor", "normal": "-z", "q": q}, {"name": "w", "normal": "+y", "tcp_pose": [0, 0.4, 0.2]}])
    planes = wti.planes_from_jsonl(f, tcp_offset_in_flange_m=(0, 0, 0.03), now_fn=NOW)
    assert planes[0].point == pytest.approx(tuple(wti.start_flange_from_fk(q)), abs=1e-12)
    assert planes[0].point == pytest.approx((-0.5186, -0.3185, 0.2833), abs=5e-4)
    assert planes[1].point == pytest.approx((0, 0.4, 0.2))  # 3-vector tcp_pose: a flange position as given
    write_jsonl(f, [{"name": "floor", "normal": "-z", "q": [0, 1]}])
    with pytest.raises(wti.TeachInError, match="6 finite"):
        wti.planes_from_jsonl(f, tcp_offset_in_flange_m=(0, 0, 0), now_fn=NOW)


def test_start_flange_from_fk_matches_documented_pose():
    pytest.importorskip("mujoco")
    start = wti.start_flange_from_fk()
    assert start == pytest.approx([-0.5186, -0.3185, 0.2833], abs=5e-3)


# ------------------------------------------------------------------ stillness / sampling
def make_reader(clock, pose_fn):
    return lambda: pose_fn(clock.t)


def test_still_arm_is_averaged():
    fc = FakeClock()
    rng = np.random.default_rng(0)
    base = np.array([0.1, -0.2, 0.3])
    reader = make_reader(fc, lambda t: np.r_[base + rng.normal(0, 1e-5, 3), 0.0, 0.0, 0.0])
    s = wti.sample_flange_point(reader, tcp_offset_in_flange_m=(0, 0, 0), sleep=fc.sleep, clock=fc.clock)
    assert s.flange_xyz == pytest.approx(base, abs=2e-5)
    assert s.n_samples == wti.DEFAULT_SAMPLES and s.speed_mps < 1e-3
    assert fc.t == pytest.approx(wti.DEFAULT_WINDOW_S)


def test_moving_arm_is_rejected_and_slow_drift_accepted():
    fc = FakeClock()
    fast = make_reader(fc, lambda t: np.array([3e-3 * t, 0.0, 0.3, 0, 0, 0]))   # 3 mm/s
    with pytest.raises(wti.TeachInError, match="not still"):
        wti.sample_flange_point(fast, tcp_offset_in_flange_m=(0, 0, 0), sleep=fc.sleep, clock=fc.clock)
    fc2 = FakeClock()
    slow = make_reader(fc2, lambda t: np.array([0.5e-3 * t, 0.0, 0.3, 0, 0, 0]))  # 0.5 mm/s
    s = wti.sample_flange_point(slow, tcp_offset_in_flange_m=(0, 0, 0), sleep=fc2.sleep, clock=fc2.clock)
    assert s.speed_mps == pytest.approx(0.5e-3, rel=0.05)


def test_stillness_threshold_is_configurable():
    fc = FakeClock()
    r = make_reader(fc, lambda t: np.array([3e-3 * t, 0.0, 0.3, 0, 0, 0]))
    s = wti.sample_flange_point(r, tcp_offset_in_flange_m=(0, 0, 0), max_speed_mps=5e-3, sleep=fc.sleep, clock=fc.clock)
    assert s.speed_mps == pytest.approx(3e-3, rel=0.05)


def test_flange_correction_matches_independent_formula():
    # rotvec (pi, 0, 0): R = diag(1, -1, -1); offset (0, 0, 0.03) -> R @ offset = (0, 0, -0.03)
    tcp = [0.2, 0.1, 0.5, math.pi, 0.0, 0.0]
    out = wti.tcp_pose_to_flange_xyz(tcp, (0.0, 0.0, 0.03))
    assert out == pytest.approx([0.2, 0.1, 0.53], abs=1e-9)
    # zero offset: position unchanged
    assert wti.tcp_pose_to_flange_xyz(tcp, (0, 0, 0)) == pytest.approx([0.2, 0.1, 0.5])
    # 3-vector is taken as a flange position as given
    assert wti.tcp_pose_to_flange_xyz([1, 2, 3], (0, 0, 0.03)) == pytest.approx([1, 2, 3])


def test_sampling_applies_flange_correction():
    fc = FakeClock()
    reader = make_reader(fc, lambda t: np.array([0.2, 0.1, 0.5, math.pi, 0.0, 0.0]))
    s = wti.sample_flange_point(reader, tcp_offset_in_flange_m=(0, 0, 0.03), sleep=fc.sleep, clock=fc.clock)
    assert s.flange_xyz == pytest.approx([0.2, 0.1, 0.53], abs=1e-9)


# ------------------------------------------------------------------ interactive session (scripted)
def run_scripted(lines, pose_fn, **kw):
    fc = FakeClock()
    it = iter(lines)
    out = []
    planes = wti.run_session(
        make_reader(fc, pose_fn),
        tcp_offset_in_flange_m=(0, 0, 0),
        input_fn=lambda _p: next(it),
        print_fn=out.append,
        sleep=fc.sleep,
        clock=fc.clock,
        now_fn=NOW,
        **kw,
    )
    return planes, out


def test_session_record_list_undo_done():
    planes, out = run_scripted(
        ["wall +y", "floor -z", "list", "undo", "desk -x", "wall +y", "", "done"],
        lambda t: np.array([0.1, 0.4, 0.05, 0, 0, 0]),
    )
    names = [p.name for p in planes]
    # wall, floor recorded; floor undone; desk recorded; second 'wall' refused as duplicate
    assert names == ["wall", "desk"]
    assert any("already taught" in m for m in out)
    assert any("removed floor" in m for m in out)
    assert all(p.timestamp == TS for p in planes)


def test_session_rejects_moving_arm_and_records_nothing():
    planes, out = run_scripted(["wall +y", "done"], lambda t: np.array([0.01 * t, 0.4, 0.05, 0, 0, 0]))
    assert planes == []
    assert any("not still" in m for m in out)


def test_session_survives_read_failure_and_records_nothing():
    def boom(_t):
        raise RuntimeError("socket hiccup")

    planes, out = run_scripted(["wall +y", "done"], boom)
    assert planes == [] and any("nothing recorded" in m for m in out)


def test_session_quit_returns_none():
    planes, _ = run_scripted(["quit"], lambda t: np.zeros(6))
    assert planes is None


def test_session_eof_returns_none():
    fc = FakeClock()

    def eof(_p):
        raise EOFError

    assert wti.run_session(make_reader(fc, lambda t: np.zeros(6)), tcp_offset_in_flange_m=(0, 0, 0),
                           input_fn=eof, print_fn=lambda *_: None, sleep=fc.sleep, clock=fc.clock) is None


def test_session_bad_command_is_reported_not_fatal():
    planes, out = run_scripted(["wall y", "wall +y", "done"], lambda t: np.array([0.1, 0.4, 0.05, 0, 0, 0]))
    assert [p.name for p in planes] == ["wall"]
    assert any(m.startswith("refused:") for m in out)


# ------------------------------------------------------------------ replay
def write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_replay_planes(tmp_path):
    f = tmp_path / "taught.jsonl"
    write_jsonl(f, [
        {"name": "wall", "normal": "+y", "tcp_pose": [0.1, 0.40, 0.3, 0, 0, 0]},
        {"name": "floor", "normal": [0, 0, -1], "tcp_pose": [0.0, 0.0, 0.02, math.pi, 0.0, 0.0], "timestamp": "X"},
    ])
    planes = wti.planes_from_jsonl(f, tcp_offset_in_flange_m=(0, 0, 0.03), now_fn=NOW)
    assert [p.name for p in planes] == ["wall", "floor"]
    assert planes[0].source == "replay" and planes[0].timestamp == TS and planes[1].timestamp == "X"
    # floor row: flange z = 0.02 + 0.03 (rotvec pi about x flips the tool z offset)
    assert planes[1].point[2] == pytest.approx(0.05, abs=1e-9)
    assert planes[1].offset_m == pytest.approx(-0.05, abs=1e-9)


def test_replay_missing_key_and_bad_json(tmp_path):
    f = tmp_path / "bad.jsonl"
    write_jsonl(f, [{"name": "wall", "normal": "+y"}])
    with pytest.raises(wti.TeachInError, match="tcp_pose"):
        wti.planes_from_jsonl(f, tcp_offset_in_flange_m=(0, 0, 0), now_fn=NOW)
    f.write_text("{not json\n")
    with pytest.raises(wti.TeachInError, match="invalid JSON"):
        wti.planes_from_jsonl(f, tcp_offset_in_flange_m=(0, 0, 0), now_fn=NOW)


def test_cli_replay_end_to_end(tmp_path):
    f = tmp_path / "taught.jsonl"
    write_jsonl(f, [
        {"name": "wall", "normal": "+y", "tcp_pose": [0.1, 0.40, 0.3]},
        {"name": "floor", "normal": "-z", "tcp_pose": [0.0, 0.0, 0.05]},
    ] + [{"name": p.name, "normal": list(p.normal), "tcp_pose": list(p.point)} for p in closing_planes(skip=("far_y_max",))])
    out = tmp_path / "vol.yaml"
    msgs = []
    argv = ["--from-jsonl", str(f), "--out", str(out), "--start-tcp", "-0.5", "-0.3", "0.28", "--margin-m", "0.03",
            "--tcp-offset-in-flange-m", "0", "0", "0"]
    assert wti.main(argv, print_fn=msgs.append) == 0
    vol = workspace_volume_from_section(yaml.safe_load(out.read_text())["controller"]["safety"]["workspace_volume"])
    assert vol.margin_m == pytest.approx(0.03) and len(vol.planes) == 6
    assert any("no robot connection" in m for m in msgs)
    assert wti.main(argv, print_fn=msgs.append) == 1  # existing file is never overwritten silently
    assert wti.main(argv + ["--overwrite"], print_fn=msgs.append) == 0


def test_cli_start_outside_fails_and_writes_nothing(tmp_path):
    f = tmp_path / "taught.jsonl"
    write_jsonl(f, [{"name": "floor", "normal": "-z", "tcp_pose": [0.0, 0.0, 0.50]}])
    out = tmp_path / "vol.yaml"
    rc = wti.main(["--from-jsonl", str(f), "--out", str(out), "--start-tcp", "0", "0", "0.3",
                   "--tcp-offset-in-flange-m", "0", "0", "0"], print_fn=lambda *_: None)
    assert rc == 1 and not out.exists()


def test_default_output_path_is_new_and_not_an_existing_config():
    assert wti.DEFAULT_OUT.name == "workspace_volume_goal1_taught.yaml"
    assert not wti.DEFAULT_OUT.exists()


def test_tcp_offset_read_from_goal1_config():
    assert wti.tcp_offset_from_config(wti.DEFAULT_CONFIG) == pytest.approx((-0.001, 0.0013, 0.0312))
    assert wti.robot_ip_from_config(wti.DEFAULT_CONFIG) is not None


# ------------------------------------------------------------------ trajectory check
def make_volume():
    planes = [plane("wall", (0, 1, 0), (0.0, 0.40, 0.2)), plane("floor", (0, 0, -1), (0.0, 0.0, 0.05))]
    return volume_for(planes, margin=0.03)


def test_trajectory_check_min_clearance_and_violations(tmp_path):
    vol = make_volume()
    f = tmp_path / "traj.jsonl"
    write_jsonl(f, [
        {"t": 0.0, "ee_pos": [0, 0.0, 0.30]},                                   # floor clearance 0.30-0.05-0.03 = 0.22; wall .37
        {"t": 0.1, "ee_pos": [0, 0.30, 0.20], "pendulum_tip": [0, 0.30, 0.09]},  # tip floor clearance 0.09-0.08 = 0.01
        {"t": 0.2, "ee_pos": [0, 0.0, 0.30], "pendulum_tip": [0, 0.0, 0.06]},    # tip within margin of floor: -0.02
        {"t": 0.3, "ee_pos": [0, 0.5, 0.30]},                                   # past the wall by 0.13
        {"note": "no position here"},
    ])
    rep = wti.check_trajectory(vol, f)
    assert rep["n_rows"] == 5 and rep["n_rows_without_position"] == 1
    assert not rep["fits"] and rep["n_violating_rows"] == 2
    ee, tip = rep["points"]["flange"], rep["points"]["pendulum_tip"]
    assert ee["min_clearance_m"] == pytest.approx(0.40 - 0.03 - 0.5) and ee["min_clearance_plane"] == "wall"
    assert ee["min_clearance_row"] == 3 and ee["min_clearance_t"] == pytest.approx(0.3)
    assert [v["row"] for v in ee["first_violations"]] == [3]
    assert tip["min_clearance_m"] == pytest.approx(0.06 - 0.08) and tip["min_clearance_plane"] == "floor"
    assert [v["row"] for v in tip["first_violations"]] == [2]
    assert "UNVERIFIED" in rep["advisory"]


def test_trajectory_check_fits(tmp_path):
    vol = make_volume()
    f = tmp_path / "t.jsonl"
    write_jsonl(f, [{"ee_pos": [0, 0.1 * i / 10, 0.3]} for i in range(10)])
    rep = wti.check_trajectory(vol, f)
    assert rep["fits"] and rep["n_violating_rows"] == 0 and rep["min_clearance_m"] > 0


def test_trajectory_check_matches_volume_check_pointwise(tmp_path):
    vol = make_volume()
    rng = np.random.default_rng(1)
    pts = rng.uniform([-0.2, 0.0, 0.0], [0.2, 0.6, 0.5], size=(50, 3))
    f = tmp_path / "t.jsonl"
    write_jsonl(f, [{"ee_pos": p.tolist()} for p in pts])
    rep = wti.check_trajectory(vol, f)
    expect = min(vol.check({"p": p}).min_clearance_m for p in pts)
    assert rep["min_clearance_m"] == pytest.approx(expect, abs=1e-12)
    assert rep["n_violating_rows"] == sum(not vol.check({"p": p}).ok for p in pts)


def test_trajectory_check_tcp_pose_rows_are_flange_corrected(tmp_path):
    vol = make_volume()
    f = tmp_path / "t.jsonl"
    # tcp z 0.10, rotvec pi about x, offset 0.03 along tool z -> flange z = 0.13; floor clearance = 0.13-0.08 = 0.05
    write_jsonl(f, [{"tcp_pose": [0.0, 0.0, 0.10, math.pi, 0.0, 0.0]}])
    rep = wti.check_trajectory(vol, f, tcp_offset_in_flange_m=(0, 0, 0.03))
    assert rep["points"]["flange"]["min_clearance_m"] == pytest.approx(0.05, abs=1e-9)


def test_trajectory_check_nonfinite_fails_closed(tmp_path):
    vol = make_volume()
    f = tmp_path / "t.jsonl"
    f.write_text('{"ee_pos": [NaN, 0.0, 0.3]}\n')
    rep = wti.check_trajectory(vol, f)
    assert not rep["fits"]


def test_trajectory_check_no_usable_rows(tmp_path):
    f = tmp_path / "t.jsonl"
    write_jsonl(f, [{"foo": 1}])
    with pytest.raises(wti.TeachInError):
        wti.check_trajectory(make_volume(), f)


def test_finalize_includes_trajectory_report(tmp_path):
    planes = [plane("wall", (0, 1, 0), (0.0, 0.40, 0.2)), plane("floor", (0, 0, -1), (0.0, 0.0, 0.05))]
    planes += closing_planes(skip=("far_y_max",))
    f = tmp_path / "t.jsonl"
    write_jsonl(f, [{"ee_pos": [0, 0.5, 0.3]}])
    msgs = []
    rep = wti.finalize(planes, margin_m=0.03, out_path=tmp_path / "v.yaml", start_xyz=(0, 0, 0.3), start_source="t",
                       check_trajectory_path=f, print_fn=msgs.append)
    assert rep.ok  # the trajectory check is advisory: it never blocks writing
    assert rep.trajectory_check and not rep.trajectory_check["fits"]
    assert any("DOES NOT FIT" in m for m in msgs) and any("UNVERIFIED" in m for m in msgs)


# ------------------------------------------------------------------ receive-only source assertion
def test_tool_source_never_references_control_apis():
    src = (REPO_ROOT / "tools" / "workspace_teach_in.py").read_text(encoding="utf-8")
    for banned in ("RTDEControlInterface", "directTorque", "servoL", "moveJ", "speedL", "rtde_control", "servo_l", "move_j", "speed_l"):
        assert banned not in src, banned
    assert re.search(r"with_control\s*=\s*False", src)
    assert not re.search(r"with_control\s*=\s*True", src)
