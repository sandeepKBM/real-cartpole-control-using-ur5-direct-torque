"""Offline: add an encoder-latency ``predictor`` block to a Goal 1 params bundle.

The real host must not need MuJoCo, so the predictor's physics constants are computed HERE
(offline, from the compiled model) and stored in the bundle. They are computed exactly as
``tools.diagnostics.pendulum_goal1_cascade_sim.make_predictor`` does -- this script CALLS
``make_rig`` / ``make_predictor`` and reads the constructed predictor's attributes, so the
two cannot drift:

* ``i_pivot``, ``mgr``: ``derive_pendulum_constants(model, arm_q)`` (pivot inertia, m*g*r);
* ``c_cart``: ``measure_pivot_coupling(model, arm_q, hanging, [1, 0, 0])`` (MEASURED hinge
  force per unit world-X pivot accel at hanging; NOT ``-mgr/g``);
* ``b_visc``, ``coulomb``: ``dof_damping`` / ``dof_frictionloss`` of ``/pendulum_hinge``;
* ``hanging_angle``: ``resolve_equilibria(model, arm_q)``, cross-checked against the
  bundle's ``hanging_angle_sim`` (refuses on a mismatch > 1e-9 rad).

Model = the bundle's own ``asset`` + ``arm_q``. Values are SIM values (like the bundle's
``constants``): the real rod must be re-identified.

The output is a NEW file; the source bundle is never overwritten (refused). After writing,
the file is re-loaded through the REAL loader (``hardware.pendulum_osc_transport.
load_params_bundle`` + ``cascade_factory_from_params``) and every constant is asserted to
have reached the constructed ``Goal1Cascade`` predictor bit-for-bit.

    python tools/diagnostics/make_goal1_predictor_bundle.py \\
        --out config/real_pendulum_goal1_params_predictor.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SRC_DEFAULT = REPO_ROOT / "config" / "real_pendulum_goal1_params.json"
OUT_DEFAULT = REPO_ROOT / "config" / "real_pendulum_goal1_params_predictor.json"
#: Never written by this tool.
PROTECTED = (SRC_DEFAULT,)

#: Clamp ceiling for measured_age mode = hardware.pendulum_encoder.PendulumSensorLimits.max_age_ms
#: (the armed sensor monitor trips above it, so a larger latency is never acted on anyway).
DEFAULT_MAX_LATENCY_S = 0.005


def predictor_constants_from_model(bundle: dict) -> dict:
    """Constants exactly as ``pendulum_goal1_cascade_sim.make_predictor`` builds them."""
    from tools.diagnostics.pendulum_goal1_cascade_sim import make_predictor, make_rig

    rig = make_rig(pendulum_xml=REPO_ROOT / bundle["asset"], arm_q=bundle["arm_q"])
    hang = float(rig["hanging_angle"])
    if abs(hang - float(bundle["hanging_angle_sim"])) > 1e-9:
        raise ValueError(f"model hanging angle {hang!r} != bundle hanging_angle_sim "
                         f"{bundle['hanging_angle_sim']!r}: bundle and asset/arm_q disagree")
    p = make_predictor(rig["model"], rig["arm_q"], hang, rig["constants"])
    return {
        "i_pivot": p.i_pivot, "mgr": p.mgr, "c_cart": p.c_cart, "b_visc": p.b_visc,
        "coulomb": p.coulomb, "hanging_angle": p.hanging_angle,
        "coulomb_deadband": p.coulomb_deadband, "max_substep_s": p.max_substep_s,
        "history_s": p.history_s,
    }


def build_predictor_block(bundle: dict, *, latency_mode: str, max_latency_s: float,
                          assumed_latency_s: float | None, age_offset_s: float) -> dict:
    block = {"enabled": True, "latency_mode": latency_mode}
    if latency_mode == "fixed":
        if assumed_latency_s is None:
            raise ValueError("latency_mode fixed needs --assumed-latency-s")
        block["assumed_latency_s"] = float(assumed_latency_s)
    else:
        block["max_latency_s"] = float(max_latency_s)
        block["age_offset_s"] = float(age_offset_s)
    block.update(predictor_constants_from_model(bundle))
    block["provenance"] = (
        "tools/diagnostics/make_goal1_predictor_bundle.py: constants from the compiled model "
        f"({bundle['asset']}, bundle arm_q) exactly as pendulum_goal1_cascade_sim.make_predictor "
        "(c_cart MEASURED world-X coupling, b_visc/coulomb = hinge dof damping/frictionloss). SIM "
        "values. measured_age: tau = clamp(encoder_age + age_offset_s, 0, max_latency_s), where the "
        "real loop's encoder age is host-rx -> now (it EXCLUDES Arduino->host transit and estimator "
        "lag; age_offset_s=0 is ASSUMED). max_latency_s = PendulumSensorLimits.max_age_ms.")
    return block


def verify_through_real_loader(path: Path) -> dict:
    """Re-load ``path`` through the real loader; assert the predictor reached the cascade."""
    from controller_core.cartpole.real_contracts import PendulumCalibration
    from hardware.pendulum_osc_transport import cascade_factory_from_params, load_params_bundle

    params = load_params_bundle(path)
    cal = PendulumCalibration(
        zero_counts=0, sign=1, hanging_angle_sim=params["hanging_angle_sim"],
        inverted_angle_sim=params["inverted_angle_sim"], asset=params["asset"],
        arm_q=list(params["arm_q"]), source="make_goal1_predictor_bundle.verify")
    factory = cascade_factory_from_params(params, cal)
    blk = params["predictor"]
    report = {}
    for mode in ("flip_hold", "catch_only", "damp"):
        c = factory(mode)
        if not c.predictor_enabled or c.predictor_latency_mode != blk["latency_mode"]:
            raise AssertionError(f"{mode}: predictor did not reach the cascade")
        pr = c._predictor
        for k in ("i_pivot", "mgr", "c_cart", "b_visc", "coulomb", "hanging_angle",
                  "coulomb_deadband", "max_substep_s", "history_s"):
            if getattr(pr, k) != float(blk[k]):
                raise AssertionError(f"{mode}: {k} {getattr(pr, k)!r} != bundle {blk[k]!r}")
        report[mode] = "ok"
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=SRC_DEFAULT)
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--latency-mode", choices=["measured_age", "fixed"], default="measured_age")
    ap.add_argument("--max-latency-s", type=float, default=DEFAULT_MAX_LATENCY_S)
    ap.add_argument("--assumed-latency-s", type=float, default=None)
    ap.add_argument("--age-offset-s", type=float, default=0.0)
    ap.add_argument("--force", action="store_true", help="overwrite --out if it exists")
    a = ap.parse_args(argv)

    src, out = a.src.resolve(), a.out.resolve()
    if out == src or any(out == p.resolve() for p in PROTECTED):
        print(f"refusing to overwrite {out} (source / protected bundle)", file=sys.stderr)
        return 2
    if out.exists() and not a.force:
        print(f"{out} exists; pass --force to overwrite", file=sys.stderr)
        return 2
    for v in (a.max_latency_s, a.age_offset_s) + (() if a.assumed_latency_s is None else (a.assumed_latency_s,)):
        if not math.isfinite(v):
            print("latency arguments must be finite", file=sys.stderr)
            return 2

    bundle = json.loads(src.read_text(encoding="utf-8"))
    new = dict(bundle)
    new["predictor"] = build_predictor_block(
        bundle, latency_mode=a.latency_mode, max_latency_s=a.max_latency_s,
        assumed_latency_s=a.assumed_latency_s, age_offset_s=a.age_offset_s)
    out.write_text(json.dumps(new, indent=2) + "\n", encoding="utf-8")
    report = verify_through_real_loader(out)
    print(json.dumps({"wrote": str(out), "predictor": new["predictor"], "verify": report}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
