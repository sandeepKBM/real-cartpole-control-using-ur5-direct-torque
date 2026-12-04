"""Parameter sets and worlds shared by the env, stage 1/2 and the evaluation CLI.

Everything here REUSES ``tools/diagnostics/goal1_osc_gain_search.py`` (worlds, validation suites,
pass rules) -- nothing is re-derived, so the learned policy and the energy law are scored on the
identical worlds the gain search validated on.

Parameter set ("params"): the gain search's decoded form ``{inner OSC gains, diag, K, lqr_a_max,
swingup}``. Default ``cand_s2_g17`` = the candidate that passed ALL pre-registered validation
rules on 2026-12-03 (V1 47/50, V2 42/50, K=0 counterfactual 0/50; see
``outputs/goal1_catch_armB_2026-12-03/val_s2_g17.log``). The JSON is vendored in
``rl_swingup/params/`` because ``outputs/`` is gitignored. Supplies: LQR ``K`` and ``lqr_a_max``,
the swing-up law's ``k_e/a_max/k_pos/k_vel/kick_*`` and the inner OSC gains. The inner-loop
config is built exactly as the search does (``write_catch_config``: tuned_v2 + the candidate's
gains + per-world friction feedforward); the rate guards come from the real path's
``ur5e_real_pendulum_goal1_osc_tuned_v2_modelrate.yaml`` stage ``r3_flip_hold``.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PARAMS_DIR = Path(__file__).resolve().parent / "params"
DEFAULT_PARAMS = "cand_s2_g17"

#: Disjoint seed ranges. The gain search used 1000..1099 (search) and 50000+ (validation).
TRAIN_SEED_BASE = 100_000       # stage-1 demos / DAgger, stage-2 training
HOLDOUT_SEED_BASE = 300_000     # model selection / early stopping (never the gate set)
GATE_SUITE = "V1_delay3_latU2_8"


def gs_module():
    """Lazy import of the gain-search module (keeps package import light)."""
    import sys
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from tools.diagnostics import goal1_osc_gain_search as gs
    return gs


def load_params(spec) -> dict:
    """``spec``: None/"cand_s2_g17" (vendored), a path to a JSON, a gain-search named set
    (e.g. "tuned_v2_oldK", the real bundle's K), or an already-decoded dict."""
    if spec is None:
        spec = DEFAULT_PARAMS
    if isinstance(spec, dict):
        return json.loads(json.dumps(spec))
    p = PARAMS_DIR / f"{spec}.json"
    if p.exists():
        spec = str(p)
    if Path(str(spec)).exists():
        d = json.loads(Path(spec).read_text())
        for k in ("best_params", "params"):
            if k in d:
                return d[k]
        return d
    return gs_module().named_params(str(spec))


def sample_world(seed: int, *, delay_choices=(3, 5), latency_ms_range=(2, 8),
                 fs_choices=(0.3, 1.0), rod_scale_range=(0.95, 1.05)) -> dict:
    """One training world from ``seed`` (deterministic): actuation delay, encoder latency,
    friction scale, rod scale, friction feedforward -- the same factors and ranges as the gain
    search's ``random_worlds`` (delay there is a suite parameter; here it is drawn)."""
    gs = gs_module()
    rng = np.random.default_rng(int(seed) + 7919)
    delay = int(rng.choice(list(delay_choices)))
    lat = float(rng.integers(latency_ms_range[0], latency_ms_range[1] + 1))
    fs = float(rng.choice(list(fs_choices)))
    rod = float(rng.uniform(*rod_scale_range))
    ff = bool(rng.integers(0, 2))
    return gs.make_world(f"t{int(seed)}", int(seed), delay=delay, latency_ms=lat, fs=fs,
                         rod_scale=rod, ff=ff)


def validation_worlds(suite: str, n: int = 50) -> list[dict]:
    """Worlds of a pre-registered gain-search suite (V1/V2/V3/...), seeds >= 50000."""
    return gs_module().validation_suites(n)[suite]


def noisy_validation_worlds(suite: str, n: int = 50) -> list[dict]:
    """Worlds of the noisy gain search's validation suites (V1 realistic / V2 worst d5 / V3 K=0 realistic /
    V4); each world carries its own real-arm noise episode in ``world["noise"]`` (seeds 70000.. / 71000.. /
    72000.. / 73000..)."""
    import importlib
    mod = importlib.import_module("tools.diagnostics.goal1_noisy_search")
    return mod.validation_suites(n)[suite]


def noisy_pass_rules() -> dict:
    import importlib
    return dict(importlib.import_module("tools.diagnostics.goal1_noisy_search").PASS_RULES)


def pass_rules() -> dict:
    return dict(gs_module().PASS_RULES)


def suite_run_settings(suite: str) -> dict:
    """hold / duration / K-override exactly as ``cmd_catch_validate`` runs each suite."""
    gs = gs_module()
    k0 = suite.startswith("V3")
    return {"hold_s": 4.0 if k0 else gs.HOLD_S, "duration_s": 30.0 if k0 else 20.0 + gs.HOLD_S,
            "k_override": [0.0, 0.0, 0.0, 0.0] if k0 else None}


def kick_peak_accel(swingup: dict) -> float:
    """Peak cart acceleration of the law's cosine seed kick, 0.5*A*(2 pi / T)^2."""
    w = 2.0 * np.pi / float(swingup["kick_duration_s"])
    return float(0.5 * float(swingup["kick_amplitude_m"]) * w * w)


def default_cfg_dir() -> Path:
    return REPO_ROOT / "outputs" / "rl_swingup" / "configs"


def episode_seeds(base: int, n: int, offset: int = 0) -> list[int]:
    return [int(base + offset + i) for i in range(n)]


def to_jsonable(x):
    if isinstance(x, dict):
        return {k: to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x

