"""Law demonstrations: roll the energy-law actor through the env interface and record full transitions.

The actor is the one ``rollout.make_actor`` builds for ``law_iface`` / ``expert`` (the env's own label
``info["expert_action"]``, in env action units), so a demo transition is exactly "the law acting through
the policy interface" under the given noise spec. Env construction is ``stage2.env_kwargs`` (same reward /
gamma / guard penalty as training) plus ``privileged_obs=True``.

npz keys (one row per policy step, swing-up only -- the hand-off ends the episode inside the same step):
obs, action, reward, next_obs, terminated, truncated, priv_obs, next_priv_obs (extra: needed for the
asymmetric critic's TD target), episode, outcome_code. Terminal ``next_obs`` is the env's zero vector.

Example::

    python -m rl_swingup.demos --params v3n --base outputs/rl_swingup/stage1_v3n/policy.pt \
        --noise-spec '{"model": null, "level": "realistic", "seed": 0, "overrides": {}}' \
        --levels off realistic worst --episodes 200 --workers 8 --out outputs/rl_swingup/demos_v3n.npz
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from rl_swingup import worlds as W

DEMO_SEED_BASE = 200_000   # disjoint from search (1000..), validation (50000.., 70000..), stage-1/2 (100000..), CAL (400000..), pilot (600000..)
OUTCOMES = ("success", "hold_failed", "timeout", "guard", "handoff", "other")


def add_env_args(ap: argparse.ArgumentParser, *, hold_s: float = 3.0, duration_s: float = 30.0) -> None:
    """The arguments ``stage2.env_kwargs`` reads (same names / defaults as stage 2)."""
    ap.add_argument("--params", default=None)
    ap.add_argument("--decimation", type=int, default=None, help="default: from the stage-1 checkpoint")
    ap.add_argument("--history-k", type=int, default=None)
    ap.add_argument("--action-scale", default="__ckpt__")
    ap.add_argument("--hold-s", type=float, default=hold_s)
    ap.add_argument("--duration-s", type=float, default=duration_s)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--guard-penalty", type=float, default=20.0)
    ap.add_argument("--terminal-shaping", action="store_true",
                    help="RewardConfig.terminal_shaping: add the missing final-step energy-shaping term (default off)")
    ap.add_argument("--sample-ff", default="off", choices=["random", "off"])
    ap.add_argument("--init-noise", default=None)
    ap.add_argument("--noise-spec", default=None, help="JSON real-arm noise spec")
    ap.add_argument("--cfg-dir", default=str(W.default_cfg_dir()))
    from rl_swingup.stage2 import add_ff_disturb_args
    add_ff_disturb_args(ap)


def resolve_from_base(a, base_ckpt: dict) -> None:
    """Fill decimation / history_k / action_scale / params from the stage-1 checkpoint meta (as stage 2)."""
    meta = base_ckpt.get("meta") or {}
    a.decimation = a.decimation or int(meta.get("decimation", 5))
    a.history_k = a.history_k or int(meta.get("history_k", 8))
    if a.action_scale == "__ckpt__":
        a.action_scale = meta.get("action_scale")
    if a.params is None:
        a.params = meta.get("params")


def env_kwargs_priv(a) -> dict:
    from rl_swingup import stage2
    kw = stage2.env_kwargs(a)
    kw["privileged_obs"] = True
    return kw


def make_env(a, noise_spec=None, level=None):
    """``level``: curriculum stage the episode belongs to (gates ``--disturb`` by ``--disturb-stages``);
    None = no stage gating (disturbances on whenever ``--disturb`` is set)."""
    from rl_swingup import stage2
    from rl_swingup.env import Goal1SwingupEnv, RewardConfig
    kw = env_kwargs_priv(a)
    kw["reward"] = RewardConfig(**kw["reward"])
    kw["noise"] = noise_spec
    spec = stage2.disturbance_from(a)
    kw["disturbance"] = spec if level is None else stage2.disturbance_for_stage(
        spec, level, stage2.disturb_stages_from(a))
    return Goal1SwingupEnv(**kw)


def level_spec(spec: dict | None, level: str, delay_max=None) -> dict | None:
    """The noise spec at curriculum stage ``level`` (off / realistic / mid / worst), as stage 2's curriculum applies it."""
    if spec is None:
        return None
    from rl_swingup.stage2 import stage_noise
    lv, extra = stage_noise(level, delay_max)
    ov = {**dict(spec.get("overrides") or {}), **extra}
    return {**spec, "level": lv, "overrides": ov}


def run_demo_episode(env, actor, seed: int) -> dict:
    """One law episode through the interface -> transition arrays."""
    obs, info = env.reset(seed=int(seed))
    rows = {k: [] for k in ("obs", "action", "reward", "next_obs", "terminated", "truncated", "priv_obs", "next_priv_obs")}
    while True:
        a = float(np.clip(actor(obs, info), -1.0, 1.0))
        priv = np.asarray(info["priv_obs"], np.float32)
        nobs, r, term, trunc, info = env.step(np.array([a], np.float32))
        rows["obs"].append(obs)
        rows["action"].append(a)
        rows["reward"].append(r)
        rows["next_obs"].append(nobs)
        rows["terminated"].append(term)
        rows["truncated"].append(trunc)
        rows["priv_obs"].append(priv)
        rows["next_priv_obs"].append(np.asarray(info["priv_obs"], np.float32))
        obs = nobs
        if term or trunc:
            break
    out = {k: np.asarray(v) for k, v in rows.items()}
    out["outcome"] = info.get("outcome", "other")
    out["level"] = (info.get("noise") or {}).get("level", "off")
    return out


def _worker(task: dict) -> dict:
    import os
    os.environ.setdefault("MUJOCO_GL", "egl")
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    from rl_swingup import rollout
    a = argparse.Namespace(**task["args"])
    env = _cached_env(a, task["spec"], task.get("level"))
    return run_demo_episode(env, rollout.make_actor({"kind": "expert"}), task["seed"])


_ENV = {}


def _cached_env(a, spec, level=None):
    key = json.dumps([vars(a), spec, level], sort_keys=True, default=str)
    if key not in _ENV:
        _ENV.clear()
        _ENV[key] = make_env(a, spec, level)
    return _ENV[key]


def collect(a, *, episodes: int, levels, workers: int = 1, seed_base: int = DEMO_SEED_BASE,
            success_only: bool = False, log=print) -> dict:
    """Roll ``episodes`` law episodes (level cycles through ``levels``) -> concatenated arrays."""
    spec = json.loads(a.noise_spec) if isinstance(a.noise_spec, str) and a.noise_spec else (a.noise_spec or None)
    base_args = {k: v for k, v in vars(a).items()}
    tasks = [{"args": base_args, "seed": int(seed_base + i),
              "spec": level_spec(spec, levels[i % len(levels)], getattr(a, "delay_max", None)),
              "level": levels[i % len(levels)]} for i in range(int(episodes))]
    if workers <= 1:
        eps = [_worker(t) for t in tasks]
    else:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers) as pool:
            eps = []
            for n, e in enumerate(pool.imap(_worker, tasks), 1):
                eps.append(e)
                if n % max(len(tasks) // 10, 1) == 0:
                    log(f"[demos] {n}/{len(tasks)}")
    keep = [e for e in eps if (e["outcome"] == "success" or not success_only)]
    if not keep:
        raise RuntimeError("no demo episodes kept (success_only with zero successes?)")
    out = {k: np.concatenate([e[k] for e in keep]) for k in
           ("obs", "action", "reward", "next_obs", "terminated", "truncated", "priv_obs", "next_priv_obs")}
    out["episode"] = np.concatenate([np.full(len(e["action"]), i) for i, e in enumerate(keep)])
    out["outcome_code"] = np.concatenate([np.full(len(e["action"]), OUTCOMES.index(e["outcome"]) if e["outcome"] in OUTCOMES
                                                 else len(OUTCOMES) - 1) for e in keep])
    out["_summary"] = {"episodes": len(eps), "kept": len(keep),
                       "outcomes": {o: sum(e["outcome"] == o for e in eps) for o in OUTCOMES}}
    return out


def save_npz(path, d: dict) -> dict:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    summ = d.pop("_summary", {})
    np.savez_compressed(path, **{k: (v.astype(np.float32) if v.dtype.kind == "f" else v) for k, v in d.items()},
                        summary=np.array(json.dumps(summ)))
    return summ


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_env_args(ap)
    ap.add_argument("--base", required=True, help="stage-1 policy.pt (meta supplies decimation / history_k / scale)")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--levels", nargs="+", default=["off", "realistic", "worst"],
                    choices=["off", "realistic", "mid", "worst"], help="noise levels the episodes cycle through "
                    "(ignored without --noise-spec)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seed-base", type=int, default=DEMO_SEED_BASE)
    ap.add_argument("--success-only", action="store_true")
    ap.add_argument("--delay-max", type=int, default=None, help="mid / worst demos draw the delay U{3, delay_max}")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import torch
    ck = torch.load(a.base, map_location="cpu", weights_only=False)
    resolve_from_base(a, ck)
    d = collect(a, episodes=a.episodes, levels=a.levels, workers=a.workers, seed_base=a.seed_base,
                success_only=a.success_only)
    summ = save_npz(a.out, d)
    print(f"demos: {json.dumps(summ)} -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
