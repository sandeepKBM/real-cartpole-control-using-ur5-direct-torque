"""Actors and one-episode rollout shared by stage 1 (data collection), evaluation and tests."""
from __future__ import annotations

import json
from typing import Callable, Optional

import numpy as np

from rl_swingup import worlds as W

_ENV_CACHE: dict = {}


def get_env(env_kwargs: dict):
    """Per-process env cache (building the rig compiles the MuJoCo model once per process)."""
    from rl_swingup.env import Goal1SwingupEnv, RewardConfig
    key = json.dumps(env_kwargs, sort_keys=True, default=str)
    env = _ENV_CACHE.get(key)
    if env is None:
        kw = dict(env_kwargs)
        if isinstance(kw.get("reward"), dict):
            kw["reward"] = RewardConfig(**kw["reward"])
        env = Goal1SwingupEnv(**kw)
        _ENV_CACHE.clear()
        _ENV_CACHE[key] = env
    return env


def make_actor(spec: dict) -> Callable:
    """actor(obs, info) -> action in [-1, 1].

    kinds: ``expert`` (the law's own label), ``stage1`` (checkpoint ``.pt``, numpy forward),
    ``ppo`` (SB3 zip, deterministic), ``off`` (``rl_swingup.offpolicy`` checkpoint, deterministic), ``zero``."""
    kind = spec["kind"]
    if kind == "off":
        from rl_swingup.offpolicy import load_actor
        return load_actor(spec["path"])
    if kind == "expert":
        return lambda obs, info: float(info["expert_action"])
    if kind == "zero":
        return lambda obs, info: 0.0
    if kind == "stage1":
        from rl_swingup.policy import NumpyPolicy
        pol = NumpyPolicy.from_checkpoint(spec["path"])
        return lambda obs, info: pol.act(obs)
    if kind == "ppo":
        from stable_baselines3 import PPO
        m = PPO.load(spec["path"], device="cpu")
        return lambda obs, info: float(np.clip(m.predict(obs, deterministic=True)[0].reshape(-1)[0], -1, 1))
    raise ValueError(f"unknown actor kind {kind!r}")


def run_episode(env, actor: Callable, *, seed: int, world: Optional[dict] = None,
                options: Optional[dict] = None, probe: Optional[Callable] = None,
                beta: float = 0.0, act_noise: float = 0.0, collect: bool = False,
                rng: Optional[np.random.Generator] = None) -> dict:
    """Roll one episode. ``beta``: per-step probability the EXPERT label is executed instead of
    the actor's action (DAgger mixing); ``act_noise``: Gaussian std added to the executed action
    (state diversity). ``probe``: a second actor evaluated on the SAME observations (action RMSE of
    a policy on the states the law visits). The label is always the law's."""
    rng = rng or np.random.default_rng(seed + 17)
    opts = dict(options or {})
    if world is not None:
        opts["world"] = world
    obs, info = env.reset(seed=seed, options=opts)
    O, A, n, se, se_probe, n_probe = [], [], 0, 0.0, 0.0, 0
    ret = 0.0
    while True:
        exp = float(info["expert_action"])
        in_swing = info["phase"] == "swingup"
        a_act = float(actor(obs, info))
        if in_swing:
            se += (a_act - exp) ** 2
            n += 1
            if probe is not None:
                se_probe += (float(probe(obs, info)) - exp) ** 2
                n_probe += 1
        a = exp if (beta > 0.0 and rng.random() < beta) else a_act
        if act_noise > 0.0:
            a = float(np.clip(a + rng.normal(0.0, act_noise), -1.0, 1.0))
        if collect and in_swing:
            O.append(obs.copy())
            A.append(exp)
        obs, r, term, trunc, info = env.step(np.array([a], np.float32))
        ret += r
        if term or trunc:
            break
    sw = info.get("switch")
    off = info.get("official")
    rec = {
        "seed": int(seed), "world": info["world"], "outcome": info["outcome"], "return": ret,
        "success": bool(off["success"]) if off else bool(info["success_online"]),
        "flip_and_hold": bool(off["flip_and_hold"]) if off else bool(info["flip_and_hold"]),
        "rate_trip": None if not off else off["rate_trip"],
        "tip_trip": None if not off else off["tip_trip"],
        "guard": info["guard"], "hold_info": info["hold_info"],
        "switch": None if sw is None else {
            "t_s": sw["t_s"], "phi_rad": sw["phi_from_inverted_rad"], "thetadot": sw["thetadot_radps"],
            "s_true": sw["unstable_mode_s"], "s_seen": sw["seen_unstable_mode_s"]},
        "n_swing_steps": n, "sq_err_sum": se,
        "n_probe_steps": n_probe, "sq_err_probe_sum": se_probe,
        "t_end_s": info["t_end_s"],
    }
    if collect:
        rec["obs"] = np.asarray(O, np.float32).reshape(-1, env.obs_dim)
        rec["act"] = np.asarray(A, np.float32)
    return rec


def run_task(task: dict) -> dict:
    """Pool worker entry point (spawn-safe: only JSON-able inputs). ``task["kind"]``:
    ``episode`` (env rollout) or ``harness`` (the gain search's own ``run_world``)."""
    import os
    os.environ.setdefault("MUJOCO_GL", "egl")
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:  # noqa: BLE001
        pass
    try:
        if task["kind"] == "harness":
            from pathlib import Path
            gs = W.gs_module()
            p = W.load_params(task.get("params"))
            r = gs.run_world(p, task["world"], cfg_dir=Path(task["cfg_dir"]), hold_s=task["hold_s"],
                             duration_s=task["duration_s"], K_override=task.get("k_override"))
            sw = r["switch"]
            return {"seed": task["world"]["seed"], "world": task["world"],
                    "outcome": "success" if r["success"] else "fail", "return": 0.0,
                    "success": bool(r["success"]), "flip_and_hold": bool(r["flip_and_hold"]),
                    "rate_trip": r["rate_trip"], "tip_trip": r["tip_trip"],
                    "guard": r["harness_guard"], "hold_info": None,
                    "switch": None if sw is None else {
                        "t_s": sw["t_s"], "phi_rad": sw["phi_rad"], "thetadot": sw["thetadot"],
                        "s_true": sw["s_true"], "s_seen": sw["s_seen"]},
                    "n_swing_steps": 0, "sq_err_sum": 0.0, "n_probe_steps": 0, "sq_err_probe_sum": 0.0,
                    "t_end_s": r["t_end_s"], "tag": task.get("tag")}
        env = get_env(task["env"])
        actor = make_actor(task["actor"])
        probe = make_actor(task["probe"]) if task.get("probe") else None
        rec = run_episode(env, actor, seed=int(task["seed"]), world=task.get("world"),
                          probe=probe, beta=task.get("beta", 0.0),
                          act_noise=task.get("act_noise", 0.0), collect=task.get("collect", False))
        rec["tag"] = task.get("tag")
        return rec
    except Exception as exc:  # noqa: BLE001 - one bad rollout must not kill a campaign
        import traceback
        return {"seed": task.get("seed"), "error": repr(exc), "traceback": traceback.format_exc()[-1500:],
                "success": False, "flip_and_hold": False, "outcome": "error", "tag": task.get("tag")}


def run_tasks(tasks: list[dict], workers: int, label: str = "", log=print) -> list[dict]:
    """Run tasks in order-preserving fashion on a spawn Pool (workers<=1 -> in process)."""
    import time
    if workers <= 1:
        return [run_task(t) for t in tasks]
    import multiprocessing as mp
    out = [None] * len(tasks)
    t0 = time.time()
    with mp.get_context("spawn").Pool(workers) as pool:
        for n, (i, r) in enumerate(pool.imap_unordered(_indexed, list(enumerate(tasks))), 1):
            out[i] = r
            if n % max(len(tasks) // 10, 1) == 0 or n == len(tasks):
                log(f"[{label}] {n}/{len(tasks)} done, {time.time() - t0:.0f}s")
    return out


def _indexed(it):
    i, t = it
    return i, run_task(t)
