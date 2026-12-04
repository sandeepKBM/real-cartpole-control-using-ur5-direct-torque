"""Stage 1 / stage 2 end to end at toy scale: both save and load, and PPO runs on the real env."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("pinocchio")
pytest.importorskip("gymnasium")
torch = pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")

from rl_swingup import worlds as W  # noqa: E402
from rl_swingup.policy import NumpyPolicy, build_net, save_policy  # noqa: E402
from rl_swingup.rollout import make_actor, run_episode  # noqa: E402

K = 2
OBS = 9 * (K + 1) + K


@pytest.mark.slow
def test_stage1_collect_train_save_load_and_roll_out(tmp_path):
    """Collect a tiny expert dataset, fit, save, reload through the rollout actor, roll out."""
    from rl_swingup.env import Goal1SwingupEnv
    from rl_swingup.stage1 import train
    env = Goal1SwingupEnv(decimation=5, history_k=K, hold_s=0.0, duration_s=4.0, cfg_dir=str(tmp_path))
    try:
        w = W.validation_worlds("V1_delay3_latU2_8", 50)[2]
        rec = run_episode(env, make_actor({"kind": "expert"}), seed=w["seed"], world=w, collect=True)
        X, Y = rec["obs"], rec["act"]
        assert X.shape[1] == OBS and len(X) == len(Y) > 50
        net = build_net(OBS, (16, 16))
        best_val, sd = train(net, X, Y, X, Y, epochs=3, lr=1e-3, lr_end=1e-4, batch=64,
                             log_path=tmp_path / "log.jsonl", tag="t", threads=1)
        p = tmp_path / "policy.pt"
        save_policy(p, net, obs_dim=OBS, hidden=(16, 16), meta={"decimation": 5, "history_k": K})
        actor = make_actor({"kind": "stage1", "path": str(p)})
        pol = NumpyPolicy.from_checkpoint(p)
        assert actor(X[0], {}) == pytest.approx(pol.act(X[0]))
        r2 = run_episode(env, actor, seed=w["seed"], world=w)
        assert r2["outcome"] in ("timeout", "handoff", "guard")
    finally:
        env.close()


@pytest.mark.slow
def test_stage2_ppo_smoke_runs_saves_and_loads(tmp_path):
    from stable_baselines3 import PPO
    from rl_swingup import stage2
    from rl_swingup.env import Goal1SwingupEnv
    net = build_net(OBS, (16, 16))
    s1 = tmp_path / "s1.pt"
    save_policy(s1, net, obs_dim=OBS, hidden=(16, 16),
                meta={"decimation": 5, "history_k": K, "action_scale": "kick_peak", "params": None})
    out = tmp_path / "s2"
    rc = stage2.main(["--stage1", str(s1), "--out", str(out), "--total-steps", "192", "--n-envs", "1",
                      "--n-steps", "64", "--batch-size", "32", "--hold-s", "1.0", "--duration-s", "4.0",
                      "--vf-warmup-iters", "1", "--ckpt-every", "64", "--cfg-dir", str(tmp_path / "cfg")])
    assert rc == 0
    assert (out / "final.zip").exists() and (out / "latest.zip").exists()
    # load (as the evaluation CLI does) and act on a real observation
    model = PPO.load(out / "final.zip", device="cpu")
    env = Goal1SwingupEnv(decimation=5, history_k=K, hold_s=1.0, duration_s=4.0, cfg_dir=str(tmp_path / "cfg"))
    try:
        obs, _ = env.reset(seed=3)
        act, _ = model.predict(obs, deterministic=True)
        assert act.shape == (1,) and -1.0 <= float(act[0]) <= 1.0
        actor = make_actor({"kind": "ppo", "path": str(out / "final.zip")})
        assert -1.0 <= actor(obs, {}) <= 1.0
    finally:
        env.close()
    # the KL penalty logged something once the critic warm-up was over
    import csv
    rows = list(csv.DictReader(open(out / "sb3" / "progress.csv")))
    assert rows and any("train/kl_ref" in r and r["train/kl_ref"] not in ("", None) for r in rows)
    # resume from the checkpoint continues the step count
    rc = stage2.main(["--stage1", str(s1), "--out", str(tmp_path / "s2b"), "--total-steps", "64", "--n-envs", "1",
                      "--n-steps", "64", "--batch-size", "32", "--hold-s", "1.0", "--duration-s", "4.0",
                      "--resume", str(out / "latest.zip"), "--cfg-dir", str(tmp_path / "cfg")])
    assert rc == 0
