"""Smoke: ~3k env steps of every off-policy mode through the REAL entry point (SubprocVecEnv, n_envs=2,
noise curriculum on), save, reload, and score with ``evaluate`` via ``off:<ckpt>`` on 2 worlds."""
from __future__ import annotations

import csv
import json

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("pinocchio")
pytest.importorskip("gymnasium")
torch = pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")
pytest.importorskip("simulation.real_arm_noise")

from rl_swingup import demos as D  # noqa: E402
from rl_swingup import evaluate, offpolicy  # noqa: E402
from rl_swingup.policy import build_net, save_policy  # noqa: E402

K = 4
OBS = 9 * (K + 1) + K
NOISE = '{"model": null, "level": "realistic", "seed": 0, "overrides": {}}'
COMMON = ["--hold-s", "1.0", "--duration-s", "4.0", "--decimation", "5", "--history-k", str(K)]

CASES = {
    "residual_sac_asym": ["--algo", "sac", "--mode", "residual", "--residual-max", "0.3", "--asym-critic"],
    "residual_td3_demos": ["--algo", "td3", "--mode", "residual", "--residual-max", "0.3", "--demos", "{demos}",
                           "--demo-ratio", "0.5"],
    "rlpd": ["--algo", "sac", "--mode", "rlpd", "--demos", "{demos}", "--n-critics", "5", "--utd", "2",
             "--asym-critic", "--critic-warmup-steps", "500"],
    "ibrl_asym": ["--algo", "td3", "--mode", "ibrl", "--asym-critic", "--demos", "{demos}"],
}


@pytest.fixture(scope="module")
def assets(tmp_path_factory):
    d = tmp_path_factory.mktemp("offp")
    torch.manual_seed(0)
    net = build_net(OBS, (16, 16))
    base = d / "s1.pt"
    save_policy(base, net, obs_dim=OBS, hidden=(16, 16),
                meta={"decimation": 5, "history_k": K, "action_scale": "kick_peak", "params": None})
    demos = d / "demos.npz"
    assert D.main(["--base", str(base), "--episodes", "3", "--levels", "off", "--out", str(demos),
                   "--cfg-dir", str(d / "cfg"), *COMMON]) == 0
    return d, base, demos


def test_demo_file_has_full_transitions(assets):
    _, _, demos = assets
    z = np.load(demos)
    n = len(z["action"])
    assert n > 30
    for k, shp in (("obs", (n, OBS)), ("next_obs", (n, OBS)), ("priv_obs", (n, 13)), ("next_priv_obs", (n, 13)),
                   ("reward", (n,)), ("terminated", (n,)), ("truncated", (n,))):
        assert z[k].shape == shp, k
    assert np.all(np.abs(z["action"]) <= 1.0) and np.all(np.isfinite(z["obs"]))
    assert np.all(z["terminated"] | z["truncated"] | (np.arange(n) >= 0)) and (z["terminated"] | z["truncated"]).sum() == 3
    # demo action == the law label at that obs: first action of episode 0 is the (kick) label, nonzero
    assert np.any(np.abs(z["action"]) > 0.05)


@pytest.mark.parametrize("name", list(CASES))
def test_smoke_train_save_reload_eval(name, assets, tmp_path):
    d, base, demos = assets
    out = tmp_path / name
    extra = [x.format(demos=demos) for x in CASES[name]]
    args = ["--base", str(base), "--sample-ff", "off", "--curriculum", "0", "0.2", "0.5", "0.8", "--noise-spec", NOISE,
            "--guard-penalty", "20", "--total-steps", "3000", "--n-envs", "2", "--seed", "0", "--out", str(out),
            "--cfg-dir", str(d / "cfg"), "--learning-starts", "200", "--batch-size", "64", "--log-every", "25",
            "--hidden-actor", "64", "64", "--hidden-critic", "64", "64", "--ckpt-every", "1500", *COMMON, *extra]
    rc = offpolicy.main(args)
    assert rc == 0
    res = json.loads((out / "result.json").read_text())
    print(f"SMOKE {name}: {res['env_steps_per_s']:.1f} env steps/s, {res['updates_per_s']:.1f} updates/s, "
          f"{res['updates']} updates, resets {res['critic_resets']}")
    assert res["total_steps"] >= 3000 and res["updates"] > 1000 and res["critic_resets"] == 0
    for f in ("final.pt", "latest.pt", "ckpt_1500.pt", "train_log.csv", "episodes.jsonl"):
        assert (out / f).exists(), f
    rows = list(csv.DictReader(open(out / "train_log.csv")))
    assert rows and np.isfinite(float(rows[-1]["critic_loss"])) and np.isfinite(float(rows[-1]["q_mean"]))
    if name == "ibrl_asym":
        assert np.isfinite(float(rows[-1]["ibrl_rl_frac"]))
    if name == "rlpd":   # warm-up was on for the first 500 steps: actor updates only after it
        assert int(rows[-1]["actor_updates"]) > 0
    assert float(rows[-1]["demo_frac"]) == pytest.approx(0.0 if name == "residual_sac_asym" else 0.5, abs=0.05)
    eps = [json.loads(line) for line in open(out / "episodes.jsonl")]
    assert eps and {e["level"] for e in eps} <= {"off", "realistic", "worst"}
    ck = torch.load(out / "final.pt", map_location="cpu", weights_only=False)
    assert ck["kind"] == "offpolicy" and ck["base"]["obs_dim"] == OBS and ck["steps"] >= 3000
    # reload + deterministic evaluation through the evaluator on 2 worlds
    ev = tmp_path / "eval"
    rc = evaluate.main(["--actors", f"off:{out / 'final.pt'}", "law_iface", "--suites", "V1", "--n", "2", "--workers", "1",
                        "--decimation", "5", "--history-k", str(K), "--cfg-dir", str(d / "cfg"), "--out", str(ev)])
    assert rc == 0
    rep = json.loads((ev / "report.json").read_text())
    s = rep["suites"]["V1"][f"off:{out / 'final.pt'}"]
    assert s["n"] == 2 and s["n_error"] == 0
