"""Real entry point (SubprocVecEnv, 2 envs): full-state checkpoint -> --resume restores the learner exactly;
--overlap and --torch-threads run end to end; the state file is written atomically and overwritten in place."""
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

from rl_swingup import offpolicy  # noqa: E402
from rl_swingup.policy import build_net, save_policy  # noqa: E402

K = 4
OBS = 9 * (K + 1) + K
NOISE = '{"model": null, "level": "realistic", "seed": 0, "overrides": {}}'
COMMON = ["--hold-s", "1.0", "--duration-s", "4.0", "--decimation", "5", "--history-k", str(K)]


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    d = tmp_path_factory.mktemp("offp_resume")
    torch.manual_seed(0)
    p = d / "s1.pt"
    save_policy(p, build_net(OBS, (16, 16)), obs_dim=OBS, hidden=(16, 16),
                meta={"decimation": 5, "history_k": K, "action_scale": "kick_peak", "params": None})
    return d, p


def args(d, base_pt, out, total, *extra):
    return ["--base", str(base_pt), "--sample-ff", "off", "--curriculum", "0", "0.2", "0.5", "0.8", "--noise-spec", NOISE,
            "--guard-penalty", "20", "--total-steps", str(total), "--n-envs", "2", "--seed", "0", "--out", str(out),
            "--cfg-dir", str(d / "cfg"), "--learning-starts", "100", "--batch-size", "32", "--log-every", "25",
            "--hidden-actor", "32", "32", "--hidden-critic", "32", "32", "--buffer-size", "5000",
            "--algo", "sac", "--mode", "residual", "--residual-max", "0.3", "--ckpt-every", "100000", *COMMON, *extra]


def test_resume_restores_state_and_continues(base, tmp_path):
    d, bp = base
    out = tmp_path / "run"
    assert offpolicy.main(args(d, bp, out, 400, "--state-every", "200")) == 0
    sp = out / "train_state.pt"
    assert sp.exists() and not list(out.glob(".train_state.pt.tmp.*"))      # atomic: no tmp left behind
    st = torch.load(sp, map_location="cpu", weights_only=False)
    assert st["kind"] == "offpolicy_train_state" and st["steps"] == 400      # overwritten in place by the 400 save
    lst = st["learner"]
    assert lst["counters"]["n_updates"] > 100 and abs(lst["log_alpha"] - np.log(0.1)) > 1e-4
    assert st["online"]["n"] == 400

    # resume with total == saved steps: the loop does not run, final.pt is the restored learner untouched
    assert offpolicy.main(args(d, bp, out, 400, "--state-every", "0", "--resume", str(sp))) == 0
    ck = torch.load(out / "final.pt", map_location="cpu", weights_only=False)
    for k, v in lst["actor"].items():
        assert torch.equal(ck["actor"][k], v), k
    for k, v in lst["critic"].items():
        assert torch.equal(ck["critic"][k], v), k
    assert ck["log_alpha"] == lst["log_alpha"] and ck["steps"] == 400          # alpha NOT reset to init_alpha
    res = json.loads((out / "result.json").read_text())
    assert res["updates"] == lst["counters"]["n_updates"]

    # resume and keep training: counters continue, buffer keeps its history, the CSV is appended (one header)
    rows_before = len(list(csv.DictReader(open(out / "train_log.csv"))))
    assert offpolicy.main(args(d, bp, out, 600, "--state-every", "0", "--resume", str(sp))) == 0
    res = json.loads((out / "result.json").read_text())
    assert res["total_steps"] >= 600 and res["updates"] > lst["counters"]["n_updates"] + 100
    lines = (out / "train_log.csv").read_text().splitlines()
    assert sum(1 for ln in lines if ln.startswith("step,")) == 1 and len(lines) - 1 > rows_before


def test_overlap_and_torch_threads_run_end_to_end(base, tmp_path):
    d, bp = base
    out = tmp_path / "ovl"
    try:
        assert offpolicy.main(args(d, bp, out, 400, "--overlap", "--torch-threads", "2", "--state-every", "0")) == 0
        assert torch.get_num_threads() == 2                                   # the flag reached torch
    finally:
        torch.set_num_threads(1)
    res = json.loads((out / "result.json").read_text())
    assert res["total_steps"] >= 400 and res["updates"] > 100
    assert not (out / "train_state.pt").exists()                              # --state-every 0 = off
    rows = list(csv.DictReader(open(out / "train_log.csv")))
    assert rows and np.isfinite(float(rows[-1]["critic_loss"]))
