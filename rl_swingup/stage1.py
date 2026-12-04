"""Stage 1: behaviour cloning + DAgger of the energy-shaping swing-up law.

The expert is the law itself, acting on the SAME observations the policy gets (the env returns the
law's action, ``info["expert_action"]``, for every observation; it is computed on a copy of the
cascade, so labelling never perturbs the rollout). Training seeds are >= 100000 and the model
selection holdout >= 300000; the pre-registered gate / V2 / calibration seeds are never touched
(see docs/status/rl_swingup_stage1_prereg_2026-12-04.md).

Schedule (CLI defaults, recorded in ``stage1_config.json``): iteration 0 = expert demonstrations
(half with Gaussian action noise for state diversity); iterations 1..N = policy rollouts with
per-step expert mixing ``beta_i = 0.5**i``, every visited swing-up observation labelled by the law,
dataset aggregated, MLP continued on the aggregate. Rollouts end at the handoff (``hold_s = 0``):
the LQR hold is not learned. Resumable: ``state.json`` + per-iteration datasets/checkpoints.

Logs: ``train_log.jsonl`` (per epoch train/val MSE), ``dagger_log.jsonl`` (per iteration
policy-driven rollout stats), plus ``training_curves.png`` when matplotlib is available.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from rl_swingup import worlds as W
from rl_swingup.policy import DEFAULT_HIDDEN, NumpyPolicy, build_net, save_policy
from rl_swingup.rollout import run_tasks


def collection_env_kwargs(a) -> dict:
    return {"params": a.params, "decimation": a.decimation, "history_k": a.history_k,
            "hold_s": 0.0, "duration_s": a.collect_duration_s,
            "action_scale": a.action_scale if a.action_scale in (None, "kick_peak") else float(a.action_scale),
            "online_rate_guard": True, "online_tip_guard": True, "cfg_dir": str(a.cfg_dir),
            "sample_ff": a.sample_ff}


def _stats(recs: list[dict]) -> dict:
    ok = [r for r in recs if "error" not in r]
    sw = [r for r in ok if r.get("switch")]
    s = [abs(r["switch"]["s_true"]) for r in sw]
    n_sw = sum(r["n_swing_steps"] for r in ok)
    se = sum(r["sq_err_sum"] for r in ok)
    return {"n": len(recs), "n_error": len(recs) - len(ok), "handoff_rate": len(sw) / max(len(ok), 1),
            "guard_rate": sum(bool(r.get("guard")) for r in ok) / max(len(ok), 1),
            "median_abs_s": float(np.median(s)) if s else None,
            "action_rmse_vs_law": float(np.sqrt(se / n_sw)) if n_sw else None,
            "n_samples": int(sum(len(r["act"]) for r in ok if "act" in r))}


def _collect(a, *, seeds, actor, beta, act_noise_frac, act_noise, label) -> tuple[np.ndarray, np.ndarray, dict]:
    env_kw = collection_env_kwargs(a)
    tasks = []
    for i, sd in enumerate(seeds):
        noisy = (i % 2 == 1) and act_noise_frac > 0
        tasks.append({"kind": "episode", "env": env_kw, "seed": int(sd), "world": None, "actor": actor,
                      "beta": beta, "act_noise": act_noise if noisy else 0.0, "collect": True})
    recs = run_tasks(tasks, a.workers, label=label, log=lambda m: print(m, flush=True))
    ok = [r for r in recs if "error" not in r and len(r["act"])]
    for r in recs:
        if "error" in r:
            print("   rollout error:", r["error"], flush=True)
    if not ok:
        raise RuntimeError("no usable rollouts")
    X = np.concatenate([r["obs"] for r in ok])
    Y = np.concatenate([r["act"] for r in ok])
    return X, Y, _stats(ok)


def train(net, X, Y, Xv, Yv, *, epochs, lr, lr_end, batch, log_path, tag, threads=4, seed=0):
    import torch
    torch.set_num_threads(int(threads))
    g = torch.Generator().manual_seed(int(seed))
    Xt, Yt = torch.as_tensor(X), torch.as_tensor(Y).reshape(-1, 1)
    Xvt, Yvt = torch.as_tensor(Xv), torch.as_tensor(Yv).reshape(-1, 1)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr_end)
    best = (float("inf"), None)
    n = len(Xt)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n, generator=g)
        tot = 0.0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            loss = torch.nn.functional.mse_loss(net(Xt[idx]), Yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(idx)
        sched.step()
        net.eval()
        with torch.no_grad():
            val = float(torch.nn.functional.mse_loss(net(Xvt), Yvt))
        if val < best[0]:
            best = (val, {k: v.clone() for k, v in net.state_dict().items()})
        with Path(log_path).open("a") as fh:
            fh.write(json.dumps({"tag": tag, "epoch": ep, "train_mse": tot / n, "val_mse": val,
                                 "lr": sched.get_last_lr()[0], "n": n}) + "\n")
    return best


def plot_curves(out: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # noqa: BLE001
        return
    rows = [json.loads(line) for line in (out / "train_log.jsonl").read_text().splitlines()]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].semilogy([r["train_mse"] for r in rows], label="train")
    ax[0].semilogy([r["val_mse"] for r in rows], label="val (law states, holdout seeds)")
    ax[0].set_xlabel("cumulative epoch")
    ax[0].set_ylabel("MSE (action units)")
    ax[0].legend()
    dl = out / "dagger_log.jsonl"
    if dl.exists():
        d = [json.loads(line) for line in dl.read_text().splitlines()]
        ax[1].plot([r["iter"] for r in d], [r["stats"]["handoff_rate"] for r in d], "o-", label="handoff rate")
        ax[1].plot([r["iter"] for r in d], [r["stats"]["action_rmse_vs_law"] or 0 for r in d], "s-",
                   label="action RMSE vs law (visited)")
        ax[1].set_xlabel("DAgger iteration")
        ax[1].legend()
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", dpi=120)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--params", default=None)
    ap.add_argument("--sample-ff", default="random", choices=["random", "off"],
                    help="friction feedforward of the sampled training worlds (v3n real config: off)")
    ap.add_argument("--decimation", type=int, default=5)
    ap.add_argument("--history-k", type=int, default=8)
    ap.add_argument("--action-scale", default="kick_peak")
    ap.add_argument("--hidden", type=int, nargs="+", default=list(DEFAULT_HIDDEN))
    ap.add_argument("--n-demo", type=int, default=80)
    ap.add_argument("--dagger-iters", type=int, default=6)
    ap.add_argument("--eps-per-iter", type=int, default=80)
    ap.add_argument("--n-val", type=int, default=24)
    ap.add_argument("--epochs-iter", type=int, default=30)
    ap.add_argument("--epochs-final", type=int, default=150)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--act-noise", type=float, default=0.1)
    ap.add_argument("--collect-duration-s", type=float, default=20.0)
    ap.add_argument("--torch-threads", type=int, default=4)
    ap.add_argument("--cfg-dir", default=str(W.default_cfg_dir()))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.action_scale in ("None", "none"):
        a.action_scale = None
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "stage1_config.json").write_text(json.dumps(vars(a), indent=1))
    import torch
    torch.set_num_threads(a.torch_threads)
    torch.manual_seed(a.seed)
    obs_dim = 9 * (a.history_k + 1) + a.history_k
    hidden = tuple(a.hidden)
    net = build_net(obs_dim, hidden)
    stp = out / "state.json"
    st = json.loads(stp.read_text()) if stp.exists() else {"iter_done": -1, "seed_cursor": W.TRAIN_SEED_BASE,
                                                            "epochs_done": 0}
    log = out / "train_log.jsonl"
    t0 = time.time()

    # fixed validation set: law (expert) trajectories on holdout seeds, never trained on
    vp = out / "val.npz"
    if vp.exists():
        v = np.load(vp)
        Xv, Yv = v["X"], v["Y"]
    else:
        Xv, Yv, vs = _collect(a, seeds=W.episode_seeds(W.HOLDOUT_SEED_BASE, a.n_val), actor={"kind": "expert"},
                              beta=0.0, act_noise_frac=0.0, act_noise=0.0, label="val")
        np.savez_compressed(vp, X=Xv, Y=Yv)
        print("val set", Xv.shape, vs, flush=True)

    data_X, data_Y = [], []
    for i in range(st["iter_done"] + 1):
        d = np.load(out / f"data_iter{i}.npz")
        data_X.append(d["X"])
        data_Y.append(d["Y"])
    if st["iter_done"] >= 0:
        net.load_state_dict(torch.load(out / f"policy_iter{st['iter_done']}.pt", weights_only=False)["state_dict"])

    for it in range(st["iter_done"] + 1, a.dagger_iters + 1):
        n_eps = a.n_demo if it == 0 else a.eps_per_iter
        seeds = W.episode_seeds(st["seed_cursor"], n_eps)
        st["seed_cursor"] += n_eps
        if it == 0:
            actor, beta = {"kind": "expert"}, 0.0
        else:
            actor, beta = {"kind": "stage1", "path": str(out / f"policy_iter{it - 1}.pt")}, 0.5 ** it
        X, Y, stats = _collect(a, seeds=seeds, actor=actor, beta=beta, act_noise_frac=1.0 if it == 0 else 0.0,
                               act_noise=a.act_noise, label=f"collect{it}")
        np.savez_compressed(out / f"data_iter{it}.npz", X=X, Y=Y)
        data_X.append(X)
        data_Y.append(Y)
        Xa, Ya = np.concatenate(data_X), np.concatenate(data_Y)
        with (out / "dagger_log.jsonl").open("a") as fh:
            fh.write(json.dumps({"iter": it, "beta": beta, "n_eps": n_eps, "stats": stats,
                                 "dataset": int(len(Xa)), "wall_s": time.time() - t0}) + "\n")
        print(f"iter {it}: beta={beta:.3f} {stats} dataset={len(Xa)}", flush=True)
        last = it == a.dagger_iters
        ep = a.epochs_final if last else a.epochs_iter
        best_val, best_sd = train(net, Xa, Ya, Xv, Yv, epochs=ep, lr=a.lr if it == 0 else a.lr * 0.5,
                                  lr_end=1e-5 if last else a.lr * 0.1, batch=a.batch, log_path=log,
                                  tag=f"iter{it}", threads=a.torch_threads, seed=a.seed + it)
        if last and best_sd is not None:
            net.load_state_dict(best_sd)
        save_policy(out / f"policy_iter{it}.pt", net, obs_dim=obs_dim, hidden=hidden,
                    meta={"iter": it, "best_val_mse": best_val, "decimation": a.decimation,
                          "history_k": a.history_k, "action_scale": a.action_scale, "params": a.params})
        st["iter_done"] = it
        stp.write_text(json.dumps(st))
    save_policy(out / "policy.pt", net, obs_dim=obs_dim, hidden=hidden,
                meta={"decimation": a.decimation, "history_k": a.history_k, "action_scale": a.action_scale,
                      "params": a.params, "dagger_iters": a.dagger_iters, "samples": int(sum(map(len, data_X)))})
    plot_curves(out)
    print(f"done in {time.time() - t0:.0f}s -> {out / 'policy.pt'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
