# RL swing-up stage 1 (learn the energy law): pre-registration, 2026-12-04

Written BEFORE any decimation calibration run, any DAgger run or any gate run. User ruling:
"I want the RL model ot learn the energy law and then we add in noise and other real world
disturbances okay" (`docs/status/decisions.md`, 2026-12-04). Code: `rl_swingup/`.

## Worlds, parameters, seeds (all tagged)

- Plant / inner loop / encoder / guards: the gain search's own (`tools/diagnostics/goal1_osc_gain_search.py`
  `run_world`, via `rl_swingup/env.py`, parity-tested bit-identical). MEASURED: env == `run_world` on
  V1 worlds a50000..a50002 (switch time and final |phi| equal to 6 decimals, 1 hold failure + 2 successes).
- Parameter set = LQR K, lqr_a_max, swing-up law constants, inner OSC gains: `cand_s2_g17`
  (`rl_swingup/params/cand_s2_g17.json`, copy of `outputs/goal1_catch_armB_2026-12-03/cand_s2_g17.json`).
  MEASURED 2026-12-03 by the gain search: V1 47/50, V2 42/50, K=0 counterfactual 0/50 (all pass rules met).
  Rate guards from `ur5e_real_pendulum_goal1_osc_tuned_v2_modelrate.yaml` stage `r3_flip_hold`.
  ASSUMED: this candidate, not the raw `real_pendulum_goal1_params.json` bundle K, is the right law
  operating point; the raw bundle K is kept as `--params tuned_v2_oldK` (it fails V1 worlds a50000/a50001 in clean sim).
- Scoring ("official", identical to gain-search `run_world`): success = harness flip-and-hold (switched, held 10 s,
  bounded, converged, no harness guard) AND no post-hoc `CartesianMoveMonitor` replay trip AND no tip-floor trip.
  K=0 counterfactual (V3) counts the harness flip-and-hold, 4 s hold, 30 s horizon (as `cmd_catch_validate`).
- Seed sets (MEASURED/fixed here, disjoint):
  - Gate set (50 clean seeds): `random_worlds(50, 50000, delay=3, prefix="a")` = seeds 50000..50049 (suite V1).
    Also scored: V2 (`prefix="b"`, delay 5, seeds 50000..50049), V3 (K=0).
  - Decimation calibration set: `random_worlds(30, 400000, delay=3, prefix="d")` = seeds 400000..400029.
  - Training: stage-1 demos / DAgger seeds 100000+ with `worlds.sample_world` (delay in {3,5}); holdout for
    model selection 300000+. The gate, V2 and calibration seeds are never used for training or selection.
- "Clean sim" = the harness's existing realistic encoder emulation and delay worlds; NO extra noise module.

## 1. Decimation check (before training)

Question: does the law, evaluated at a 100 Hz policy rate (decimation 5, zero-order hold, through the env interface,
i.e. the expert label the policy will imitate), still flip and hold?
- Arms on the calibration set: (a) harness law at 500 Hz (`run_world`); (b) law at decimation 5, action scale = a_max
  (the law's clip; the 7.8 m/s^2 seed-kick peak is clipped to a_max=4.85); (c) law at decimation 5, action scale =
  max(a_max, kick peak) (kick representable).
- Rule: decimation 5 is ACCEPTED if the best of (b)/(c) has success count >= count(a) - 2 on the 30 seeds. If both
  fail, stage 1 uses decimation 1 (500 Hz). Which of (b)/(c) is used for the action scale is the one with the
  higher count (tie -> (b), the spec'd scale).

## 2. Stage-1 gate (pre-registered)

- Policy: MLP 2x128 tanh on the env observation (history k=8), BC + DAgger from the law acting as expert on the same
  observations, trained only on training seeds.
- Gate: on the 50 gate seeds (V1), `count(policy official success) >= count(law at the same decimation/interface) - 2`.
  The law reference is arm (b) or (c) as selected above, scored on the identical 50 worlds. The 500 Hz harness law
  count on the same worlds is reported alongside (not the gate reference; it is the validated 47/50).
- Reported regardless of outcome: both counts, paired discordant counts, action RMSE vs the law (on the policy's own
  visited states, and on the law's visited states), |s| at switch (true) p50/max for both, rate/guard trips, V2 and V3.
- Stopping rule for training: fixed DAgger schedule (set in the stage-1 CLI defaults, recorded in its output); no
  re-training against the gate set. A failed gate is reported as failed.

## Result of section 1 (decimation check; appended after the run, MEASURED, 30 seeds 400000..400029)

| arm | success /30 |
|---|---|
| (a) harness law, 500 Hz (`run_world`) | 28 |
| (b) law at decimation 5, action scale a_max (kick clipped to 4.85) | 22 (8 rate-guard trips) |
| (c) law at decimation 5, action scale kick_peak (7.84 m/s^2), first run (no clip after the kick) | 28 |
| (c') same, with the law's a_max clip re-applied after the kick (the final env default; expert never exceeds a_max post-kick so labels are unchanged) | 29 |

Rule: accept decimation 5 if best of (b)/(c) >= 28 - 2 = 26 -> ACCEPTED with scale (c). Final env default =
(c') (decimation 5, `action_scale="kick_peak"`, a_max clip after the kick). The gate reference law is (c').
Deviation from the brief ("scaled to +-a_max"): the action range is +-7.84 m/s^2 during the 0.53 s seed kick and
+-4.85 (a_max) afterwards; with +-a_max throughout the kick is clipped and the law loses 6/30 worlds.

## Result of section 2 (stage-1 gate; appended after the run, MEASURED 2026-12-04)

Policy: `outputs/rl_swingup/stage1_partial_iter3/policy.pt` (dir name is historical: DAgger resumed to iteration 6,
final 150-epoch fit; 238,907 samples). Gate worlds: V1 seeds 50000..50049. Hold step `rl_stage1_gate`.

| suite | law 500 Hz (`run_world`) | law via interface (gate ref) | stage-1 policy | rule |
|---|---|---|---|---|
| V1 (delay 3) | 47/50 | 50/50 | **49/50** | gate: 49 >= 50-2 -> **PASS** |
| V2 (delay 5) | 42/50 | 43/50 | 43/50 | >= 40: pass for all |
| V3 (K=0, 4 s) | 0/50 | 0/50 | 0/50 | <= 5: pass for all |

Action RMSE vs the law (action units, +-1): policy on its own states 0.0092 (V1) / 0.0105 (V2); policy on the law's
states 0.0082 (V1) / 0.0088 (V2). |s| true at switch V1: law iface p50 0.525 max 1.31; policy p50 0.774 max 1.55
(policy arrives with a larger |s| on average; 1.2 gate is on the estimate). Paired V1 policy vs law-iface: both 49,
only-law 1, only-policy 0. Rate trips V1: law iface 0, policy 1.

## 3. Stage-2 PILOT (pre-registered 2026-12-04 BEFORE training; experiment-diagnostic, NOT a pass rule)

Purpose: debug training dynamics before the real run. The inner loop is PROVISIONAL (`cand_s2_g17` sags 15-29 mm in Z
on transport; the phase-2 arm gains will replace it), so nothing here is an acceptance claim.

- Training: `rl_swingup.stage2`, PPO initialised from the stage-1 policy, `cand_s2_g17`, decimation 5, hold 10 s,
  KL penalty to stage 1 (coef0 0.5, linear decay), critic warm-up 3 PPO iterations, 22 envs, <= ~3 h wall,
  TRAINING hold window 3 s (changed from 10 s before any result: a first launch at 10 s ran ~60 steps/s because the
  lockstep VecEnv waits for each success episode's 10 s hold fast-forward; aborted, no result used; EVAL keeps 10 s), noise
  curriculum off -> realistic (from 34% of steps) -> worst (from 67%), spec `{"model": null, "seed": 1000}` (per-episode
  seed derived), noise delay overrides the world delay while noise is on. Training seeds come from the env's own seeded
  stream (>= 100000 base); the pilot eval seeds below are never used for training or selection.
- Collapse watch (logged per episode in `episodes.jsonl` + SB3 `progress.csv`): success rate, guard-trip rate and
  outcome mix per noise level, KL to stage 1, action-rate RMS and mean |action|, |s| at switch.
- Eval (diagnostic): 50 NEW worlds `random_worlds(50, 600000, delay=0, prefix="n")` = seeds 600000..600049 (suite N50;
  delay 0 so the noise model supplies the actuation delay), at noise level `realistic` and at `worst`
  (`{"model": null, "level": L, "seed": 1000}`; per-episode seed derived exactly as in training). Same scoring as the
  gain search (harness flip-and-hold, post-hoc rate-guard replay, tip floor). Three actors on identical worlds + identical
  noise draws: law at decimation 5 (interface), stage-1 policy, stage-2 pilot (final checkpoint = the last saved model;
  no checkpoint selection on the eval seeds).
- Reported: success counts with Clopper-Pearson 95% CIs, paired discordant counts, |s| at switch (true) p50/p95/max,
  rate-guard trips, harness guards; failure modes by outcome. No threshold is set; a pilot that does not beat the
  stage-1 policy is a result about reward / KL / curriculum, reported as is.

## 4. Stage-2 PILOT 2 (pre-registered 2026-12-04 BEFORE training; experiment-diagnostic, NOT a pass rule)

Question: can PPO improve on the stage-1 policy AT ALL once the pilot-1 handicaps are removed? Pilot 1 (section 3,
reported separately) left KL at ~0.003 and the policy std at 0.100 (no exploration), and 75% of worst-noise episodes ended on
the online "TCP motion mismatch" guard so the -50 trip term gave no usable gradient. Code base = feature branch
d3bba9d (noise-model fix: a repeated RTDE sample is always followed by a fresh one).

Scoring rule (user ruling, via coordinator): guards read the MEASURED state, so the PRIMARY score is the online-guard score
(`rl_swingup.evaluate --online-guard`: episodes end on the online SimRateGuard / tip guard fed the noisy state, success =
harness flip-and-hold with no online trip). The post-hoc replay score on the true series (pilot-1's rule) is reported as a
SECONDARY diagnostic.

Changes vs pilot 1 (all in `rl_swingup/`, tested in `tests/mujoco/test_rl_swingup_pilot2.py`):
- `kl_coef0` 0.5 -> 0.1 (still linear decay to 0). The KL reference std is set equal to the initial std (so the KL term
  does not drag the std back to 0.1).
- initial `log_std` -2.3 -> -1.5 (std 0.22 of the action range).
- learning rate 1e-4 -> 3e-4.
- trip penalty: REDUCED from 50 to 20 (a flat reduction, not graded). Justification: success is +10, and with a 75% trip
  rate the old -50 made the return dominated by a near-constant term (zero-gradient regime). 20 keeps a trip clearly
  worse than any success (-20 vs +10 plus shaping) and than a timeout (-5), but lets the shaping/hold/proximity terms
  rank episodes. Chosen over a graded penalty because it adds no new hand-tuned time dependence. The w_guard proximity
  term (0.5/step) is unchanged. Gamma, w_energy, w_switch, w_hold, w_rate unchanged.
- curriculum (fractions of total steps): off 0-10%, realistic 10-45%, "mid" 45-75%, worst 75-100%. "mid" = worst
  level with the per-episode stale-sample fraction drawn U(0, 0.10) (override `stale_p_range`, resolved per episode by the
  env into the model's `stale_p`; worst itself draws U(0, worst fraction)) and actuation delay U{3,4} (`delay_range`
  [3,4]; this is also worst's own range, written explicitly). Noise delay overrides the world delay (as pilot 1).
- Unchanged: stage-1 init, cand_s2_g17 inner loop, decimation 5, training hold 3 s (eval 10 s), 22 envs, ~3 h wall cap,
  batch/rollout sizes (n_steps 256 x 22 envs, batch 256), noise spec seed 1000.

Eval (same as pilot 1): suite N50 = seeds 600000..600049, delay 0 (noise model supplies the delay), at `realistic` and
`worst` (`{"model": null, "level": L, "seed": 1000}`), three actors on identical worlds/noise draws: law (interface,
decimation 5), stage-1 policy, pilot-2 FINAL checkpoint only (no selection). Reported: counts with Clopper-Pearson 95% CIs,
paired discordance (stage-2 vs stage-1 vs law), |s| at switch (true) p50/p95/max, trip reasons, both scores (online primary,
post-hoc secondary), and learning curves per curriculum stage: success / trip rate, KL to stage 1, policy std, action-rate
RMS, explained variance. No threshold: success is judged only as "stage-2 better than stage-1 beyond paired noise" (a
discordant split, e.g. >= 5 vs <= 1 only-stage-2 vs only-stage-1 on the primary score at worst) and is otherwise reported as
no improvement.

## 5. Stage 1 on tuned_v3n (re-registered 2026-12-04 BEFORE training; same recipe as section 2)

Why: the final stage-2 run must use the phase-2 inner loop (tuned_v3n: OSC gains + LQR K/lqr_a_max + energy-law constants
searched jointly under measured real-arm noise; V1 48/50, V2 41/50, V3 2/50 in its own noisy validation). Parameter set =
`rl_swingup/params/v3n.json`, a verbatim copy of `outputs/goal1_noisy_search_2026-12-04/selected.json` (key 28cd16c084145bc3).
- Parity first (`tests/mujoco/test_rl_swingup_v3n_parity.py`): the env with `law_mode="harness"`, decimation 1, v3n params,
  on the noisy search's V1 worlds seeds 70000..70004 (each carries `world["noise"]`, used verbatim by the env) must match
  `run_world` on success / flip_and_hold / switch time / |s| at switch / final |phi| to 1e-9 (tolerance in the test).
  The result is reported as bit-level or outcome-level.
- Recipe: BC + DAgger exactly as section 2 (80 demos + 6 iterations x 80 episodes, beta = 0.5**i, final 150-epoch fit,
  MLP 2x128 tanh, decimation 5, kick_peak action scale, training seeds >= 100000, holdout >= 300000), v3n law as the expert,
  CLEAN sampled worlds (delay in {3,5}, encoder latency, friction scale, rod scale). One adaptation: friction feedforward OFF
  in the sampled worlds (`--sample-ff off`), since the v3n real config keeps UR friction_comp and the noisy search ran with
  ff False. No noise in stage 1 (stage 2 adds it).
- Gate (as section 2): on V1 seeds 50000..50049 (the clean gain-search suite, delay 3), `count(policy official success) >=
  count(law at the same decimation/interface) - 2`. Reported regardless: V2 (50000.., delay 5) and V3 (K=0 counterfactual),
  the 500 Hz harness law, paired discordants, action RMSE, |s| at switch p50/p95/max, rate/guard trips; ALSO the noisy
  validation suites the parameter set was selected on (NV1/NV2/NV3 = the noisy search's V1/V2/V3, seeds 70000/71000/72000, noise
  verbatim from the worlds; pass rules >=45, >=40, <=5 as in that search) for policy, law-via-interface and harness law. The
  clean-V1 gate is the gate; NV1-3 are reported, not gated. NOTE: seeds 70000..70004 are used for the parity check only (no
  training or selection).
- A failed gate is reported as failed; no retraining against gate seeds.
