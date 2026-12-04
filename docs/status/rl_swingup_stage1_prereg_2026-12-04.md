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
