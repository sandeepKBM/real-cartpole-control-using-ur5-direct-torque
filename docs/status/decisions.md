# Decision ledger — real_Cartpole

User rulings, newest first. Only the user's own words count as a ruling.

| date | ruling (user's words / selected option) | replaces |
|---|---|---|
| 2026-12-06 | Workspace volume: "I have a volume so plus or minus 10 cm okay that volume 10 cm cylinder in the X axis" / shape "X unlimited, radius 10 cm" / points "just the arm okay not the rest they do not need to be counted okay" — the arm tool point stays within 10 cm of the world-X line through its start position; travel along X is not limited by the volume; pendulum points are not counted. Use it in sim first ("let us start with this volume") | empty `workspace_volume`; agent ASSUMED box (2026-12-05, never committed) |
| 2026-12-05 | Learned-model training round 2: "Just first just train to get the maximum number of wins okay I will say later" (success test defined later); sim additions selected: no controller friction ff, workspace volume, unmeasured disturbances; "encoder offset can be done by code no need to fix the model for that"; compute: IBRL + residual SAC, 3 seeds, no time cap | 2026-12-04 prereg section 7 budget (500k steps or 4 h) |
| 2026-12-05 | Goal 1 swing-up, two options kept: "my intuition says the learned model is the best okay but have a option to also use energy law okay we have both the learned model and that as 2 options to go forward" — no real arm for now: "first we get the best learned model possible here in sim adding in all the thing sw ehave seen in real to train it well okay and here the goal is not number of success whether success is possible or not" | 2026-12-04 method-comparison framing (learned policy must beat the law) |
| 2026-12-04 | Swing-up learning: "I want the RL model ot learn the energy law and then we add in noise and other real world disturbances okay" — RL policy (output = desired cart acceleration) first learns the energy law, then trains under the measured real-arm noise; LQR catch, inner loop and guards unchanged | AGENTS.md "Do not use RL for this" (Goal 1 swing-up) |
| 2026-12-04 | Guards with the delay predictor on: "keep them on" — guards read the MEASURED pendulum state, not the predicted one | — |
| 2026-12-04 | UR friction compensation: "stay on built in version no need to do for our case for now" — `friction_comp=True` (v1); no v2 per-joint viscous/coulomb scales | — |
| 2026-12-03 | Catch inner loop: "try both okay" — arm A (gain switch at the LQR handoff) and arm B (one gain set for swing-up and catch), both searched in sim | — |
| 2026-12-03 | Friction: "Not yet" — keep UR friction_comp only; no controller-side friction compensation for now | — |
| 2026-12-03 | "Velocity control then torque switch": "Neither for now" — no velocity-reference hold port, no speedL→directTorque switch; Goal 1 keeps position reference | — |
| 2026-12-03 | Guards: "our guards are too hard and bad ... I want to overhaul in fact delete them" / "and rewrite them" / "they are being a impedance to our development"; group 4 (timing, stale state, connection, e-stop latch, NaN, robot safety status, joint limits, torque clip) "okay" to keep. Path-relative tube guards (Y/Z/orthogonal drift, orientation error, axis-error growth, waypoint jump, drive travel) stop tripping by default (`guard_profile: workspace`); spatial safety = absolute workspace volume in the robot base frame; old tube kept as `guard_profile: legacy_tube` | CLAUDE.md §4 "do not weaken" for the tube guards; 0.03 m drift / 0.25 rad orientation as trip limits |
| 2026-11-30 | Real experiment uses "the osc one not reduced space controller" (`XAxisCartesianImpedanceController`), rig = Goal 1: `ARM_Q0` with `wrist_2=-90 deg`, `pendulum_attachment_realrod.xml` | — |
| 2026-11-30 | Encoder: "USB into UR5e PC" — Nano ESP32 read by pyserial on thinkrobot (RTDE host); laptop TCP bridge is logging-only | 2026-11-18 laptop bridge path for control use |
| 2026-11-30 | Scope: "everything okay all authorised" — build stages r0_receive, r1_shadow, r2_damp, r3_catch, r3_flip_hold; each stage is still run by the user on thinkrobot | plan stopping at R2 (encoder plan Q6) |
| 2026-11-30 | Drive axis: "World X" (kappa_hang 0.70 at this pose; the sim-validated axis) | — |
| 2026-11-30 | Friction on the real arm: "UR friction_comp only" — `directTorque(..., friction_comp=True)`, controller `friction_feedforward: false` | sim config's controller friction_ff |
| 2026-11-30 | Encoder wiring: "Fixed (3.3V part / shifter)" | 2026-11-18 open item (5 V MISO into 3.3 V GPIO) |

## Open

- ASSUMED (agent-proposed, not a ruling): model/measured TCP motion mismatch trip 3 mm over 20 cycles (real captures max 0.29 mm); vibration guard `max_qd_hf_rms_radps` in tuned_v2_modelrate: r2_damp 0.01, r3_catch 0.032, r3_flip_hold / r1_shadow 0.03 rad/s (real tuned_v1 oscillation 0.052; real moves <= 0.002; sim flip_hold max 0.019). Re-derive after the robust-search winner.
- ASSUMED (agent-proposed, not a ruling): per-stage rate limits in `config/ur5e_real_pendulum_goal1_osc_tuned_v2_modelrate.yaml` (r2_damp TCP 0.125 m/s / 2.1 m/s^2; r3_catch 2.0 rad/s / 0.8 m/s / 16.5 m/s^2; r3_flip_hold 3.0 rad/s / 1.5 m/s / 17.1 m/s^2), from 1.5x the 2026-11-30 bundle's sim stage peaks and >= 3x measured model-estimate noise. Re-derive from the new robust-search winner before r3.
- Model/measured TCP mismatch guard vs repeated RTDE samples: a repeated sample reads as zero measured motion, so at swing-up TCP speed (~0.9 m/s, sim) a repeat run of 3-4 cycles (MEASURED 6 of 4452 runs) gives 5-7 mm > the 3 mm limit and trips r3_flip_hold. Option: the guard skips a sample whose q is bit-identical to the previous one (no new measurement). Guard logic change: needs a ruling. Evidence: `outputs/stale_refractory_ab_2026-12-04/`.
- PolyScope TCP offset (must be flange) and payload (pendulum assembly): user "Not sure" (2026-11-30); r0_receive logs what the robot reports, decide then.
- Real pendulum mass / COM (free swing identifies only mgr/I).
