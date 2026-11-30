# Decision ledger — real_Cartpole

User rulings, newest first. Only the user's own words count as a ruling.

| date | ruling (user's words / selected option) | replaces |
|---|---|---|
| 2026-11-30 | Real experiment uses "the osc one not reduced space controller" (`XAxisCartesianImpedanceController`), rig = Goal 1: `ARM_Q0` with `wrist_2=-90 deg`, `pendulum_attachment_realrod.xml` | — |
| 2026-11-30 | Encoder: "USB into UR5e PC" — Nano ESP32 read by pyserial on thinkrobot (RTDE host); laptop TCP bridge is logging-only | 2026-11-18 laptop bridge path for control use |
| 2026-11-30 | Scope: "everything okay all authorised" — build stages r0_receive, r1_shadow, r2_damp, r3_catch, r3_flip_hold; each stage is still run by the user on thinkrobot | plan stopping at R2 (encoder plan Q6) |
| 2026-11-30 | Drive axis: "World X" (kappa_hang 0.70 at this pose; the sim-validated axis) | — |
| 2026-11-30 | Friction on the real arm: "UR friction_comp only" — `directTorque(..., friction_comp=True)`, controller `friction_feedforward: false` | sim config's controller friction_ff |
| 2026-11-30 | Encoder wiring: "Fixed (3.3V part / shifter)" | 2026-11-18 open item (5 V MISO into 3.3 V GPIO) |

## Open

- PolyScope TCP offset (must be flange) and payload (pendulum assembly): user "Not sure" (2026-11-30); r0_receive logs what the robot reports, decide then.
- Real pendulum mass / COM (free swing identifies only mgr/I).
