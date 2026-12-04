"""RL swing-up for Goal 1 (user ruling 2026-12-04): learn the energy law, then train under noise.

Stage 1  behaviour cloning + DAgger of the existing energy-shaping law (``stage1.py``).
Stage 2  PPO initialised from stage 1 with a decaying KL penalty (``stage2.py``).
Both act through ``Goal1SwingupEnv`` (``env.py``): the REAL harness plant, OSC inner loop,
encoder emulator, LQR catch and guards; the policy replaces ONLY the swing-up cart
acceleration command. Scoring is ``evaluate.py`` (the gain search's pre-registered rules).

Import is light on purpose (no mujoco / torch at package import).
"""
