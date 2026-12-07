"""Gymnasium env for the Goal 1 swing-up: the REAL harness plant, a learned cart-acceleration law.

What is real (imported from ``tools/diagnostics/pendulum_goal1_cascade_sim.py``, NOT re-modelled)
---------------------------------------------------------------------------------------------
the compiled UR5e + ``pendulum_attachment_realrod.xml`` MuJoCo model (with the per-world friction
and rod-mass perturbation), the OSC inner loop at 500 Hz with actuation delay
(``build_initial_state_and_adapter`` -> the adapter's ``ImpedanceSafetyMonitor``), the encoder
emulator (14-bit, latency, jitter, dropout, LS velocity), the optional delay predictor, the
production ``Goal1Cascade`` (LQR switch + catch, targets carried across the switch), the
production ``CartesianMoveMonitor`` on a sim clock (``SimRateGuard``) and the tip-floor check.
The only thing that is new is the per-tick loop, which cannot be reused by import because the
harness keeps it inline in one function; it is a line-for-line copy of ``_run_goal1_cascade_sim``
for the parts that touch the plant, checked by ``tests/mujoco/test_rl_swingup_parity.py``
(bit-identical outcome vs ``goal1_osc_gain_search.run_world`` on the same world).

Loop structure
--------------
One control TICK = 2 ms (500 Hz) = ``sense()`` (truth -> encoder -> noise hook -> ``Goal1Cascade``
inputs, state build) followed by ``act(u)`` (cascade step, guards, OSC, ``mj_step``). The POLICY
acts every ``decimation`` ticks (default 5 = 100 Hz) with a zero-order hold. ``reset()`` runs
``sense()`` of tick 0 and returns the observation of THAT tick; ``step(a)`` acts on it, runs the
remaining ``decimation - 1`` held ticks, then senses the next decision tick. So the observation
the policy sees and the expert label ``info["expert_action"]`` (the law evaluated on exactly the
same sensed state, via a deep copy of the cascade) belong to the same tick.

What the policy replaces
------------------------
Only the swing-up cart-acceleration command ``u`` (law: ``clip(a_energy + a_recenter, +-a_max)``,
plus the open-loop cosine seed kick, which the policy must reproduce or invent). The cascade is
stepped normally for the handoff test and for the LQR phase; in the swing-up phase its reference
is then RE-INTEGRATED from the previous reference with the policy's ``u`` using the law's own
arithmetic (``v += u dt; x += v dt``). Everything downstream (OSC, guards, LQR) is unchanged.
After the handoff gate fires (|s| <= s_switch and |phi_up| <= phi_switch_max on the ESTIMATED
state, tested by the cascade) the env fast-forwards the LQR hold window inside the SAME ``step``
call (the policy has no further influence) and terminates.

Observation (no privileged simulator state; every term exists in the real cascade at run time)
-----------------------------------------------------------------------------------------------
base (9): sin(phi_sw), cos(phi_sw) of the ENCODER estimate; thetadot estimate / 10; measured
cart x - x0 (m) / 0.25; measured cart v / 1; cascade reference position target_x - x0 / 0.25;
cascade reference velocity target_x_vel; energy error (E - E_top)/E_top on the estimate; elapsed
swing-up time / 2 s clipped to 1 (the law's seed kick is a function of time, so time since start
is a signal the real cascade has). The observation is ``[base_t, base_{t-1} .. base_{t-k},
a_{t-1} .. a_{t-k}]`` (k = ``history_k``, default 8; padded by repeating the first observation /
zero actions). ``info`` carries diagnostics ONLY (never fed to the policy): truth state, guards,
the expert label.

Reward (documented, all weights in ``RewardConfig``)
----------------------------------------------------
No alive bonus (the old gain-scheduling RL collapsed to "never move" with one; see
docs/CURRENT_STATUS.md). Terms: (1) MAIN: +``success`` on flip-and-hold (scored exactly like the
gain search: held through ``hold_s``, bounded, converged, no guard). (2) energy shaping,
potential-based so it cannot change the optimal policy: ``gamma*Phi(s') - Phi(s)``,
``Phi = -w_energy*|E - E_top|/E_top``. (3) arrival quality at the handoff:
``w_switch*(1 - min(|s|, 2 s_switch)/(2 s_switch))`` on the TRUE s. (4) partial credit for time
upright after the switch ``w_hold*upright_fraction``. (5) guard-proximity penalty per policy step,
``w_guard*max(0,(r-0.7)/0.3)^2`` with r = max over the step's ticks of {|qd|max/3.0,
tcp speed/limit, orientation error/0.25, |x-x0|/0.25}. (6) action-rate penalty
``w_rate*(a_t - a_{t-1})^2``. (7) a large termination penalty ``guard`` on any guard trip.
(8) ``timeout`` penalty when the swing-up never reaches the handoff gate.

Noise hook: see ``rl_swingup/noise_hook.py``.
"""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from controller_core.workspace_volume import anchor_volume_from_points
from rl_swingup import worlds as W
from rl_swingup.disturbances import DisturbanceSchedule, resolve_spec as resolve_disturbance
from rl_swingup.noise_hook import call_hook, resolve_noise

BASE_DIM = 9

# Privileged (true-state) features for an ASYMMETRIC critic, ``info["priv_obs"]`` when
# ``privileged_obs=True``. Never part of the policy observation. Layout (PRIV_DIM = 13, float32):
#   0 sin(phi_sw_true)   1 cos(phi_sw_true)       true hinge angle from hanging
#   2 thetadot_true / 10
#   3 (x_true - x0) / 0.25   4 v_true              true cart (TCP) x relative to start, true x velocity
#   5 (E_top - E_true) / E_top                     true energy error (>= 0 below the top)
#   6 s_true / 2                                   true unstable mode thetadot + omega*phi_up
#   7 actuation_delay_steps / 5                    world delay actually applied (after the noise rule)
#   8 stale_fraction                               noise-episode stale-read fraction (0 if no noise model)
#   9 wrist_gain                                   mean noise-episode torque gain of wrist_1..3 (1 if none)
#   10 friction_scale                              world friction scale actually applied (incl. noise scale)
#   11 (rod_scale - 1) / 0.05                      the world's rod-mass scale
#   12 min(t / 5 s, 1)                             normalized time
PRIV_DIM = 13
PRIV_LAYOUT = ("sin_phi", "cos_phi", "thetadot/10", "x_dev/0.25", "v", "E_err_norm", "s/2",
               "delay/5", "stale_frac", "wrist_gain", "friction_scale", "rod_scale_norm", "t/5")
_FK_EVERY = 5   # ticks between tip-floor FK checks (same stride as gain-search floor_clearance)


@dataclass
class RewardConfig:
    success: float = 10.0
    guard: float = 50.0            # termination penalty, any guard trip
    timeout: float = 5.0           # swing-up never reached the handoff gate
    w_energy: float = 1.0          # potential-based energy-error shaping
    gamma: float = 0.99            # must match the PPO gamma for the shaping to be potential-based
    w_switch: float = 1.0          # arrival quality (true |s| at the handoff)
    w_hold: float = 3.0            # partial credit: fraction of the hold window spent upright
    w_guard: float = 0.5           # proximity-to-guard penalty (per policy step)
    w_rate: float = 0.02           # action-rate penalty
    upright_phi_rad: float = 0.7   # "upright" = |phi_up| below this (gain search FALL_PHI_RAD)
    # Energy shaping is gamma*Phi(s') - Phi(s) on every NON-terminal step; the final step omits its term, so the
    # telescoped shaping does not cancel (policy-invariance needs Phi(terminal) = 0, i.e. the last step adds
    # -Phi(s_{T-1}); on a timeout, which a bootstrapping learner treats as a continuation, gamma*Phi(s_T) - Phi(s_{T-1})
    # with s_T the real final observation). False (default) = the historical rewards, unchanged.
    terminal_shaping: bool = False


@dataclass
class _Tick:
    """Everything ``sense()`` produced for the tick about to be acted on."""
    t: float
    theta_true: float
    thd_true: float
    theta: float
    thetadot: float
    state: object
    x_cart: float
    v_cart: float


class Goal1SwingupEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self, *, params=None, inner_config: Optional[str | Path] = None,
        cfg_dir: Optional[str | Path] = None, decimation: int = 5, history_k: int = 8,
        hold_s: float = 10.0, duration_s: float = 30.0, init_noise: Optional[dict] = None,
        noise=None, world_sampler=None, online_rate_guard: bool = True,
        online_tip_guard: bool = True, record_series: bool = False,
        k_override=None, action_scale: Optional[float | str] = "kick_peak",
        reward: Optional[RewardConfig] = None, workspace_volume=None,
        predictor: Optional[dict] = None, abort_on_fall: bool = True,
        law_mode: str = "policy", noise_delay_rule: str = "harness",
        sample_ff: str = "random",
        privileged_obs: bool = False,
        force_ff: Optional[bool] = None, disturbance=None,
        gravity_feedforward_model: Optional[str] = None,
    ) -> None:
        """``decimation``: control ticks per policy step (500 Hz / decimation).
        ``hold_s``: LQR hold window after the handoff (0 -> terminate at the handoff, used for
        data collection). ``duration_s``: total episode horizon (gain search: 30 s).
        ``init_noise``: {"phi_sw_rad": std, "thetadot": std} initial-condition noise.
        ``noise``: None | real-arm noise spec dict {"model", "level", "seed", "overrides"} (passed to
        ``simulation.real_arm_noise.episode_from_spec`` with the seed derived per episode; same
        semantics as the harness) | a ``noise_hook`` object. ``world_sampler``: callable seed -> world dict (default
        ``worlds.sample_world``); an explicit world can also be passed to ``reset``.
        ``online_rate_guard``: SimRateGuard terminates on a rate-guard trip (training); the
        evaluation sets it False and scores the recorded series post hoc exactly like the gain
        search. ``record_series``: keep the per-tick series for that replay.
        ``action_scale``: m/s^2 for action = +-1 ("kick_peak", default -> max(a_max, seed-kick
        peak accel), with the law's a_max clip re-applied after the kick; None -> a_max; float).
        Calibrated 2026-12-04 (prereg): a_max alone clips the 7.8 m/s^2 kick and loses 6/30. ``abort_on_fall``: stop the hold window
        once |phi_up| exceeds ``hold_tol`` (outcome identical: ``bounded`` can no longer hold).
        ``noise_delay_rule``: "harness" | "override" (see reset).
        ``force_ff``: None (default: the world's own ``ff``) | True | False -- overrides ``world["ff"]`` (the
        inner-config choice, ``..._ff{0,1}.yaml``) after the world and any noise-hook overrides are
        fixed; the world in ``info`` shows the forced value. Ignored when an explicit ``inner_config`` is given.
        ``disturbance``: None (default, off) | spec accepted by ``disturbances.resolve_spec`` (dict,
        "default", JSON). Unmeasured events (hinge pushes, encoder spikes, delay spikes, stale bursts),
        independent of ``noise``; see ``rl_swingup/disturbances.py`` (all parameters ASSUMED).
        ``law_mode``: "policy" (default, the interface) or "harness" (ignore the action and
        actuate the cascade's own output at every tick: the parity mode)."""
        super().__init__()
        if law_mode not in ("policy", "harness"):
            raise ValueError("law_mode must be 'policy' or 'harness'")
        if int(decimation) < 1:
            raise ValueError("decimation must be >= 1")
        self.params = W.load_params(params)
        self.inner_config = None if inner_config is None else Path(inner_config)
        self.cfg_dir = Path(cfg_dir) if cfg_dir is not None else W.default_cfg_dir()
        self.decimation = int(decimation)
        self.history_k = int(history_k)
        self.hold_s = float(hold_s)
        self.duration_s = float(duration_s)
        self.init_noise = dict(init_noise or {})
        self._noise_spec = noise
        self.world_sampler = world_sampler or W.sample_world
        self.online_rate_guard = bool(online_rate_guard)
        self.online_tip_guard = bool(online_tip_guard)
        self.record_series = bool(record_series)
        self.k_override = None if k_override is None else [float(v) for v in k_override]
        self.reward_cfg = reward or RewardConfig()
        self.workspace_volume = workspace_volume
        self.predictor_cfg = predictor
        self.abort_on_fall = bool(abort_on_fall)
        self.law_mode = law_mode
        if noise_delay_rule not in ("harness", "override"):
            raise ValueError("noise_delay_rule must be 'harness' or 'override'")
        self.noise_delay_rule = noise_delay_rule
        if sample_ff not in ("random", "off"):
            raise ValueError("sample_ff must be 'random' or 'off'")
        self.sample_ff = sample_ff   # 'off': sampled (training) worlds get friction feedforward OFF (v3n real config)
        if force_ff is not None and not isinstance(force_ff, (bool, np.bool_)):
            raise ValueError("force_ff must be None, True or False")
        self.force_ff = None if force_ff is None else bool(force_ff)
        # None = the inner_config's mujoco.gravity_feedforward_model if one is given, else "live"
        # (historical: the adapter adds the TRUE plant's gravity). "nominal": the feedforward uses the
        # model as it was before the world's rod_scale was applied (a real rod-mass mismatch).
        if gravity_feedforward_model not in (None, "live", "nominal"):
            raise ValueError("gravity_feedforward_model must be None, 'live' or 'nominal'")
        self.gravity_feedforward_model = gravity_feedforward_model
        self._disturbance_spec = resolve_disturbance(disturbance)
        self.hold_tol_rad = 0.35
        self.privileged_obs = bool(privileged_obs)   # info["priv_obs"] only; touches no RNG, obs or reward

        su = self.params["swingup"]
        self.a_max = float(su["a_max"])
        if action_scale is None:
            self.action_scale = self.a_max
        elif action_scale == "kick_peak":
            self.action_scale = max(self.a_max, W.kick_peak_accel(su))
        else:
            self.action_scale = float(action_scale)
        self.obs_dim = BASE_DIM * (self.history_k + 1) + self.history_k
        self.observation_space = spaces.Box(-np.inf, np.inf, (self.obs_dim,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (1,), np.float32)

        self._gs = W.gs_module()
        from tools.diagnostics import pendulum_goal1_cascade_sim as g1sim
        self._g1 = g1sim
        self._bundle = __import__("json").loads(self._gs.BUNDLE.read_text())
        self._limits, self._stage_env = self._gs.stage_move_limits()
        self._min_tip_z = self._stage_env.min_tip_z_m
        import yaml
        self._pend_section = yaml.safe_load(self._gs.MODELRATE.read_text()).get("pendulum")
        self._rig = None
        self._stack: Optional[contextlib.ExitStack] = None
        self._ep = None   # per-episode namespace (None between episodes)
        self.last_info: dict = {}

    # ------------------------------------------------------------------ plumbing
    @property
    def rig(self):
        if self._rig is None:
            self._rig = self._g1.make_rig()
        return self._rig

    def set_noise(self, spec) -> None:
        """Replace the noise spec (curriculum hook); takes effect at the next ``reset``."""
        self._noise_spec = spec

    def set_disturbance(self, spec) -> None:
        """Replace the disturbance spec (curriculum hook; None = off); takes effect at the next ``reset``."""
        self._disturbance_spec = resolve_disturbance(spec)

    def close(self) -> None:
        self._release_model()

    def _release_model(self) -> None:
        if self._stack is not None:
            self._stack.close()
            self._stack = None

    # ------------------------------------------------------------------ reset
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        options = dict(options or {})
        if seed is None:
            seed = int(self.np_random.integers(1, 2**31 - 1))
        seed = int(seed)
        self._release_model()
        g1 = self._g1
        gs = self._gs
        rng = np.random.default_rng(seed)
        world = dict(options["world"]) if options.get("world") is not None else \
            dict(self.world_sampler(seed))
        if options.get("world") is None and self.sample_ff == "off":
            world["ff"] = False
        # A world that carries its own real-arm noise episode ("noise": spec, as the noisy gain search's worlds do)
        # uses it VERBATIM (seed not re-derived, delay rule = harness: used when the world's delay is 0),
        # overriding the env-level spec.
        world_noise = world.get("noise")
        spec = world_noise if isinstance(world_noise, dict) else self._noise_spec
        real_noise = isinstance(spec, dict) and "level" in spec
        noise = None if real_noise else resolve_noise(spec)
        noise_ep = None
        if real_noise:
            # Real-arm noise model spec (simulation/real_arm_noise.py): passed straight through,
            # the seed derived per episode so episodes differ but are reproducible from `seed`.
            from simulation.real_arm_noise import episode_from_spec
            ep_spec = dict(spec)
            if not isinstance(world_noise, dict):
                ov_spec = dict(ep_spec.get("overrides") or {})
                if "stale_p_range" in ov_spec:   # env-resolved: per-episode U(lo, hi) stale fraction
                    lo, hi = ov_spec.pop("stale_p_range")
                    ov_spec["stale_p"] = float(np.random.default_rng(seed + 303).uniform(lo, hi))
                    ep_spec["overrides"] = ov_spec
                ep_spec["seed"] = int((int(spec.get("seed", 0)) * 1_000_003 + seed) % (2**31 - 1))
            noise_ep = episode_from_spec(ep_spec)
            if noise_ep is not None and noise_ep.level == "off":
                noise_ep = None

        ov = call_hook(noise, "world_overrides", {}, np.random.default_rng(seed + 101), dict(world))
        world.update(ov or {})
        if self.force_ff is not None:
            world["ff"] = self.force_ff
        call_hook(noise, "reset", None, np.random.default_rng(seed + 202))

        if noise_ep is not None:
            # same rules as the harness's run_goal1_cascade_sim: friction scale multiplies,
            # delay is used only when the world's own delay is 0
            world["fs"] = float(world["fs"]) * float(noise_ep.friction_scale)
            if int(world.get("delay", 0)) == 0 or (self.noise_delay_rule == "override" and not isinstance(world_noise, dict)):
                # harness rule: noise delay only when the world's is 0; "override": the noise
                # model's delay always replaces the world's (curriculum: off -> sampled 3/5-step
                # world delay, realistic/worst -> the measured delay)
                world["delay"] = int(noise_ep.delay_steps)
        rig = self.rig
        model = rig["model"]
        constants = rig["constants"]
        hanging, inverted = rig["hanging_angle"], rig["inverted_angle"]
        arm_q = rig["arm_q"]
        self._stack = contextlib.ExitStack()
        pj = {}
        if noise_ep is not None:   # per-joint stiction / damping scales of the noise model (harness rule)
            pj = {"frictionloss_scale_joints": getattr(noise_ep, "friction_scale_joints", None),
                  "damping_scale_joints": getattr(noise_ep, "damping_scale_joints", None)}
        gff = self.gravity_feedforward_model
        if gff is None and self.inner_config is not None:
            gff = g1.load_config(self.inner_config)["mujoco"].get("gravity_feedforward_model", "live")
        gff = gff or "live"
        if gff not in ("live", "nominal"):
            raise ValueError(f"gravity_feedforward_model must be 'live' or 'nominal'; got {gff!r}")
        nom_out = {} if gff == "nominal" else None
        self._stack.enter_context(g1.perturbed_model(
            model, frictionloss_scale=world["fs"], rod_scale=world["rod_scale"],
            nominal_out=nom_out, **pj))
        gravity_model = None if nom_out is None else nom_out["model"]

        # ---- config: exactly as gain-search run_world (or an explicit inner config)
        if self.inner_config is not None:
            cfg_path = self.inner_config
        else:
            p = self.params
            key = gs.params_key({k: p[k] for k in (*gs.INNER_GAIN_KEYS, "diag")})
            cfg_path = Path(self.cfg_dir) / f"{key}_ff{int(world['ff'])}.yaml"
            if not cfg_path.exists():
                gs.write_catch_config(p, world["ff"], cfg_path)
        config = g1.load_config(cfg_path)
        b = self._bundle
        cc = {k: float(b["constants"][k]) for k in ("omega", "i_pivot", "mgr", "e_top")}
        K = self.params["K"] if self.k_override is None else self.k_override
        cascade = g1.Goal1Cascade(
            hanging_angle=hanging, inverted_angle=inverted, omega=cc["omega"],
            i_pivot=cc["i_pivot"], mgr=cc["mgr"], e_top=cc["e_top"], swingup=self.params["swingup"],
            K=np.asarray(K, dtype=np.float64), lqr_a_max=float(self.params["lqr_a_max"]),
            v_max=float(b["lqr"]["v_max"]), s_switch=float(b["switch"]["s_switch"]),
            phi_switch_max_rad=float(b["switch"]["phi_switch_max_rad"]), dt=g1.CONTROL_DT,
            mode="flip_hold")

        # ---- initial state (hanging at rest + optional initial-condition noise)
        theta0, thd0 = float(hanging), 0.0
        start = options.get("start")
        if start is not None:
            theta0 = float(hanging) + float(start.get("phi_sw_rad", 0.0))
            thd0 = float(start.get("thetadot", 0.0))
        elif self.init_noise:
            irng = np.random.default_rng(seed + 303)
            theta0 += float(irng.normal(0.0, self.init_noise.get("phi_sw_rad", 0.0)))
            thd0 += float(irng.normal(0.0, self.init_noise.get("thetadot", 0.0)))
        import mujoco
        data = mujoco.MjData(model)
        site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
        joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in g1._JOINTS]
        pend_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "/pendulum_hinge")
        pq, pd = int(model.jnt_qposadr[pend_jid]), int(model.jnt_dofadr[pend_jid])
        tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "/pendulum_tip_site")
        if tip_id < 0:
            tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "pendulum_tip_site")
        data.qpos[:6] = arm_q
        data.qpos[pq] = theta0
        data.qvel[:] = 0.0
        data.qvel[pd] = thd0
        mujoco.mj_forward(model, data)

        controller_cfg = copy.deepcopy(config["controller"])
        safety_sec = dict(controller_cfg.get("safety") or {})
        safety_sec["guard_profile"] = "workspace"
        if self.workspace_volume is not None:
            wv = self.workspace_volume
            safety_sec["workspace_volume"] = wv.to_dict() if hasattr(wv, "to_dict") else copy.deepcopy(wv)
        controller_cfg["safety"] = safety_sec
        state0, adapter = g1.build_initial_state_and_adapter(
            model, data, site_id, joint_ids, controller_cfg=controller_cfg,
            transport_axis_index=0, target_x_delta=0.0, controller_kind="impedance",
            force_hold_current_pose=False,
            gravity_mode=config["mujoco"].get("gravity_mode", "gravity_comp"),
            gravity_source=config["mujoco"].get("gravity_source", "pinocchio"),
            coriolis_feedforward=bool(config["mujoco"].get("coriolis_feedforward", True)),
            torque_limit_scale=1.0,
            gravity_feedforward_model=gff, gravity_model=gravity_model,
            gravity_scratch_data=None if gravity_model is None else mujoco.MjData(gravity_model))
        x0 = float(state0.ee_pos[0])
        cascade.reset(x0)
        adapter.actuation_delay_steps = max(int(world["delay"]), 0)
        eff_safety = adapter.safety_monitor.cfg
        ws_seen = {"theta": float(theta0)}
        if eff_safety.workspace_volume is not None:
            ws_model = g1.WorkspacePointModel(
                pendulum=g1.PendulumGeometry.from_section(config.get("pendulum") or {}))
            adapter.workspace_points_fn = lambda st: ws_model.point_set(st.q, ws_seen["theta"])
            # x_line_cylinder: centre it on the start tool point before the first step (no-op for planes).
            anchor_volume_from_points(eff_safety.workspace_volume, ws_model.point_set(state0.q, ws_seen["theta"]), force=True)

        enc = self._gs._encoder(world["latency_ms"])
        emu = g1.EncoderEmulator(enc, hanging_angle=hanging, inverted_angle=inverted,
                                 seed=int(world["seed"]), theta0=theta0, thetadot0=thd0)
        pred = None
        pred_tau = 0.0
        if self.predictor_cfg is not None and bool(self.predictor_cfg.get("enabled", False)):
            pred_tau = float(self.predictor_cfg.get("assumed_latency_s", 0.0))
            if pred_tau > 0.0:
                pred = g1.make_predictor(model, arm_q, hanging, constants)
        rguard = g1.SimRateGuard(self._limits, state0=state0, hard=True) \
            if self.online_rate_guard else None
        nrt = None
        if noise_ep is not None:
            from simulation.real_arm_noise import RealArmNoise, make_fk
            nrt = RealArmNoise(noise_ep, fk=make_fk(model, site_id, joint_ids))
        fk_model = g1.WorkspacePointModel(
            pendulum=g1.PendulumGeometry.from_section(self._pend_section or {})) \
            if (self.online_tip_guard and self._min_tip_z is not None) else None

        ns = type("Ep", (), {})()
        ns.seed, ns.world, ns.noise, ns.nrt, ns.late_left = seed, world, noise, nrt, 0
        ns.model, ns.data, ns.site_id, ns.joint_ids = model, data, site_id, joint_ids
        ns.pq, ns.pd, ns.tip_id = pq, pd, tip_id
        ns.cascade, ns.adapter, ns.emu, ns.pred, ns.pred_tau = cascade, adapter, emu, pred, pred_tau
        ns.rguard, ns.fk_model, ns.ws_seen = rguard, fk_model, ws_seen
        ns.state0, ns.x0 = state0, x0
        ns.gravity_model = gravity_model
        # reused by every _sense(): no per-tick MjData allocation (an MjData of the gravity model if given)
        ns.grav_scratch = mujoco.MjData(model if gravity_model is None else gravity_model)
        ns.hanging, ns.inverted, ns.constants = hanging, inverted, constants
        ns.cc, ns.cfg_path = cc, cfg_path
        ns.omega, ns.mgr, ns.i_pivot = (float(constants.omega_natural_radps),
                                         float(constants.mgr_nm), float(constants.i_pivot_kgm2))
        ns.noise_ep = noise_ep
        ns.dist = None if self._disturbance_spec is None else DisturbanceSchedule(
            self._disturbance_spec, seed, int(self.duration_s * g1.RATE_HZ), g1.CONTROL_DT)
        ns.dist_stale_left = 0       # remaining frozen-arm-state cycles
        ns.dist_last_arm = None      # last fresh arm-state fields (frozen copy source)
        ns.dist_delay_extra = 0      # extra actuation-delay steps currently requested ...
        ns.dist_delay_end = 0        # ... until this control tick (exclusive)
        ns.dist_delay_applied = 0    # extra steps currently applied to the adapter FIFO
        ns.base_delay = max(int(world["delay"]), 0)
        ns.last_tau_ctrl = None      # last controller torque applied (hold value for a delay spike)
        ns.true_cart = (x0, 0.0)
        ns.step_i = 0
        ns.n_steps = int(self.duration_s * g1.RATE_HZ)
        ns.hold_target = int(self.hold_s * g1.RATE_HZ)
        ns.hold_steps = 0
        ns.switch_step = None
        ns.switch_state = None
        ns.guard = None            # {"reason","t_s","phase"}
        ns.max_phi_after = 0.0
        ns.upright_steps = 0
        ns.min_tip_z = float("inf")
        ns.fk_tip_min = float("inf")
        ns.fell_t = None
        ns.series = ({"q": [], "qd": [], "pos": [], "rotvec": [], "jac": [], "theta": []}
                     if self.record_series else None)
        ns.u_exec = 0.0            # action actually applied this tick (m/s^2)
        ns.tick: Optional[_Tick] = None
        ns.last_obs_base = None
        ns.obs_hist = []
        ns.act_hist = []
        ns.prox = 0.0
        ns.prev_phi_potential = None
        ns.done = False
        ns.reason = None
        ns.prev_a = 0.0
        ns.act_rate_sq = ns.act_abs = 0.0
        ns.n_act = 0
        ns.ep_return = 0.0
        self._ep = ns
        self._sense()
        obs, label = self._observe(first=True)
        ns.prev_phi_potential = self._potential()
        info = self._info(label)
        self.last_info = info
        return obs, info

    # ------------------------------------------------------------------ sense / act (one tick)
    def _sense(self) -> None:
        ep = self._ep
        g1 = self._g1
        while ep.late_left > 0 and not ep.done:
            self._late_tick()
        if ep.done:
            return
        t = ep.step_i * g1.CONTROL_DT
        enc_off = 0.0
        if ep.dist is not None:
            enc_off = self._disturb_pre_sense()
        theta_true = float(ep.data.qpos[ep.pq])
        thd_true = float(ep.data.qvel[ep.pd])
        theta, thetadot = ep.emu.tick(t, theta_true, thd_true)
        if ep.pred is not None:
            theta, thetadot = ep.pred.predict(t, theta, thetadot, ep.pred_tau)
        theta, thetadot = call_hook(ep.noise, "observe", (theta, thetadot), t, theta, thetadot)
        if enc_off != 0.0:
            theta = theta + enc_off   # disturbance: one-sample offset of the OBSERVED angle (truth untouched)
        ep.ws_seen["theta"] = float(theta)
        state = g1.build_mujoco_state(
            ep.model, ep.data, site_id=ep.site_id, joint_ids=ep.joint_ids, time_s=t,
            dt_s=g1.CONTROL_DT, target_x=ep.x0, target_x_vel=0.0, target_x_accel=0.0,
            reference_quat=ep.state0.ee_quat, transport_axis_index=0, gravity_compensation=True,
            gravity_scratch_data=ep.grav_scratch, gravity_model=ep.gravity_model)
        if ep.series is not None:   # recorded from the TRUE state, like the gain search's recorder
            s = ep.series
            s["q"].append(np.array(state.q, dtype=float))
            s["qd"].append(np.array(state.qd, dtype=float))
            s["pos"].append(np.array(state.ee_pos, dtype=float))
            s["rotvec"].append(self._gs._rotvec_from_mat(
                np.array(ep.data.site_xmat[ep.site_id]).reshape(3, 3)))
            s["jac"].append(np.array(state.jacobian, dtype=float))
            s["theta"].append(theta_true)
        ep.true_cart = (float(state.ee_pos[0]), float(state.ee_lin_vel[0]))   # pre-noise (privileged_obs)
        if ep.nrt is not None:
            state = ep.nrt.observe(state)   # what the cascade, the adapter and the guards read
        if ep.dist is not None:
            state = self._disturb_arm_state(state)
        x_cart, v_cart = float(state.ee_pos[0]), float(state.ee_lin_vel[0])
        x_cart, v_cart = call_hook(ep.noise, "observe_cart", (x_cart, v_cart), t, x_cart, v_cart)
        ep.tick = _Tick(t, theta_true, thd_true, float(theta), float(thetadot), state, x_cart, v_cart)

    # ------------------------------------------------------------------ disturbances (opt-in)
    def _disturb_pre_sense(self) -> float:
        """Fire every event due at this tick (catching up over late ticks). Returns the encoder offset."""
        ep = self._ep
        d = ep.dist
        step = ep.step_i
        for e in d.pop_due("push", step):
            ep.data.qvel[ep.pd] += e["dthetadot"]
        enc = sum(e["offset"] for e in d.pop_due("enc", step))
        for e in d.pop_due("stale", step):
            ep.dist_stale_left = max(ep.dist_stale_left, int(e["cycles"]))
        for e in d.pop_due("delay", step):
            if ep.dist_delay_extra > 0 and step < ep.dist_delay_end:
                ep.dist_delay_extra = max(ep.dist_delay_extra, int(e["extra_steps"]))
                ep.dist_delay_end = max(ep.dist_delay_end, step + int(e["duration_steps"]))
            else:
                ep.dist_delay_extra = int(e["extra_steps"])
                ep.dist_delay_end = step + int(e["duration_steps"])
        return float(enc)

    def _disturb_arm_state(self, state):
        """Stale burst: replace the arm-state fields by their last fresh value (same fields as
        ``RealArmNoise.observe``); otherwise remember this fresh state."""
        ep = self._ep
        fields = ("q", "qd", "ee_pos", "ee_quat", "ee_lin_vel", "ee_ang_vel", "jacobian")
        if ep.dist_stale_left > 0 and ep.dist_last_arm is not None:
            ep.dist_stale_left -= 1
            return dataclasses.replace(state, **{f: np.array(v, copy=True) for f, v in ep.dist_last_arm.items()})
        ep.dist_stale_left = 0
        if ep.dist.events["stale"]:   # only pay the copy when a burst can occur
            ep.dist_last_arm = {f: np.array(getattr(state, f), copy=True) for f in fields}
        return state

    def _disturb_sync_delay(self) -> None:
        """Delay spike: make the adapter FIFO length base + (extra while the window is open)."""
        ep = self._ep
        want = ep.dist_delay_extra if ep.step_i < ep.dist_delay_end else 0
        if want == ep.dist_delay_applied:
            return
        ad = ep.adapter
        n_old, n_new = ep.base_delay + ep.dist_delay_applied, ep.base_delay + want
        fifo = ad._delay_fifo
        if n_new == 0:
            fifo.clear()
        elif fifo or ep.last_tau_ctrl is not None:
            if n_new > len(fifo):   # longer delay: hold the torque that is about to be applied / was last applied
                hold = fifo[0] if fifo else ep.last_tau_ctrl
                fifo[:0] = [np.array(hold, dtype=np.float64, copy=True) for _ in range(n_new - len(fifo))]
            elif n_new < len(fifo):  # delay ends: the controller catches up, surplus commands are dropped
                del fifo[:len(fifo) - n_new]
        ad.actuation_delay_steps = n_new
        ep.dist_delay_applied = want

    def _late_tick(self) -> None:
        """Late control cycle (real: host loop overran): previous torque stays applied, no state
        read / control / guard check this tick; the plant keeps running (harness semantics)."""
        import mujoco
        ep = self._ep
        ep.late_left -= 1
        if ep.rguard is not None and hasattr(ep.rguard, "skip_ticks"):
            ep.rguard.skip_ticks(1)
        ep.data.ctrl[:6] = ep.nrt.last_plant_tau
        mujoco.mj_step(ep.model, ep.data)
        ep.step_i += 1
        if ep.step_i >= ep.n_steps:
            ep.done, ep.reason = True, "timeout"

    def _expert_peek(self) -> tuple[float, float]:
        """(unclipped u the law would emit now, same / action_scale clipped to [-1, 1]) on the
        sensed state, computed on a COPY so the live cascade is untouched. 0 outside swing-up."""
        ep = self._ep
        c = ep.cascade
        if c.phase != "swingup":
            return 0.0, 0.0
        k = ep.tick
        peek = copy.deepcopy(c)
        out = peek.step(t=k.t, theta=k.theta, thetadot=k.thetadot, x_cart=k.x_cart, v_cart=k.v_cart)
        if out.switched:
            return 0.0, 0.0
        u = float(out.target_x_accel)
        return u, float(np.clip(u / self.action_scale, -1.0, 1.0))

    def _base_obs(self) -> np.ndarray:
        ep = self._ep
        k = ep.tick
        c = ep.cascade
        phi_sw = self._g1.wrap_pi(k.theta - ep.hanging)
        e = 0.5 * c.i_pivot * k.thetadot ** 2 + c.mgr * (1.0 - math.cos(phi_sw))
        return np.array([
            math.sin(phi_sw), math.cos(phi_sw), k.thetadot / 10.0,
            (k.x_cart - ep.x0) / 0.25, k.v_cart,
            (c.target_x - ep.x0) / 0.25, c.target_x_vel,
            (e - c.e_top) / c.e_top, min(k.t / 2.0, 1.0)], dtype=np.float64)

    def _observe(self, first: bool = False, want_label: bool = True):
        ep = self._ep
        base = self._base_obs()
        if first:
            ep.obs_hist = [base.copy() for _ in range(self.history_k)]
            ep.act_hist = [0.0] * self.history_k
        parts = [base] + ep.obs_hist[: self.history_k]
        obs = np.concatenate(parts + [np.asarray(ep.act_hist[: self.history_k], dtype=np.float64)])
        ep.last_obs_base = base
        label = self._expert_peek() if want_label else (0.0, 0.0)
        return obs.astype(np.float32), label

    def _push_history(self, a: float) -> None:
        ep = self._ep
        ep.obs_hist.insert(0, ep.last_obs_base.copy())
        ep.obs_hist = ep.obs_hist[: self.history_k]
        ep.act_hist.insert(0, float(a))
        ep.act_hist = ep.act_hist[: self.history_k]

    def _potential(self) -> float:
        ep = self._ep
        c = ep.cascade
        k = ep.tick
        phi_sw = self._g1.wrap_pi(k.theta - ep.hanging)
        e = 0.5 * c.i_pivot * k.thetadot ** 2 + c.mgr * (1.0 - math.cos(phi_sw))
        return -self.reward_cfg.w_energy * abs(e - c.e_top) / c.e_top

    def _act(self, u_cmd: Optional[float]) -> None:
        """Act on the sensed tick. ``u_cmd`` None -> use the cascade's own output."""
        import mujoco
        ep = self._ep
        g1 = self._g1
        k = ep.tick
        c = ep.cascade
        dt = g1.CONTROL_DT
        pre_x, pre_v = c.target_x, c.target_x_vel
        out = c.step(t=k.t, theta=k.theta, thetadot=k.thetadot, x_cart=k.x_cart, v_cart=k.v_cart)
        if u_cmd is not None and out.phase == "swingup" and not out.switched:
            u = float(u_cmd)   # |u| <= action_scale (action in [-1, 1])
            if self.action_scale > self.a_max and k.t >= float(self.params["swingup"]["kick_duration_s"]):
                # the extra range above a_max exists only for the seed kick; after it the law's own
                # clip +-a_max applies (the expert never exceeds it, so labels are unchanged)
                u = float(np.clip(u, -self.a_max, self.a_max))
            u = call_hook(ep.noise, "perturb_command", u, k.t, u)
            v = pre_v + u * dt            # same arithmetic as the law's swing-up branch
            x = pre_x + v * dt
            c.target_x_vel, c.target_x = v, x
            out = dataclasses.replace(out, target_x=float(x), target_x_vel=float(v),
                                      target_x_accel=float(u))
        ep.u_exec = float(out.target_x_accel)
        state = k.state
        state.target_x = out.target_x
        state.target_x_vel = out.target_x_vel
        state.target_x_accel = out.target_x_accel
        if ep.pred is not None:
            ep.pred.record_accel(k.t, out.target_x_accel)
        phase = out.phase
        phi_up_true = g1.wrap_pi(k.theta_true - ep.inverted)
        if out.switched:
            ep.switch_step = ep.step_i
            s_true = k.thd_true + ep.omega * phi_up_true
            ep.switch_state = {
                "t_s": k.t, "phi_from_inverted_rad": phi_up_true,
                "thetadot_radps": k.thd_true, "unstable_mode_s": s_true,
                "seen_phi_from_inverted_rad": out.phi_up, "seen_unstable_mode_s": out.s,
                "cart_x_dev_m": float(ep.data.site_xpos[ep.site_id][0]) - ep.x0,
                "target_x_vel_mps": out.target_x_vel}
        # proximity ratios (diagnostic + reward)
        v_vec = np.asarray(state.ee_lin_vel, dtype=np.float64)
        qd = np.asarray(state.qd, dtype=np.float64)
        ep.prox = max(ep.prox, float(np.max(np.abs(qd))) / 3.0,
                      float(np.linalg.norm(v_vec)) / float(self._limits.max_tcp_speed_mps),
                      abs(float(state.ee_pos[0]) - ep.x0) / 0.25)
        if ep.rguard is not None:
            rg = ep.rguard.check(state, t=k.t, target_x=out.target_x, target_x_vel=out.target_x_vel,
                                 orientation_error_rad=float(np.linalg.norm(
                                     g1.orientation_error_vec_wxyz(ep.state0.ee_quat, state.ee_quat))))
            if rg is not None:
                ep.guard = {"reason": rg, "t_s": k.t, "phase": phase}
                ep.done, ep.reason = True, "guard"
                return
        if ep.dist is not None:
            self._disturb_sync_delay()
        tau, diag = ep.adapter.step(state=state)
        if ep.dist is not None and "tau_controller" in diag:
            ep.last_tau_ctrl = np.asarray(diag["tau_controller"], dtype=np.float64).reshape(6).copy()
        if not bool(diag.get("safety_ok", True)):
            ep.guard = {"reason": str(diag.get("safety_reason", "")), "t_s": k.t, "phase": phase}
            ep.done, ep.reason = True, "guard"
            return
        ep.prox = max(ep.prox, float(diag.get("orientation_error_norm", 0.0)) / 0.25)
        tau_arr = np.asarray(tau, dtype=np.float64).reshape(6)
        tau_arr = np.asarray(call_hook(ep.noise, "perturb_torque", tau_arr, k.t, tau_arr),
                             dtype=np.float64).reshape(6)
        if ep.nrt is not None:
            tau_arr = ep.nrt.plant_torque(tau_arr, diag["tau_controller"])
            ep.late_left = ep.nrt.late_check()
        ep.data.ctrl[:6] = tau_arr
        mujoco.mj_step(ep.model, ep.data)
        ep.step_i += 1
        if ep.tip_id >= 0:
            ep.min_tip_z = min(ep.min_tip_z, float(ep.data.site_xpos[ep.tip_id][2]))
        if ep.fk_model is not None and (ep.step_i - 1) % _FK_EVERY == 0:
            ps = ep.fk_model.point_set(ep.data.qpos[:6], float(ep.data.qpos[ep.pq]))
            if "pendulum_tip" in ps.names:
                z = float(np.asarray(ps.positions)[ps.names.index("pendulum_tip"), 2])
                ep.fk_tip_min = min(ep.fk_tip_min, z)
                if z < float(self._min_tip_z):
                    ep.guard = {"reason": f"tip_floor: {z:.4f} < {self._min_tip_z}",
                                "t_s": k.t, "phase": phase}
                    ep.done, ep.reason = True, "guard"
                    return
        if phase == "lqr":
            ep.hold_steps += 1
            phi_now = g1.wrap_pi(float(ep.data.qpos[ep.pq]) - ep.inverted)
            ep.max_phi_after = max(ep.max_phi_after, abs(phi_now))
            if abs(phi_now) < self.reward_cfg.upright_phi_rad:
                ep.upright_steps += 1
            if ep.hold_steps >= ep.hold_target:
                ep.done, ep.reason = True, "hold_complete"
                return
            if self.abort_on_fall and ep.max_phi_after > max(
                    self.hold_tol_rad, abs(ep.switch_state["phi_from_inverted_rad"])) + 1e-9:
                # `bounded` can no longer hold, so the outcome is already "not held"
                ep.fell_t = k.t
                ep.done, ep.reason = True, "fell"
                return
        if ep.step_i >= ep.n_steps:
            ep.done, ep.reason = True, "timeout"

    # ------------------------------------------------------------------ step
    def step(self, action):
        ep = self._ep
        if ep is None or ep.done:
            raise RuntimeError("step() on a finished episode: call reset()")
        rc = self.reward_cfg
        a = float(np.clip(np.asarray(action, dtype=np.float64).reshape(-1)[0], -1.0, 1.0))
        u_cmd = None if self.law_mode == "harness" else a * self.action_scale
        reward = -rc.w_rate * (a - ep.prev_a) ** 2
        ep.act_rate_sq += (a - ep.prev_a) ** 2
        ep.act_abs += abs(a)
        ep.n_act += 1
        ep.prev_a = a
        ep.prox = 0.0
        self._push_history(a)
        prev_pot = ep.prev_phi_potential
        for k in range(self.decimation):
            if k > 0:
                self._sense()
                if ep.done:
                    break
            self._act(u_cmd if self.law_mode != "harness" else None)
            if ep.done or ep.cascade.phase == "lqr":
                break
        if ep.cascade.phase == "lqr" and not ep.done:
            # hand-off fired: the LQR holds; fast-forward the hold window (policy has no say)
            while not ep.done:
                self._sense()
                if ep.done:
                    break
                self._act(None)
        guard_pen = rc.w_guard * max(0.0, (ep.prox - 0.7) / 0.3) ** 2
        reward -= guard_pen
        terminated = truncated = False
        info: dict = {}
        if not ep.done:
            self._sense()   # next decision tick (a late-cycle run-out may finish the episode here)
        if ep.done:
            reward += self._terminal_reward()
            terminated = ep.reason != "timeout" or ep.switch_step is not None
            truncated = ep.reason == "timeout" and ep.switch_step is None
            info = self._final_info()
            if truncated:
                info["TimeLimit.truncated"] = True
                # a timeout is a TRUNCATION: a bootstrapping learner (SB3 PPO reads terminal_observation) needs the
                # real last observation, not zeros. It is the last SENSED tick (<= 1 control tick before the end),
                # built without the expert-label deepcopy. The off-policy trainer treats timeout as terminal via
                # `done` and never reads this obs.
                obs, _ = self._observe(want_label=False)
                if rc.terminal_shaping:
                    reward += rc.gamma * self._potential() - prev_pot
            else:
                obs = np.zeros(self.obs_dim, np.float32)
                if rc.terminal_shaping:
                    reward += -prev_pot    # Phi(terminal) = 0
            label = (0.0, 0.0)
            self._release_model()
        else:
            obs, label = self._observe()
            pot = self._potential()
            reward += rc.gamma * pot - prev_pot
            ep.prev_phi_potential = pot
        ep.ep_return += reward
        info.update(self._info(label))
        self.last_info = info
        return obs, float(reward), bool(terminated), bool(truncated), info

    # ------------------------------------------------------------------ outcomes
    def _held(self) -> dict:
        ep = self._ep
        g1 = self._g1
        switched = ep.switch_step is not None
        entry = abs(ep.switch_state["phi_from_inverted_rad"]) if switched else 0.0
        final_abs_phi = abs(g1.wrap_pi(float(ep.data.qpos[ep.pq]) - ep.inverted))
        bounded = ep.max_phi_after <= max(self.hold_tol_rad, entry) + 1e-9
        converged = final_abs_phi <= self.hold_tol_rad
        held = bool(switched and ep.guard is None and ep.hold_steps >= ep.hold_target
                    and bounded and converged)
        return {"switched": switched, "held": held, "bounded": bool(bounded),
                "converged": bool(converged), "final_abs_phi_rad": final_abs_phi}

    def _terminal_reward(self) -> float:
        ep = self._ep
        rc = self.reward_cfg
        r = 0.0
        h = self._held()
        if ep.guard is not None:
            return -rc.guard
        if h["switched"]:
            s = abs(ep.switch_state["unstable_mode_s"])
            s_sw = float(ep.cascade.s_switch)
            r += rc.w_switch * (1.0 - min(s, 2.0 * s_sw) / (2.0 * s_sw))
            if self.hold_s > 0.0:
                r += rc.w_hold * (ep.upright_steps / max(ep.hold_target, 1))
                if h["held"]:
                    r += rc.success
        else:
            r -= rc.timeout
        return r

    def _final_info(self) -> dict:
        ep = self._ep
        h = self._held()
        success_online = bool(h["held"]) and self.hold_s > 0.0
        info = {
            "outcome": ("guard" if ep.guard is not None else
                        ("success" if success_online else
                         ("handoff" if (h["switched"] and self.hold_s <= 0.0) else
                          ("hold_failed" if h["switched"] else "timeout")))),
            "episode_done": True, "guard": ep.guard, "switch": ep.switch_state,
            "success_online": success_online, "flip_and_hold": success_online,
            "hold_info": h, "hold_steps": ep.hold_steps,
            "max_abs_phi_after_switch_rad": ep.max_phi_after,
            "upright_fraction": ep.upright_steps / max(ep.hold_target, 1),
            "min_tip_z_m": None if ep.min_tip_z == float("inf") else ep.min_tip_z,
            "fk_tip_min_z_m": None if ep.fk_tip_min == float("inf") else ep.fk_tip_min,
            "t_end_s": ep.step_i * self._g1.CONTROL_DT,
            "world": dict(ep.world), "seed": ep.seed,
            "action_rate_rms": math.sqrt(ep.act_rate_sq / max(ep.n_act, 1)),
            "action_abs_mean": ep.act_abs / max(ep.n_act, 1), "n_policy_steps": ep.n_act,
            "rate_guard": None if ep.rguard is None else ep.rguard.summary(),
        }
        if ep.nrt is not None:
            info["noise"] = ep.nrt.summary()
        if ep.dist is not None:
            info["disturbance"] = ep.dist.summary()
        if ep.series is not None:
            info["official"] = self.official_score()
        return info

    def official_score(self) -> dict:
        """The gain search's ``run_world`` scoring rules, applied to the recorded series: harness
        flip-and-hold AND no rate-guard trip on the post-hoc ``CartesianMoveMonitor`` replay AND no
        tip-floor trip. Needs ``record_series=True`` and ``online_rate_guard=False`` to be exactly
        the search's definition (an online trip would end the series early)."""
        ep = self._ep
        gs = self._gs
        if ep.series is None:
            raise RuntimeError("official_score needs record_series=True")
        series = {k: np.asarray(v) for k, v in ep.series.items()}
        rep = gs.replay_rate_guards(series, self._limits)
        fc = gs.floor_clearance(series, self._pend_section)
        tip_trip = None
        if fc["min_fk_tip_z_m"] is not None and self._min_tip_z is not None \
                and fc["min_fk_tip_z_m"] < self._min_tip_z:
            tip_trip = f"tip_floor: {fc['min_fk_tip_z_m']:.4f} < {self._min_tip_z}"
        h = self._held()
        harness_ok = bool(h["held"]) and ep.guard is None
        return {"success": bool(harness_ok and rep["trip"] is None and tip_trip is None),
                "flip_and_hold": harness_ok, "rate_trip": rep["trip"], "tip_trip": tip_trip,
                "peaks": rep["peaks"], "min_fk_tip_z_m": fc["min_fk_tip_z_m"],
                "min_body_floor_clearance_m": fc["min_body_floor_clearance_m"]}

    def _priv_obs(self) -> np.ndarray:
        """True-state features for the asymmetric critic (layout above). Pure read: no RNG."""
        ep = self._ep
        k = ep.tick
        c = ep.cascade
        g1 = self._g1
        phi_sw = g1.wrap_pi(k.theta_true - ep.hanging)
        phi_up = g1.wrap_pi(k.theta_true - ep.inverted)
        e = 0.5 * c.i_pivot * k.thd_true ** 2 + c.mgr * (1.0 - math.cos(phi_sw))
        ne = ep.noise_ep
        wg = 1.0 if ne is None else float(np.mean(np.asarray(ne.wrist_gain, dtype=np.float64).reshape(-1)[3:6]))
        return np.array([
            math.sin(phi_sw), math.cos(phi_sw), k.thd_true / 10.0,
            (ep.true_cart[0] - ep.x0) / 0.25, ep.true_cart[1],
            (c.e_top - e) / c.e_top, (k.thd_true + ep.omega * phi_up) / 2.0,
            float(ep.world.get("delay", 0)) / 5.0,
            0.0 if ne is None else float(ne.stale_fraction), wg,
            float(ep.world["fs"]), (float(ep.world["rod_scale"]) - 1.0) / 0.05,
            min(k.t / 5.0, 1.0)], dtype=np.float32)

    def _info(self, label) -> dict:
        ep = self._ep
        k = ep.tick
        d = self._info_core(label)
        if ep.dist is not None:
            d["disturbance"] = ep.dist.summary()
        if self.privileged_obs:
            d["priv_obs"] = self._priv_obs()
        return d

    def _info_core(self, label) -> dict:
        ep = self._ep
        k = ep.tick
        return {
            "expert_action": float(label[1]), "expert_accel_mps2": float(label[0]),
            "t_s": float(k.t), "phase": ep.cascade.phase,
            "truth": {"theta": k.theta_true, "thetadot": k.thd_true},   # DIAGNOSTIC ONLY
            "world": dict(ep.world), "seed": ep.seed, "prox": float(ep.prox),
            "u_exec_mps2": float(ep.u_exec),
        }
