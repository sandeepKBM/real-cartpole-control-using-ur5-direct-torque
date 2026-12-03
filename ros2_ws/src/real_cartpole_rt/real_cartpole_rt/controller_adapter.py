"""Thin adapter: build a controller_core controller + safety monitor from a YAML,
and turn a per-cycle state dict into (tau, output, guard). Mirrors the assembly the
archived controller_node used, but this runs IN-PROCESS in the RT loop (no topics on
the compute path). The gains/guards come from the YAML (single source of truth) --
this adapter adds no gains of its own.

P1 note: nothing here commands the arm. The RT node calls compute() for the tau +
diagnostics + guard, and (P1) publishes them without ever writing to the robot; the
directTorque write is added, gated on motion_opt_in, in P2.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from real_cartpole_rt.config_loader import load_yaml_config


class ControllerAdapter:
    def __init__(self, config_path: str) -> None:
        # imported here so the module is importable even before ensure_repo_on_path()
        from controller_core.x_axis_cartesian_impedance import (
            CartesianImpedanceConfig,
            XAxisCartesianImpedanceController,
        )
        from controller_core.safety import ImpedanceSafetyConfig, ImpedanceSafetyMonitor, guard_fields_from_section
        from controller_core.filters import TorqueCommandFilter

        y = load_yaml_config(config_path)
        ctrl_y = y.get("controller", {}) or {}
        # safety section lives under controller.safety in this repo's configs;
        # fall back to a top-level safety: block, then to class defaults.
        safe_y = (ctrl_y.get("safety") or y.get("safety") or {})

        self._cfg = CartesianImpedanceConfig.from_controller_yaml_section(ctrl_y)
        self._ctrl = XAxisCartesianImpedanceController(self._cfg)

        self._safe = ImpedanceSafetyMonitor(ImpedanceSafetyConfig(
            max_abs_y_drift_m=float(safe_y.get("max_abs_y_drift_m", 0.03)),
            max_abs_z_drift_m=float(safe_y.get("max_abs_z_drift_m", 0.03)),
            max_abs_orthogonal_drift_m=float(safe_y.get("max_abs_orthogonal_drift_m", 0.03)),
            max_orientation_error_rad=float(safe_y.get("max_orientation_error_rad", 0.25)),
            max_joint_velocity_radps=float(safe_y.get("max_joint_velocity_radps", 1.5)),
            emergency_stop_on_nan=bool(safe_y.get("emergency_stop_on_nan", True)),
            emergency_stop_on_joint_limit=bool(safe_y.get("emergency_stop_on_joint_limit", True)),
            **guard_fields_from_section(safe_y),
        ))

        # Torque command filter: use the per-joint rate limits if the config has them,
        # else an effectively-off rate limit + a mild lowpass (does not distort the path).
        from controller_core.x_axis_cartesian_impedance import JOINT_NAME_ORDER
        rate_dict = ctrl_y.get("torque_rate_limit_nm_per_sec", {}) or {}
        if rate_dict and all(n in rate_dict for n in JOINT_NAME_ORDER):
            rate = np.asarray([float(rate_dict[n]) for n in JOINT_NAME_ORDER], dtype=np.float64)
        else:
            rate = np.full(6, 1.0e6, dtype=np.float64)
        self._filt = TorqueCommandFilter(
            num_joints=6,
            lowpass_alpha=float(ctrl_y.get("torque_lowpass_alpha", 0.15)),
            rate_limit_nm_per_sec=rate,
        )
        self._initialized = False

    def reset(self, state: dict[str, Any]) -> None:
        self._ctrl.reset_from_state(state)
        ee = np.asarray(state["ee_pos"], dtype=np.float64).reshape(3)
        self._safe.set_initial_yz(float(ee[1]), float(ee[2]))
        self._filt.reset()
        self._initialized = True

    def compute(self, state: dict[str, Any], dt_s: float):
        """Return (tau[6], control_output_dict, guard_dict). Never commands the arm."""
        if not self._initialized:
            self.reset(state)
        out = self._ctrl.compute(state)
        tau = self._filt.apply(np.asarray(out.tau, dtype=np.float64), float(dt_s))
        guard = self._safe.check(
            state, x_error=float(out.x_error),
            orientation_error_norm=float(out.orientation_error_norm),
        )
        out_dict = {
            "mode": "torque",
            "tau": np.asarray(tau, dtype=np.float64).reshape(6),
            "x_error": float(out.x_error),
            "orientation_error_norm": float(out.orientation_error_norm),
            "jacobian_cond": float(out.jacobian_cond),
            "singular_scale": float(out.singular_scale),
            "saturated": bool(np.any(np.asarray(out.tau_saturated) > 0.5)),
        }
        guard_dict = {
            "ok": bool(guard.ok),
            "monitor": "" if guard.ok else "impedance",
            "reason": "" if guard.ok else str(guard.reason),
        }
        return np.asarray(tau, dtype=np.float64).reshape(6), out_dict, guard_dict
