"""rt_control_node -- the single in-process real-time UR5e control node.

P0 (this file): RECEIVE-ONLY skeleton. It owns a StateSource (stub offline, RTDE on
the real arm), runs a dedicated-thread monotonic-deadline loop at control_rate_hz, and
publishes telemetry through the non-blocking sidecar. It NEVER commands the arm --
dry_run defaults True and there is no directTorque/servo call on this path yet. Later
phases add controller_core.compute (P1), directTorque hold (P2), transport (P3),
services/orchestration (P4), and the flip-hold cascade (P5/P6).

Design invariants (from the plan):
- The control loop is a dedicated OS thread, NOT an rclpy timer (executor jitter would
  eat the 2 ms budget at 500 Hz). rclpy spins separately.
- ROS never sits inside the per-cycle decision. Telemetry goes out via submit() (drop-
  oldest queue); commands/mode/estop come in as a double-buffered snapshot read at the
  top of a cycle (wired in P4). Safety authority is in-process (wired in P1/P2).
"""

from __future__ import annotations

import threading
import time

import numpy as np
import rclpy
from rclpy.node import Node

from real_cartpole_rt.state_source import make_state_source
from real_cartpole_rt.telemetry_sidecar import TelemetrySidecar


class RtControlNode(Node):
    def __init__(self, **kwargs) -> None:
        super().__init__("rt_control_node", **kwargs)

        # -- parameters (only operational knobs; gains/guards live in YAML, not params) --
        self.declare_parameter("rtde_ip", "")            # empty => offline stub source
        self.declare_parameter("control_rate_hz", 500.0)
        self.declare_parameter("mode", "idle")           # idle|torque_hold|x_transport|flip_hold|position_servo
        self.declare_parameter("motion_opt_in", False)   # dry-run/receive-only default
        self.declare_parameter("dry_run", True)          # P0: always receive-only regardless
        self.declare_parameter("repo_root", "")          # locate controller_core/hardware
        self.declare_parameter("config_path", "")        # controller/safety YAML (used from P1)
        self.declare_parameter("telemetry_hz", 100.0)    # sidecar downsample target

        self._rtde_ip = str(self.get_parameter("rtde_ip").value)
        self._rate_hz = float(self.get_parameter("control_rate_hz").value)
        self._mode = str(self.get_parameter("mode").value)
        self._motion_opt_in = bool(self.get_parameter("motion_opt_in").value)
        self._dry_run = bool(self.get_parameter("dry_run").value)
        self._telemetry_hz = float(self.get_parameter("telemetry_hz").value)

        # locate controller_core/hardware (no-op if already importable / no root found)
        from real_cartpole_rt.repo_path import ensure_repo_on_path
        ensure_repo_on_path(str(self.get_parameter("repo_root").value) or None)

        # -- P1 compute path: build the controller_core adapter if a config is given --
        # (gated: only computes when mode != idle; still NEVER commands the arm here)
        self._config_path = str(self.get_parameter("config_path").value)
        self._adapter = None
        if self._config_path:
            try:
                from real_cartpole_rt.controller_adapter import ControllerAdapter
                self._adapter = ControllerAdapter(self._config_path)
                self.get_logger().info(f"controller adapter built from {self._config_path}")
            except Exception as exc:
                self.get_logger().error(
                    f"controller adapter build failed ({exc}); staying receive-only"
                )
                self._adapter = None

        # -- double-buffered inbound command snapshot (services fill this in P4) --
        self._cmd_lock = threading.Lock()
        self._cmd = {"estop_request": False, "mode": self._mode, "motion_opt_in": self._motion_opt_in}

        # -- state source + telemetry sidecar --
        self._source = make_state_source(self._rtde_ip or None, self._rate_hz, dry_run=self._dry_run)
        self._telemetry = TelemetrySidecar(self)

        # -- loop bookkeeping (exposed for tests / P0 timing validation) --
        self.cycles_completed = 0
        self.max_cycle_ms = 0.0
        self.telemetry_published = 0
        self._estop_latched = False

        self._stop = threading.Event()
        self._loop_thread = threading.Thread(target=self._control_loop, name="rt_control_loop", daemon=True)
        self._loop_thread.start()

        src = "RTDE(" + self._rtde_ip + ")" if self._rtde_ip else "stub(offline)"
        self.get_logger().info(
            f"rt_control_node up: source={src} rate={self._rate_hz:.0f}Hz mode={self._mode} "
            f"motion_opt_in={self._motion_opt_in} dry_run={self._dry_run} (RECEIVE-ONLY)"
        )

    # -- command snapshot API (services in P4 call request_*/set_command) --
    def request_estop(self) -> None:
        with self._cmd_lock:
            self._cmd["estop_request"] = True

    def _snapshot_command(self) -> dict:
        with self._cmd_lock:
            return dict(self._cmd)

    # -- the dedicated-thread control loop --
    def _control_loop(self) -> None:
        period_ns = int(1e9 / max(self._rate_hz, 1.0))
        telem_every = max(1, int(round(self._rate_hz / max(self._telemetry_hz, 1.0))))
        next_deadline = time.perf_counter_ns()
        prev_ns = next_deadline
        while not self._stop.is_set():
            cycle_start = time.perf_counter_ns()
            cmd = self._snapshot_command()
            if cmd.get("estop_request"):
                self._estop_latched = True  # one-way; real EStopLatch wired in P2

            # --- receive-only cycle: read state, never command ---
            try:
                state = self._source.read()
            except Exception as exc:  # a read fault is a guard event; report, keep telemetry alive
                self._publish_guard(ok=False, monitor="stale", reason=f"state read failed: {exc}")
                state = None

            if state is not None:
                dt_s = (cycle_start - prev_ns) / 1e9
                state["dt_s"] = dt_s
                out_dict = None
                guard_payload = {
                    "ok": not self._estop_latched, "estop_latched": self._estop_latched,
                    "monitor": "" if not self._estop_latched else "estop",
                    "reason": "" if not self._estop_latched else "estop_requested",
                    "detail": [self.max_cycle_ms, dt_s * 1e3],
                }
                # P1: run the controller_core compute + safety EVERY cycle (real timing),
                # but NEVER command the arm here (directTorque write is P2, motion-gated).
                if self._adapter is not None and self._mode != "idle":
                    rc = {
                        "time": cycle_start / 1e9,
                        "q": state["q"], "qd": state["qd"],
                        "ee_pos": state["ee_pos"], "ee_quat": state["ee_quat"],
                        "ee_lin_vel": state["ee_lin_vel"], "ee_ang_vel": state["ee_ang_vel"],
                        "jacobian": state["jacobian"],
                        "target_x": float(np.asarray(state["ee_pos"], dtype=np.float64)[0]),
                    }
                    try:
                        _tau, out_dict, gd = self._adapter.compute(rc, dt_s)
                        if not gd["ok"]:
                            self._estop_latched = True
                        guard_payload = {
                            "ok": bool(gd["ok"]) and not self._estop_latched,
                            "estop_latched": self._estop_latched,
                            "monitor": gd["monitor"], "reason": gd["reason"],
                            "detail": [self.max_cycle_ms, dt_s * 1e3],
                        }
                    except Exception as exc:  # a compute fault is a guard event
                        self._estop_latched = True
                        guard_payload = {"ok": False, "estop_latched": True,
                                         "monitor": "compute", "reason": str(exc), "detail": []}
                if (self.cycles_completed % telem_every) == 0:
                    sample = {"state": state, "guard": guard_payload}
                    if out_dict is not None:
                        sample["control_output"] = out_dict
                    self._telemetry.submit(sample)
                    self.telemetry_published += 1
            prev_ns = cycle_start

            self.cycles_completed += 1
            cycle_ms = (time.perf_counter_ns() - cycle_start) / 1e6
            if cycle_ms > self.max_cycle_ms:
                self.max_cycle_ms = cycle_ms

            # monotonic-deadline sleep (skip missed deadlines rather than burst-catch-up)
            next_deadline += period_ns
            now = time.perf_counter_ns()
            if next_deadline <= now:
                next_deadline = now + period_ns
            else:
                time.sleep((next_deadline - now) / 1e9)

    def _publish_guard(self, *, ok: bool, monitor: str, reason: str) -> None:
        self._telemetry.submit({"guard": {"ok": ok, "estop_latched": self._estop_latched,
                                          "monitor": monitor, "reason": reason}})

    # -- lifecycle --
    def shutdown(self) -> None:
        self._stop.set()
        if self._loop_thread.is_alive():
            self._loop_thread.join(timeout=2.0)
        try:
            self._telemetry.stop()
        finally:
            try:
                self._source.close()
            except Exception:
                pass

    def destroy_node(self) -> bool:
        self.shutdown()
        return super().destroy_node()


def main(argv=None) -> None:
    rclpy.init(args=argv)
    node = RtControlNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
