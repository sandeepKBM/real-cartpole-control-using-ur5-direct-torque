"""Mission orchestrator node for the cartpole flip-and-hold mission.

A NORMAL rclpy node (~10-50 Hz) with NO robot I/O and NO controller_core compute.
It sequences the mission and exposes the operator interface:

  * hosts the ``FlipAndHold`` action server;
  * subscribes to ``/cartpole/flip_hold_state`` and ``/cartpole/guard_status``
    (published by the RT node) and OBSERVES them to advance/abort its state
    machine -- it never commands the sub-ms pump->catch source switch, and it
    never gates a guard trip (the in-process EStopLatch is authoritative);
  * is a service CLIENT of the RT node's ``EStop`` / ``SetControlMode`` /
    ``ArmMotionOptIn`` / ``Home`` servers, robust to those servers being absent
    (bounded ``wait_for_service`` -> clean failure, never a hang).

The transition logic lives in :mod:`real_cartpole_mission.state_machine`, a
ROS-free module unit-tested without a spin. This file is the ROS glue only.

Never calls directTorque, never touches RTDE, never imports controller_core.
"""

from __future__ import annotations

import json
import threading
import time

import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

from real_cartpole_msgs.action import FlipAndHold
from real_cartpole_msgs.msg import FlipHoldState, GuardStatus
from real_cartpole_msgs.srv import ArmMotionOptIn, EStop, Home, SetControlMode

from real_cartpole_mission.state_machine import (
    MissionEvent,
    MissionState,
    MissionStateMachine,
)

# Topics published by the RT node (observe-only for this node).
FLIP_HOLD_STATE_TOPIC = "/cartpole/flip_hold_state"
GUARD_STATUS_TOPIC = "/cartpole/guard_status"

# Service names the RT node will implement in a later phase.
ESTOP_SRV = "/cartpole/estop"
SET_CONTROL_MODE_SRV = "/cartpole/set_control_mode"
ARM_MOTION_OPT_IN_SRV = "/cartpole/arm_motion_opt_in"
HOME_SRV = "/cartpole/home"

FLIP_HOLD_ACTION = "/cartpole/flip_and_hold"


class MissionOrchestratorNode(Node):
    """Coordination node: state machine + FlipAndHold action + operator services."""

    def __init__(self) -> None:
        super().__init__("mission_orchestrator_node")

        # ---- parameters (all overridable at launch; safe defaults) ----
        self.declare_parameter("loop_rate_hz", 20.0)
        self.declare_parameter("service_timeout_s", 2.0)
        self.declare_parameter("settle_s", 1.0)
        self.declare_parameter("operator_ack", "mission_orchestrator")
        # If true, a required-service being absent aborts the goal instead of
        # proceeding in a dry-run "assume-ok" fashion. Default false so the node
        # is usable / demonstrable before the RT-side servers exist.
        self.declare_parameter("require_rt_services", False)

        self._loop_rate_hz = float(self.get_parameter("loop_rate_hz").value)
        self._service_timeout_s = float(self.get_parameter("service_timeout_s").value)
        self._settle_s = float(self.get_parameter("settle_s").value)
        self._operator_ack = str(self.get_parameter("operator_ack").value)
        self._require_rt_services = bool(
            self.get_parameter("require_rt_services").value
        )

        # ReentrantCallbackGroup so the action execute callback can make blocking
        # service calls while subscriptions keep delivering telemetry (needs a
        # MultiThreadedExecutor, wired in main()).
        self._cb_group = ReentrantCallbackGroup()

        # ---- latest observed telemetry (written by subscription callbacks) ----
        self._lock = threading.Lock()
        self._last_fh: FlipHoldState | None = None
        self._last_guard: GuardStatus | None = None

        # ---- subscriptions (observe-only) ----
        self._fh_sub = self.create_subscription(
            FlipHoldState,
            FLIP_HOLD_STATE_TOPIC,
            self._on_flip_hold_state,
            10,
            callback_group=self._cb_group,
        )
        self._guard_sub = self.create_subscription(
            GuardStatus,
            GUARD_STATUS_TOPIC,
            self._on_guard_status,
            10,
            callback_group=self._cb_group,
        )

        # ---- service clients (the RT node hosts the servers) ----
        self._estop_cli = self.create_client(
            EStop, ESTOP_SRV, callback_group=self._cb_group
        )
        self._set_mode_cli = self.create_client(
            SetControlMode, SET_CONTROL_MODE_SRV, callback_group=self._cb_group
        )
        self._arm_cli = self.create_client(
            ArmMotionOptIn, ARM_MOTION_OPT_IN_SRV, callback_group=self._cb_group
        )
        self._home_cli = self.create_client(
            Home, HOME_SRV, callback_group=self._cb_group
        )

        # ---- FlipAndHold action server ----
        self._machine = MissionStateMachine()
        self._goal_lock = threading.Lock()
        self._action_server = ActionServer(
            self,
            FlipAndHold,
            FLIP_HOLD_ACTION,
            execute_callback=self._execute_flip_and_hold,
            goal_callback=self._on_goal_request,
            cancel_callback=self._on_cancel_request,
            callback_group=self._cb_group,
        )

        self.get_logger().info(
            "mission_orchestrator_node up: action '%s', clients [%s, %s, %s, %s], "
            "subs [%s, %s]"
            % (
                FLIP_HOLD_ACTION,
                ESTOP_SRV,
                SET_CONTROL_MODE_SRV,
                ARM_MOTION_OPT_IN_SRV,
                HOME_SRV,
                FLIP_HOLD_STATE_TOPIC,
                GUARD_STATUS_TOPIC,
            )
        )

    # ------------------------------------------------------------------ subs
    def _on_flip_hold_state(self, msg: FlipHoldState) -> None:
        with self._lock:
            self._last_fh = msg

    def _on_guard_status(self, msg: GuardStatus) -> None:
        with self._lock:
            self._last_guard = msg

    def _snapshot(self) -> tuple[FlipHoldState | None, GuardStatus | None]:
        with self._lock:
            return self._last_fh, self._last_guard

    # -------------------------------------------------------------- services
    def _call_service_sync(self, client, request, timeout_s: float | None = None):
        """Blocking service call, safe inside a MultiThreadedExecutor thread.

        Returns the response, or ``None`` if the server is absent / the call
        times out. Never hangs: bounded ``wait_for_service`` + bounded wait on
        the future (other executor threads service the future while we poll).
        """
        timeout_s = self._service_timeout_s if timeout_s is None else timeout_s
        if not client.wait_for_service(timeout_sec=timeout_s):
            self.get_logger().warning(
                "service %s unavailable after %.2fs" % (client.srv_name, timeout_s)
            )
            return None
        future = client.call_async(request)
        deadline = time.monotonic() + timeout_s
        while rclpy.ok() and not future.done():
            if time.monotonic() > deadline:
                self.get_logger().warning(
                    "service %s call timed out after %.2fs"
                    % (client.srv_name, timeout_s)
                )
                return None
            time.sleep(0.005)
        return future.result()

    def request_estop(self, clear: bool = False) -> EStop.Response | None:
        req = EStop.Request()
        req.clear = clear
        req.operator_ack = self._operator_ack if clear else ""
        return self._call_service_sync(self._estop_cli, req)

    def request_home(self, motion_opt_in: bool) -> Home.Response | None:
        req = Home.Request()
        # all-zeros q_target => RT node uses its configured ARM_Q0
        req.q_target = [0.0] * 6
        req.motion_opt_in = motion_opt_in
        return self._call_service_sync(self._home_cli, req)

    def request_arm(self, opt_in: bool) -> ArmMotionOptIn.Response | None:
        req = ArmMotionOptIn.Request()
        req.opt_in = opt_in
        req.operator_ack = self._operator_ack if opt_in else ""
        return self._call_service_sync(self._arm_cli, req)

    def request_set_mode(
        self, mode: str, motion_opt_in: bool
    ) -> SetControlMode.Response | None:
        req = SetControlMode.Request()
        req.mode = mode
        req.motion_opt_in = motion_opt_in
        return self._call_service_sync(self._set_mode_cli, req)

    # ---------------------------------------------------------------- action
    def _on_goal_request(self, goal_request) -> GoalResponse:
        # Single-flight: reject a new goal while one is active.
        if self._goal_lock.locked():
            self.get_logger().warning("rejecting FlipAndHold goal: one already active")
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def _on_cancel_request(self, goal_handle) -> CancelResponse:
        self.get_logger().info("FlipAndHold cancel requested")
        return CancelResponse.ACCEPT

    def _build_event_from_telemetry(
        self,
        fh: FlipHoldState | None,
        guard: GuardStatus | None,
        hold_s: float,
        **overrides,
    ) -> MissionEvent:
        ev = MissionEvent()
        if guard is not None:
            ev.guard_ok = bool(guard.ok)
            ev.estop = bool(guard.estop_latched)
        if fh is not None:
            ev.fh_phase = str(fh.phase) if fh.phase else None
            ev.switched = bool(fh.switched)
            ev.hold_satisfied = bool(fh.hold_elapsed_s >= hold_s) and hold_s >= 0.0
        for key, value in overrides.items():
            setattr(ev, key, value)
        return ev

    def _publish_feedback(self, goal_handle, fh: FlipHoldState | None, elapsed_s: float) -> None:
        fb = FlipAndHold.Feedback()
        state = self._machine.state
        # Map machine state -> the action's coarse phase vocabulary.
        if state in (MissionState.HOLD, MissionState.SETTLE, MissionState.PARK):
            fb.phase = "hold"
        elif state is MissionState.CATCH:
            fb.phase = "catch"
        else:
            fb.phase = "pump"
        if fh is not None:
            fb.phi_up = float(fh.phi_up)
            fb.thetadot = float(fh.thetadot)
            fb.v_des = float(fh.v_des)
            fb.switched = bool(fh.switched)
        fb.elapsed_s = float(elapsed_s)
        goal_handle.publish_feedback(fb)

    def _make_result(
        self,
        *,
        held: bool,
        switched: bool,
        guard_fired: bool,
        guard_reason: str,
        final_abs_phi_rad: float,
        summary: dict,
    ) -> FlipAndHold.Result:
        result = FlipAndHold.Result()
        result.held = held
        result.switched = switched
        result.guard_fired = guard_fired
        result.guard_reason = guard_reason
        result.final_abs_phi_rad = float(final_abs_phi_rad)
        result.summary_json = json.dumps(summary)
        return result

    def _execute_flip_and_hold(self, goal_handle):
        """Run one flip-and-hold mission. Runs in an executor thread."""
        with self._goal_lock:
            goal = goal_handle.request
            self.get_logger().info(
                "FlipAndHold goal: pose='%s' duration=%.1fs hold=%.1fs "
                "motion_opt_in=%s gains='%s'"
                % (
                    goal.start_pose_id,
                    goal.duration_s,
                    goal.hold_s,
                    goal.motion_opt_in,
                    goal.gains_id,
                )
            )
            self._machine.reset()

            switched_seen = False
            final_abs_phi = float("nan")

            def finalize(**kwargs):
                summary = {
                    "final_state": self._machine.state.value,
                    "history": [
                        (a.value, b.value) for a, b in self._machine.history
                    ],
                    "goal": {
                        "start_pose_id": goal.start_pose_id,
                        "duration_s": goal.duration_s,
                        "hold_s": goal.hold_s,
                        "gains_id": goal.gains_id,
                        "motion_opt_in": goal.motion_opt_in,
                    },
                }
                summary.update(kwargs.pop("summary_extra", {}))
                return self._make_result(summary=summary, **kwargs)

            # --- 1. Home (position lane, not torque) -------------------------
            home_resp = self.request_home(motion_opt_in=goal.motion_opt_in)
            if home_resp is None:
                if self._require_rt_services:
                    goal_handle.abort()
                    return finalize(
                        held=False,
                        switched=False,
                        guard_fired=False,
                        guard_reason="home service unavailable",
                        final_abs_phi_rad=final_abs_phi,
                    )
                self.get_logger().warning(
                    "Home service absent -> proceeding (require_rt_services=false)"
                )
            elif not home_resp.accepted:
                goal_handle.abort()
                return finalize(
                    held=False,
                    switched=False,
                    guard_fired=False,
                    guard_reason="home rejected: %s" % home_resp.reason,
                    final_abs_phi_rad=final_abs_phi,
                )
            self._machine.step(MissionEvent(home_done=True))

            # --- 2. Arm motion, then set flip_hold mode ----------------------
            arm_resp = self.request_arm(opt_in=goal.motion_opt_in)
            if arm_resp is None and self._require_rt_services:
                goal_handle.abort()
                return finalize(
                    held=False,
                    switched=False,
                    guard_fired=False,
                    guard_reason="arm service unavailable",
                    final_abs_phi_rad=final_abs_phi,
                )
            if arm_resp is not None and goal.motion_opt_in and not arm_resp.armed:
                goal_handle.abort()
                return finalize(
                    held=False,
                    switched=False,
                    guard_fired=False,
                    guard_reason="arming refused: %s" % arm_resp.message,
                    final_abs_phi_rad=final_abs_phi,
                )

            mode_resp = self.request_set_mode(
                "flip_hold", motion_opt_in=goal.motion_opt_in
            )
            if mode_resp is None and self._require_rt_services:
                goal_handle.abort()
                return finalize(
                    held=False,
                    switched=False,
                    guard_fired=False,
                    guard_reason="set_control_mode service unavailable",
                    final_abs_phi_rad=final_abs_phi,
                )
            if mode_resp is not None and not mode_resp.accepted:
                goal_handle.abort()
                return finalize(
                    held=False,
                    switched=False,
                    guard_fired=False,
                    guard_reason="mode change rejected: %s" % mode_resp.reason,
                    final_abs_phi_rad=final_abs_phi,
                )
            self._machine.step(MissionEvent(armed_mode_ready=True))  # -> HOLD_START

            # --- 3. Advance the machine as telemetry arrives -----------------
            budget_s = float(goal.duration_s) + float(goal.hold_s)
            period = 1.0 / self._loop_rate_hz if self._loop_rate_hz > 0 else 0.05
            start = time.monotonic()

            while rclpy.ok():
                elapsed = time.monotonic() - start

                if goal_handle.is_cancel_requested:
                    goal_handle.canceled()
                    return finalize(
                        held=False,
                        switched=switched_seen,
                        guard_fired=False,
                        guard_reason="canceled by operator",
                        final_abs_phi_rad=final_abs_phi,
                    )

                fh, guard = self._snapshot()
                if fh is not None:
                    final_abs_phi = abs(float(fh.phi_up))
                    if fh.switched:
                        switched_seen = True

                event = self._build_event_from_telemetry(fh, guard, goal.hold_s)
                self._machine.step(event)
                self._publish_feedback(goal_handle, fh, elapsed)

                # Terminal / abort states.
                if self._machine.estopped:
                    goal_handle.abort()
                    reason = "estop latched"
                    if guard is not None and guard.reason:
                        reason = "estop: %s" % guard.reason
                    return finalize(
                        held=False,
                        switched=switched_seen,
                        guard_fired=True,
                        guard_reason=reason,
                        final_abs_phi_rad=final_abs_phi,
                    )

                if self._machine.faulted:
                    goal_handle.abort()
                    reason = "guard not ok"
                    monitor = ""
                    if guard is not None:
                        reason = guard.reason or reason
                        monitor = guard.monitor
                    return finalize(
                        held=False,
                        switched=switched_seen,
                        guard_fired=True,
                        guard_reason=reason,
                        final_abs_phi_rad=final_abs_phi,
                        summary_extra={"monitor": monitor},
                    )

                # Reaching SETTLE means HOLD was satisfied for goal.hold_s -> success.
                if self._machine.state in (MissionState.SETTLE, MissionState.PARK):
                    # Sequence the tail (SETTLE -> PARK) for a clean terminal state.
                    self._machine.step(MissionEvent(settle_done=True))  # -> PARK
                    goal_handle.succeed()
                    return finalize(
                        held=True,
                        switched=switched_seen,
                        guard_fired=False,
                        guard_reason="",
                        final_abs_phi_rad=final_abs_phi,
                    )

                if elapsed > budget_s:
                    goal_handle.abort()
                    return finalize(
                        held=False,
                        switched=switched_seen,
                        guard_fired=False,
                        guard_reason=(
                            "time budget %.1fs exceeded in state %s"
                            % (budget_s, self._machine.state.value)
                        ),
                        final_abs_phi_rad=final_abs_phi,
                    )

                time.sleep(period)

            # rclpy shutting down mid-goal.
            goal_handle.abort()
            return finalize(
                held=False,
                switched=switched_seen,
                guard_fired=False,
                guard_reason="node shutdown during goal",
                final_abs_phi_rad=final_abs_phi,
            )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MissionOrchestratorNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
