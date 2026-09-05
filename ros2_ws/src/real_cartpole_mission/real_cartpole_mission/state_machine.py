"""Pure, ROS-free flip-and-hold mission state machine.

This module intentionally imports NOTHING from rclpy or real_cartpole_msgs so the
transition logic can be unit-tested with plain pytest, no ROS spin. The node in
``mission_orchestrator_node`` owns an instance of :class:`MissionStateMachine`,
maps incoming ``FlipHoldState`` / ``GuardStatus`` messages and service outcomes
into :class:`MissionEvent` objects, and calls :meth:`MissionStateMachine.step`.

Machine (per the approved Phase-4 plan):

    IDLE -> HOMED -> HOLD_START -> PUMP -> CATCH -> HOLD -> SETTLE -> PARK

plus two sink states reachable from any live state:

    FAULT   -- a guard reported not-ok (GuardStatus.ok == False)
    ESTOP   -- the one-way EStopLatch tripped (GuardStatus.estop_latched)

The orchestrator OBSERVES the sub-ms pump->catch source switch (via
``FlipHoldState.switched``); it never commands the per-step switch. Likewise it
OBSERVES guard trips (the in-process EStopLatch is authoritative); ROS never
gates a trip decision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class MissionState(str, Enum):
    """Explicit mission states. ``str`` mixin so values log/serialize readably."""

    IDLE = "IDLE"
    HOMED = "HOMED"
    HOLD_START = "HOLD_START"
    PUMP = "PUMP"
    CATCH = "CATCH"
    HOLD = "HOLD"
    SETTLE = "SETTLE"
    PARK = "PARK"
    FAULT = "FAULT"
    ESTOP = "ESTOP"


# States in which the cascade is live (arm moving or actively holding), so a
# guard-not-ok must abort to FAULT.
RUNNING_STATES = frozenset(
    {
        MissionState.HOLD_START,
        MissionState.PUMP,
        MissionState.CATCH,
        MissionState.HOLD,
        MissionState.SETTLE,
    }
)

# Terminal / sink states: no event moves the machine out of these.
SINK_STATES = frozenset({MissionState.PARK, MissionState.FAULT, MissionState.ESTOP})

# The successful terminal state.
SUCCESS_STATE = MissionState.PARK


def is_sink(state: MissionState) -> bool:
    return state in SINK_STATES


def is_running(state: MissionState) -> bool:
    return state in RUNNING_STATES


@dataclass
class MissionEvent:
    """A single machine input, assembled by the node from ROS traffic + service outcomes.

    All fields default to a "nothing happened" value so a caller can set only the
    one or two that changed this tick. The node builds one of these per relevant
    message / service completion and hands it to :meth:`MissionStateMachine.step`.
    """

    # --- safety (highest priority, checked first) ---
    guard_ok: bool = True  # GuardStatus.ok
    estop: bool = False  # GuardStatus.estop_latched or an EStop trip

    # --- observed cascade state (from FlipHoldState) ---
    fh_phase: Optional[str] = None  # "idle" | "pump" | "catch" | "hold"
    switched: bool = False  # pump->catch source switch has fired
    hold_satisfied: bool = False  # hold_elapsed_s >= goal.hold_s

    # --- mission-level progression (from service outcomes / node bookkeeping) ---
    home_done: bool = False  # Home accepted and settled at ARM_Q0
    armed_mode_ready: bool = False  # ArmMotionOptIn armed AND SetControlMode(flip_hold) accepted
    settle_done: bool = False  # post-hold settle window elapsed
    park_done: bool = False  # arm returned to a safe park pose


def next_state(state: MissionState, event: MissionEvent) -> MissionState:
    """Pure transition function: (state, event) -> next state.

    Priority order matters and is deliberate:
      1. ESTOP dominates from any non-sink state.
      2. A guard-not-ok aborts to FAULT from any live/running state.
      3. Otherwise the normal happy-path progression applies.

    Sink states (PARK/FAULT/ESTOP) are absorbing: every event leaves them unchanged.
    Unrecognised (state, event) pairs are a no-op (state unchanged), which keeps the
    machine robust against duplicate / out-of-order messages.
    """
    # Sink states never move.
    if state in SINK_STATES:
        return state

    # 1. E-stop dominates everywhere.
    if event.estop:
        return MissionState.ESTOP

    # 2. Guard fault aborts the mission from any running state.
    if not event.guard_ok and state in RUNNING_STATES:
        return MissionState.FAULT

    # 3. Normal progression.
    if state is MissionState.IDLE:
        if event.home_done:
            return MissionState.HOMED
        return state

    if state is MissionState.HOMED:
        if event.armed_mode_ready:
            return MissionState.HOLD_START
        return state

    if state is MissionState.HOLD_START:
        # Cascade has begun pumping.
        if event.fh_phase == "pump":
            return MissionState.PUMP
        # Tolerate a fast cascade that reports catch/hold before we saw "pump".
        if event.switched or event.fh_phase in ("catch", "hold"):
            return MissionState.CATCH
        return state

    if state is MissionState.PUMP:
        # OBSERVE the switch; do not command it.
        if event.switched or event.fh_phase in ("catch", "hold"):
            return MissionState.CATCH
        return state

    if state is MissionState.CATCH:
        if event.fh_phase == "hold":
            return MissionState.HOLD
        return state

    if state is MissionState.HOLD:
        if event.hold_satisfied:
            return MissionState.SETTLE
        return state

    if state is MissionState.SETTLE:
        if event.settle_done:
            return MissionState.PARK
        return state

    return state


@dataclass
class MissionStateMachine:
    """Stateful wrapper around :func:`next_state` with a small transition history.

    The wrapper is still ROS-free; it just holds the current state and records
    transitions so the node (and tests) can inspect what happened.
    """

    state: MissionState = MissionState.IDLE
    history: list = field(default_factory=list)

    def step(self, event: MissionEvent) -> MissionState:
        """Apply one event; return the (possibly unchanged) new state."""
        new_state = next_state(self.state, event)
        if new_state is not self.state:
            self.history.append((self.state, new_state))
            self.state = new_state
        return self.state

    def reset(self) -> None:
        self.state = MissionState.IDLE
        self.history.clear()

    @property
    def is_sink(self) -> bool:
        return is_sink(self.state)

    @property
    def is_running(self) -> bool:
        return is_running(self.state)

    @property
    def succeeded(self) -> bool:
        return self.state is SUCCESS_STATE

    @property
    def faulted(self) -> bool:
        return self.state is MissionState.FAULT

    @property
    def estopped(self) -> bool:
        return self.state is MissionState.ESTOP
