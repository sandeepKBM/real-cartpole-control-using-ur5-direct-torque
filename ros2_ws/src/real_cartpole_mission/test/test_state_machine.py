"""Pure pytest coverage for the flip-and-hold mission state machine.

No ROS, no spin: this exercises :mod:`real_cartpole_mission.state_machine`
directly. Covers the normal happy path, a guard-not-ok abort from PUMP and from
CATCH, and an e-stop from an arbitrary live state.
"""

from real_cartpole_mission.state_machine import (
    MissionEvent,
    MissionState,
    MissionStateMachine,
    is_running,
    is_sink,
    next_state,
)


def _drive_to(sm: MissionStateMachine, target: MissionState) -> None:
    """Advance a fresh machine along the happy path up to (not past) ``target``."""
    steps = [
        (MissionState.HOMED, MissionEvent(home_done=True)),
        (MissionState.HOLD_START, MissionEvent(armed_mode_ready=True)),
        (MissionState.PUMP, MissionEvent(fh_phase="pump")),
        (MissionState.CATCH, MissionEvent(fh_phase="catch", switched=True)),
        (MissionState.HOLD, MissionEvent(fh_phase="hold")),
        (MissionState.SETTLE, MissionEvent(fh_phase="hold", hold_satisfied=True)),
        (MissionState.PARK, MissionEvent(settle_done=True)),
    ]
    for reached, event in steps:
        sm.step(event)
        assert sm.state is reached
        if reached is target:
            return


def test_normal_path_idle_to_park_success():
    sm = MissionStateMachine()
    assert sm.state is MissionState.IDLE

    _drive_to(sm, MissionState.PARK)

    assert sm.state is MissionState.PARK
    assert sm.succeeded
    assert not sm.faulted
    assert not sm.estopped
    # Transition history is the full 7-hop chain.
    expected = [
        (MissionState.IDLE, MissionState.HOMED),
        (MissionState.HOMED, MissionState.HOLD_START),
        (MissionState.HOLD_START, MissionState.PUMP),
        (MissionState.PUMP, MissionState.CATCH),
        (MissionState.CATCH, MissionState.HOLD),
        (MissionState.HOLD, MissionState.SETTLE),
        (MissionState.SETTLE, MissionState.PARK),
    ]
    assert sm.history == expected


def test_hold_not_satisfied_does_not_advance():
    """HOLD stays put until hold_elapsed >= hold_s (hold_satisfied)."""
    sm = MissionStateMachine()
    _drive_to(sm, MissionState.HOLD)
    # Guard-clean HOLD ticks with the requirement not yet met => stay in HOLD.
    for _ in range(5):
        sm.step(MissionEvent(fh_phase="hold", hold_satisfied=False))
        assert sm.state is MissionState.HOLD
    # Once satisfied, advance.
    sm.step(MissionEvent(fh_phase="hold", hold_satisfied=True))
    assert sm.state is MissionState.SETTLE


def test_guard_not_ok_from_pump_aborts_to_fault():
    sm = MissionStateMachine()
    _drive_to(sm, MissionState.PUMP)
    sm.step(MissionEvent(guard_ok=False, fh_phase="pump"))
    assert sm.state is MissionState.FAULT
    assert sm.faulted
    assert not sm.succeeded


def test_guard_not_ok_from_catch_aborts_to_fault():
    sm = MissionStateMachine()
    _drive_to(sm, MissionState.CATCH)
    sm.step(MissionEvent(guard_ok=False))
    assert sm.state is MissionState.FAULT
    assert sm.faulted


def test_estop_from_running_state_goes_to_estop_sink():
    sm = MissionStateMachine()
    _drive_to(sm, MissionState.HOLD)
    sm.step(MissionEvent(estop=True))
    assert sm.state is MissionState.ESTOP
    assert sm.estopped
    assert not sm.faulted


def test_estop_dominates_guard_fault():
    """When both fire in one event, ESTOP wins over FAULT."""
    sm = MissionStateMachine()
    _drive_to(sm, MissionState.PUMP)
    sm.step(MissionEvent(estop=True, guard_ok=False))
    assert sm.state is MissionState.ESTOP


def test_estop_from_idle_and_homed():
    for reach in (MissionState.IDLE, MissionState.HOMED):
        sm = MissionStateMachine()
        if reach is MissionState.HOMED:
            sm.step(MissionEvent(home_done=True))
        assert sm.state is reach
        sm.step(MissionEvent(estop=True))
        assert sm.state is MissionState.ESTOP


def test_guard_not_ok_before_running_is_benign():
    """A guard blip in IDLE/HOMED (cascade not live) must NOT fault the mission."""
    sm = MissionStateMachine()
    sm.step(MissionEvent(guard_ok=False))
    assert sm.state is MissionState.IDLE
    sm.step(MissionEvent(home_done=True, guard_ok=False))
    assert sm.state is MissionState.HOMED  # progressed, no fault


def test_sink_states_are_absorbing():
    for sink in (MissionState.PARK, MissionState.FAULT, MissionState.ESTOP):
        assert is_sink(sink)
        # No event moves a sink.
        for ev in (
            MissionEvent(home_done=True),
            MissionEvent(estop=True),
            MissionEvent(guard_ok=False, fh_phase="pump"),
            MissionEvent(fh_phase="hold", hold_satisfied=True),
        ):
            assert next_state(sink, ev) is sink


def test_fast_cascade_holdstart_direct_to_catch():
    """If the cascade reports switched/catch before we saw 'pump', still reach CATCH."""
    sm = MissionStateMachine()
    _drive_to(sm, MissionState.HOLD_START)
    sm.step(MissionEvent(switched=True, fh_phase="catch"))
    assert sm.state is MissionState.CATCH


def test_running_classification():
    assert is_running(MissionState.PUMP)
    assert is_running(MissionState.HOLD)
    assert not is_running(MissionState.IDLE)
    assert not is_running(MissionState.PARK)


def test_unknown_pairs_are_noops():
    # An unrelated event does not move the machine.
    assert next_state(MissionState.PUMP, MissionEvent()) is MissionState.PUMP
    assert next_state(MissionState.IDLE, MissionEvent(fh_phase="hold")) is MissionState.IDLE
