"""Frozen interface contract for the REAL Goal 1 cart-pole experiment.

Real rig (user ruling 2026-11-30): UR5e at ``ARM_Q0`` with ``wrist_2 = -90 deg``,
``pendulum_attachment_realrod.xml`` (0.12 m rod, local-X hinge), plain OSC
low level (``XAxisCartesianImpedanceController``, NOT the reduced-task
corridor QP), drive axis = world X of the UR controller base frame. AMT22
encoder -> Arduino Nano ESP32 -> USB serial straight into the RTDE host
(thinkrobot); no TCP bridge in the control path.

Frames (measured offline 2026-11-30): the MuJoCo world frame of
``assets/ur5e_torque`` equals the UR controller base frame (standard UR5e DH
FK of tool0 vs MuJoCo ``attachment_site`` at the Goal 1 pose agree to ~1 mm,
same tool-Z). So RTDE ``tcp_pose[0]`` IS the sim cart coordinate ``x`` -- no
sign flip -- PROVIDED the PolyScope TCP offset is zero (flange). The real loop
must verify that at start-up.

Pure stdlib + numpy: importable from ``controller_core`` (numpy-only rule) and
``hardware``. Work packages never edit this file; a needed change is reported
to the orchestrator, who bumps ``CONTRACT_VERSION``.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional, Protocol, Sequence

CONTRACT_VERSION = 1

COUNTS_PER_REV = 16384
RAD_PER_COUNT = 2.0 * math.pi / COUNTS_PER_REV

#: Real-experiment stages, in the order they must be passed.
#: r0_receive  -- RTDE receive-only + encoder logging. No control interface opened.
#: r1_shadow   -- full 500 Hz loop computes cascade + OSC torque, SENDS NOTHING
#:                (control interface not opened; dynamics from local Pinocchio).
#: r2_damp     -- first motion: small cart-acceleration damping of a HANGING swing.
#: r3_catch    -- hold the arm still until a hand-placed pendulum enters the
#:                capture band, then LQR catch + hold (no swing-up).
#: r3_flip_hold -- energy-shaping swing-up -> |s| switch -> LQR hold (Goal 1).
STAGES = ("r0_receive", "r1_shadow", "r2_damp", "r3_catch", "r3_flip_hold")
MOTION_STAGES = ("r2_damp", "r3_catch", "r3_flip_hold")

#: Every pendulum-sensor trip reason starts with this prefix.
SENSOR_TRIP_PREFIX = "pendulum_sensor:"


@dataclass(frozen=True)
class EncoderSample:
    """One encoder reading as handed to the control loop.

    ``seq``           Arduino sequence number (monotone, gaps = lost lines).
    ``t_ard_us``      Arduino ``micros()`` UNWRAPPED (monotone int, us).
    ``t_rx_ns``       host ``time.monotonic_ns()`` when the line was complete
                      (same clock as ``hardware.timing.monotonic_ns``).
    ``pos14``         raw 14-bit position, 0..16383.
    ``counts_unwrapped`` multi-turn unwrapped count (int), continuous across the
                      0/16383 seam; the first good sample defines the 0..16383 turn.
    ``ok``            checksum verified. A sample with ``ok=False`` is never
                      returned by ``PendulumSensor.latest()``; it only counts.
    """

    seq: int
    t_ard_us: int
    t_rx_ns: int
    pos14: int
    counts_unwrapped: int
    ok: bool = True


class PendulumSensor(Protocol):
    """What the real loop needs from an encoder source (real serial reader,
    or a fake/emulator in tests). ``latest()`` must be O(1), lock-free from
    the caller's view (a single reference read), and never block."""

    def start(self) -> None: ...

    def latest(self) -> Optional[EncoderSample]: ...

    def stats(self) -> dict:
        """Counters at least: n_ok, n_bad_checksum, n_lost, n_malformed,
        reader_alive (bool), reader_error (str|None)."""
        ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class PendulumCalibration:
    """Maps encoder counts to the SIM hinge-qpos frame the laws were tuned in.

    theta_sim  = hanging_angle_sim + sign * (counts_unwrapped - zero_counts) * RAD_PER_COUNT
    thetadot   = sign * rate_counts_per_s * RAD_PER_COUNT

    ``zero_counts`` is the unwrapped count at the HANGING equilibrium, taken
    from a free-swing fit (NOT "first sample at rest": the hinge Coulomb
    dead-band is ~2 deg). ``inverted_angle_sim = hanging_angle_sim +- pi``.
    ``sign`` is +1 or -1, decided by the sign procedure (push the rod toward
    world +X with the arm still) against the sim's d(tip_x)/d(theta).
    """

    zero_counts: int
    sign: int
    hanging_angle_sim: float
    inverted_angle_sim: float
    asset: str
    arm_q: Sequence[float]
    source: str
    omega_measured_radps: Optional[float] = None
    fit: dict = field(default_factory=dict)
    schema_version: int = 1
    sign_push: Optional[dict] = None  # how the sign was decided (direction, t_start_s, held_s, counts)

    def __post_init__(self) -> None:
        if self.sign not in (1, -1):
            raise ValueError(f"sign must be +1 or -1, got {self.sign!r}")
        d = abs(((self.inverted_angle_sim - self.hanging_angle_sim) % (2 * math.pi)) - math.pi)
        if d > 1e-3:
            raise ValueError("inverted_angle_sim must equal hanging_angle_sim +- pi")
        if len(tuple(self.arm_q)) != 6:
            raise ValueError("arm_q must have 6 entries")

    def theta_sim(self, counts_unwrapped: float) -> float:
        return self.hanging_angle_sim + self.sign * (counts_unwrapped - self.zero_counts) * RAD_PER_COUNT

    def thetadot_sim(self, rate_counts_per_s: float) -> float:
        return self.sign * rate_counts_per_s * RAD_PER_COUNT

    def to_json(self, path: Path) -> None:
        d = asdict(self)
        d["arm_q"] = [float(v) for v in self.arm_q]
        Path(path).write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def from_json(cls, path: Path) -> "PendulumCalibration":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if int(d.get("schema_version", 1)) != 1:
            raise ValueError(f"unsupported calibration schema_version {d.get('schema_version')}")
        return cls(**d)


@dataclass(frozen=True)
class CascadeOutput:
    """One step of the high-level law (``controller_core.cartpole.goal1_cascade``).

    ``phase``: "swingup" | "lqr" | "damp" | "wait_catch".
    ``target_x``/``target_x_vel``/``target_x_accel``: the reference the OSC
    tracks (world X, m, m/s, m/s^2). Carried continuously across the switch.
    ``s`` = thetadot + omega*phi_up (unstable mode), ``phi_up`` from inverted,
    ``phi_sw`` from hanging, ``energy_j`` pendulum energy about the hanging
    rest (0 hanging, e_top inverted), ``switched`` True on the switch step only.
    """

    phase: str
    target_x: float
    target_x_vel: float
    target_x_accel: float
    s: float
    phi_up: float
    phi_sw: float
    energy_j: float
    switched: bool
