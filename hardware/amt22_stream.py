"""Host-side parsing/tracking for the AMT22 pendulum-encoder serial stream.

The Arduino sketch ``hardware/arduino/amt22_reader/amt22_reader.ino`` prints
``t_us,seq,raw_hex,ok,pos14`` lines. On a Windows laptop,
``tools/amt22_serial_bridge.py`` republishes those lines on a localhost TCP
port; an SSH ``RemoteForward`` makes that port appear on the remote host.
This module is pure parsing + bookkeeping (no serial, no hardware); the only
I/O is :func:`iter_tcp_lines`, a plain TCP line reader.

Angle convention (matches the sim): ``phi = theta - theta_hanging``, wrapped
to ``[-pi, pi)``, so ``phi = 0`` hanging and ``|phi| = pi`` inverted. The sign
of ``phi`` depends on which way the encoder is mounted -- check it against the
sim before using it in a controller.
"""

from __future__ import annotations

import math
import socket
from dataclasses import dataclass
from typing import Iterator

COUNTS_PER_REV = 16384  # 14-bit field; a 12-bit AMT22 leaves the low 2 bits zero
RAD_PER_COUNT = 2.0 * math.pi / COUNTS_PER_REV
_MICROS_WRAP = 1 << 32
DEFAULT_TCP_PORT = 47022


def checksum_ok(raw: int) -> bool:
    """AMT22 check bits: XOR of the seven 2-bit pairs, seeded 0b11, == bits 15..14."""
    c = 0x3
    for i in range(0, 14, 2):
        c ^= (raw >> i) & 0x3
    return c == (raw >> 14) & 0x3


def make_raw(pos14: int) -> int:
    """Build the valid 16-bit word for a 14-bit position (for tests / simulation)."""
    if not 0 <= pos14 < COUNTS_PER_REV:
        raise ValueError(f"pos14 out of range: {pos14}")
    c = 0x3
    for i in range(0, 14, 2):
        c ^= (pos14 >> i) & 0x3
    return (c << 14) | pos14


@dataclass(frozen=True)
class Amt22Sample:
    t_us: int
    seq: int
    raw: int
    ok: bool
    pos14: int


def parse_line(line: str) -> Amt22Sample | None:
    """Parse one stream line. Returns None for blank / '#' header lines.

    Raises ValueError for a malformed line, or one whose ``ok``/``pos14`` fields
    disagree with ``raw`` (a corrupted serial line, not an encoder fault).
    """
    text = line.strip()
    if not text or text.startswith("#"):
        return None
    parts = text.split(",")
    if len(parts) != 5:
        raise ValueError(f"expected 5 fields, got {len(parts)}: {text!r}")
    try:
        t_us = int(parts[0])
        seq = int(parts[1])
        raw = int(parts[2], 16)
        ok_field = int(parts[3])
        pos14 = int(parts[4])
    except ValueError as exc:
        raise ValueError(f"non-numeric field in {text!r}") from exc
    if not 0 <= raw <= 0xFFFF:
        raise ValueError(f"raw out of 16-bit range: {text!r}")
    if not (0 <= t_us < _MICROS_WRAP and 0 <= seq < _MICROS_WRAP):
        raise ValueError(f"t_us/seq out of uint32 range: {text!r}")
    ok = checksum_ok(raw)
    if ok_field not in (0, 1) or bool(ok_field) != ok or pos14 != (raw & 0x3FFF):
        raise ValueError(f"fields disagree with raw word (corrupted line): {text!r}")
    return Amt22Sample(t_us=t_us, seq=seq, raw=raw, ok=ok, pos14=pos14)


def wrap_pi(angle: float) -> float:
    """Wrap to [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def pos14_to_rad(pos14: int, zero_pos14: int = 0) -> float:
    """Encoder counts -> angle relative to ``zero_pos14``, wrapped to [-pi, pi)."""
    return wrap_pi((pos14 - zero_pos14) * RAD_PER_COUNT)


@dataclass(frozen=True)
class TrackedSample:
    t_s: float            # host-unwrapped Arduino time since the first sample
    seq: int
    phi_rad: float        # wrapped to [-pi, pi), relative to the zero
    theta_unwrapped_rad: float  # continuous (multi-turn) angle, relative to the zero
    omega_radps: float | None   # finite difference vs the previous good sample
    seq_gap: int          # lines lost since the previous sample (0 = none)


class StreamTracker:
    """Unwraps micros()/angle, counts drops and checksum failures.

    Velocity is a raw one-step finite difference: at 1 kHz one count
    (3.8e-4 rad) is 0.38 rad/s of quantization noise, so filter before use.
    """

    def __init__(self, zero_pos14: int | None = None) -> None:
        self.zero_pos14 = zero_pos14
        self.n_ok = 0
        self.n_bad_checksum = 0
        self.n_lost = 0
        self.low2_nonzero_seen = False  # True => definitely a 14-bit encoder
        self._t0_us: int | None = None
        self._t_offset_us = 0
        self._last_t_raw: int | None = None
        self._last_seq: int | None = None
        self._last_t_s: float | None = None
        self._last_theta: float | None = None

    def update(self, s: Amt22Sample) -> TrackedSample | None:
        """Feed one parsed sample. Returns None for a checksum-failed sample."""
        seq_gap = 0
        if self._last_seq is not None:
            seq_gap = (s.seq - self._last_seq - 1) % _MICROS_WRAP
            self.n_lost += seq_gap
        self._last_seq = s.seq

        if self._last_t_raw is not None and s.t_us < self._last_t_raw:
            self._t_offset_us += _MICROS_WRAP  # micros() wrapped
        self._last_t_raw = s.t_us
        t_abs = s.t_us + self._t_offset_us
        if self._t0_us is None:
            self._t0_us = t_abs
        t_s = (t_abs - self._t0_us) * 1e-6

        if not s.ok:
            self.n_bad_checksum += 1
            return None
        self.n_ok += 1
        if s.pos14 & 0x3:
            self.low2_nonzero_seen = True
        if self.zero_pos14 is None:
            self.zero_pos14 = s.pos14  # zero-on-first-good-sample (hang it still first)

        phi = pos14_to_rad(s.pos14, self.zero_pos14)
        if self._last_theta is None:
            theta = phi
            omega = None
        else:
            theta = self._last_theta + wrap_pi(phi - wrap_pi(self._last_theta))
            dt = t_s - self._last_t_s
            omega = (theta - self._last_theta) / dt if dt > 0 else None
        self._last_theta = theta
        self._last_t_s = t_s
        return TrackedSample(t_s=t_s, seq=s.seq, phi_rad=phi, theta_unwrapped_rad=theta,
                             omega_radps=omega, seq_gap=seq_gap)


def iter_tcp_lines(host: str = "127.0.0.1", port: int = DEFAULT_TCP_PORT,
                   timeout_s: float = 2.0) -> Iterator[str]:
    """Yield decoded lines from a TCP stream until the peer closes it.

    Raises socket.timeout if no data arrives for ``timeout_s`` (e.g. the bridge
    is up but the Arduino stopped sending).
    """
    with socket.create_connection((host, port), timeout=timeout_s) as sock:
        sock.settimeout(timeout_s)
        buf = b""
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                return
            buf += chunk
            *lines, buf = buf.split(b"\n")
            for raw in lines:
                yield raw.decode("ascii", errors="replace").rstrip("\r")
