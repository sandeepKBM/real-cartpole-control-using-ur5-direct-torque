"""Real pendulum-encoder read path (AMT22 -> Nano ESP32 -> USB CDC -> pyserial).

READ-ONLY by construction: the reader never calls ``write()`` on the port (the
AMT22 set-zero command writes the encoder's NVM). The port is opened once
(ESP32-S3 resets on open). Angle zeroing is NOT done here -- see the contract's
``PendulumCalibration``; ``counts_unwrapped`` is raw counts, unwrapped.

Line format and baud: ``hardware/arduino/amt22_reader/amt22_reader.ino``
(``t_us,seq,raw_hex,ok,pos14``; SERIAL_BAUD = 1000000, ignored on native USB).
Parsing is reused from :mod:`hardware.amt22_stream`.
"""
from __future__ import annotations

import collections
import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

from controller_core.cartpole.real_contracts import (
    RAD_PER_COUNT,
    SENSOR_TRIP_PREFIX,
    EncoderSample,
)
from hardware.amt22_stream import COUNTS_PER_REV, _MICROS_WRAP, parse_line
from hardware.timing import monotonic_ns

NANO_ESP32_VID = 0x2341
NANO_ESP32_PID = 0x0070
DEFAULT_BAUDRATE = 1_000_000
RING_MAXLEN = 4096


#: ESP32-S3 built-in USB-Serial/JTAG. The Nano ESP32 enumerates with this id when the
#: sketch is built with the core's "Debug mode (Hardware CDC)" USB mode
#: (FQBN arduino:esp32:nano_nora:USBMode=hwcdc). On thinkrobot the default TinyUSB build
#: (2341:0070) never finished USB enumeration (kernel error -71); the hwcdc build of the
#: same sketch enumerates and streams 1 kHz with no gaps (2026-11-30).
ESP32S3_HWCDC_VID = 0x303A
ESP32S3_HWCDC_PID = 0x1001
ENCODER_USB_IDS = ((NANO_ESP32_VID, NANO_ESP32_PID), (ESP32S3_HWCDC_VID, ESP32S3_HWCDC_PID))


def discover_port(usb_ids=ENCODER_USB_IDS) -> str:
    """Find the single serial port matching any of ``usb_ids`` (VID, PID); fail loudly otherwise."""
    from serial.tools import list_ports  # lazy: pyserial may be absent

    ids = {(int(v), int(p)) for v, p in usb_ids}
    found = [p.device for p in list_ports.comports() if (p.vid, p.pid) in ids]
    if len(found) != 1:
        wanted = ", ".join(f"{v:04x}:{p:04x}" for v, p in sorted(ids))
        raise RuntimeError(
            f"expected exactly 1 serial port with USB id in {{{wanted}}}, found "
            f"{len(found)}: {found}; pass port= explicitly"
        )
    return found[0]


def _default_serial_factory(port: str, baudrate: int):
    import serial  # lazy: pyserial is not installed everywhere

    return serial.Serial(port, baudrate=baudrate, timeout=0.05)


class PendulumEncoderReader:
    """Implements the contract's ``PendulumSensor`` protocol."""

    def __init__(
        self,
        port: Optional[str] = None,
        baudrate: int = DEFAULT_BAUDRATE,
        serial_factory: Optional[Callable[[str, int], Any]] = None,
    ) -> None:
        self._port_name = port
        self._baudrate = int(baudrate)
        self._factory = serial_factory
        self._port: Any = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._latest: Optional[EncoderSample] = None
        self._ring: collections.deque = collections.deque(maxlen=RING_MAXLEN)
        self.n_ok = 0
        self.n_bad_checksum = 0
        self.n_lost = 0
        self.n_malformed = 0
        self.n_resets = 0
        self.reset_log: list[dict] = []
        self.reader_alive = False
        self.reader_error: Optional[str] = None
        # unwrap state (reader thread only)
        self._last_seq: Optional[int] = None
        self._last_t_raw: Optional[int] = None
        self._t_offset_us = 0
        self._last_pos14: Optional[int] = None
        self._counts = 0

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("reader already started")
        name = self._port_name
        if name is None and self._factory is None:
            name = discover_port()
        factory = self._factory or _default_serial_factory
        self._port = factory(name, self._baudrate)  # opened exactly once
        self.reader_alive = True
        self._thread = threading.Thread(target=self._run, name="pendulum-encoder", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        port, self._port = self._port, None
        if port is not None:
            try:
                port.close()
            except Exception:  # noqa: BLE001
                pass
        self.reader_alive = False

    # -- consumer API ------------------------------------------------------
    def latest(self) -> Optional[EncoderSample]:
        return self._latest

    def drain(self) -> list:
        """Return and clear every good sample published since the last drain."""
        out = []
        ring = self._ring
        while True:
            try:
                out.append(ring.popleft())
            except IndexError:
                return out

    def stats(self) -> dict:
        return {
            "n_ok": self.n_ok,
            "n_bad_checksum": self.n_bad_checksum,
            "n_lost": self.n_lost,
            "n_malformed": self.n_malformed,
            "n_resets": self.n_resets,
            "reset_log": list(self.reset_log),
            "reader_alive": bool(self.reader_alive),
            "reader_error": self.reader_error,
        }

    # -- reader thread -----------------------------------------------------
    def _run(self) -> None:
        port = self._port
        try:
            while not self._stop.is_set():
                line = port.readline()
                t_rx = monotonic_ns()  # stamp immediately, before any parsing
                if not line:
                    time.sleep(0.0002)  # timeout / nothing yet; never spin hot
                    continue
                if isinstance(line, (bytes, bytearray)):
                    line = bytes(line).decode("ascii", errors="replace")
                self._handle_line(line, t_rx)
        except Exception as exc:  # noqa: BLE001
            self.reader_error = repr(exc)
        finally:
            self.reader_alive = False

    def _handle_line(self, line: str, t_rx: int) -> None:
        try:
            s = parse_line(line)
        except ValueError:
            self.n_malformed += 1
            return
        if s is None:  # blank / '#' header
            return
        if self._last_seq is not None:
            gap = (s.seq - self._last_seq - 1) % _MICROS_WRAP
            if gap >= (_MICROS_WRAP >> 1):  # seq went backwards: Arduino restarted
                self.n_resets += 1
                # micros() restarted near 0: keep the published time axis monotone
                # (+1 nominal 1 ms period). The monitor still trips on n_resets.
                if self._last_t_raw is not None:
                    last_pub = self._last_t_raw + self._t_offset_us
                    self._t_offset_us = last_pub + 1000 - s.t_us
                    self._last_t_raw = s.t_us  # do not also read the restart as a micros() wrap
                self.reset_log.append(
                    {"seq_before": self._last_seq, "seq_after": s.seq, "t_offset_us": self._t_offset_us,
                     "t_rx_ns": t_rx}
                )
                print(f"[pendulum_encoder] ARDUINO RESET #{self.n_resets}: seq {self._last_seq}->{s.seq}, "
                      f"t_ard_us offset now {self._t_offset_us} us", flush=True)
            else:
                self.n_lost += gap
        self._last_seq = s.seq
        if self._last_t_raw is not None and s.t_us < self._last_t_raw - (_MICROS_WRAP >> 1):
            self._t_offset_us += _MICROS_WRAP  # micros() wrapped
        self._last_t_raw = s.t_us
        if not s.ok:
            self.n_bad_checksum += 1
            return
        if self._last_pos14 is None:
            self._counts = s.pos14
        else:
            d = (s.pos14 - self._last_pos14 + COUNTS_PER_REV // 2) % COUNTS_PER_REV - COUNTS_PER_REV // 2
            self._counts += d
        self._last_pos14 = s.pos14
        sample = EncoderSample(
            seq=s.seq,
            t_ard_us=s.t_us + self._t_offset_us,
            t_rx_ns=t_rx,
            pos14=s.pos14,
            counts_unwrapped=self._counts,
            ok=True,
        )
        self.n_ok += 1
        self._ring.append(sample)
        self._latest = sample  # single reference assignment


@dataclass
class PendulumSensorLimits:
    max_age_ms: float = 5.0
    soft_age_ms: float = 3.0
    soft_age_consecutive: int = 3
    max_seq_gap_ms: float = 10.0
    fault_window_samples: int = 10
    max_faults_in_window: int = 3
    max_rate_radps: float = 60.0
    startup_grace_ms: float = 500.0


class PendulumSensorMonitor:
    """Trips the real loop on a bad pendulum sensor. No reset: new process only."""

    def __init__(self, limits: Optional[PendulumSensorLimits] = None, armed: bool = True) -> None:
        self.limits = limits or PendulumSensorLimits()
        self.armed = armed
        self.last_reason: Optional[str] = None
        self._latched: Optional[str] = None
        self._t_first_ns: Optional[int] = None
        self._seen = False
        self._last_seq: Optional[int] = None
        self._last_seq_change_ns: Optional[int] = None
        self._last_counts: Optional[int] = None
        self._last_t_ard_us: Optional[int] = None
        self._soft_run = 0
        self._snap: collections.deque = collections.deque([(0, 0)])

    def _evaluate(self, sample, now_ns: int, stats: dict, check_age: bool = True) -> Optional[str]:
        lim = self.limits
        if self._t_first_ns is None:
            self._t_first_ns = now_ns
        if stats.get("reader_error") or not stats.get("reader_alive", True):
            return f"reader dead: alive={stats.get('reader_alive')} error={stats.get('reader_error')}"
        if int(stats.get("n_resets", 0)) > 0:
            return f"Arduino reset detected: n_resets={int(stats['n_resets'])}"
        # checksum + lost-line burst
        total = int(stats.get("n_ok", 0)) + int(stats.get("n_bad_checksum", 0)) + int(stats.get("n_lost", 0))
        faults = int(stats.get("n_bad_checksum", 0)) + int(stats.get("n_lost", 0))
        if total != self._snap[-1][0]:
            self._snap.append((total, faults))
            while len(self._snap) > 1 and self._snap[1][0] <= total - lim.fault_window_samples:
                self._snap.popleft()
        if faults - self._snap[0][1] >= lim.max_faults_in_window:
            return (f"{faults - self._snap[0][1]} checksum/lost-line faults within "
                    f"{lim.fault_window_samples} samples")
        if sample is None:
            if not self._seen:
                if (now_ns - self._t_first_ns) * 1e-6 > lim.startup_grace_ms:
                    return f"no sample within startup grace {lim.startup_grace_ms:.0f} ms"
                return None
            sample = None  # fall through to staleness below
        else:
            self._seen = True
            if self._last_seq is None or sample.seq != self._last_seq:
                if self._last_counts is not None and self._last_t_ard_us is not None:
                    dt = (sample.t_ard_us - self._last_t_ard_us) * 1e-6
                    if dt <= 0:
                        self._last_seq = sample.seq
                        self._last_counts = sample.counts_unwrapped
                        self._last_t_ard_us = sample.t_ard_us
                        self._last_seq_change_ns = now_ns
                        return (f"t_ard_us did not advance on new seq {sample.seq} "
                                f"(dt={dt * 1e3:.3f} ms): Arduino clock reset or stuck")
                    if dt > 0:
                        rate = abs(sample.counts_unwrapped - self._last_counts) * RAD_PER_COUNT / dt
                        if rate > lim.max_rate_radps:
                            self._last_seq = sample.seq
                            self._last_counts = sample.counts_unwrapped
                            self._last_t_ard_us = sample.t_ard_us
                            self._last_seq_change_ns = now_ns
                            return f"non-physical jump {rate:.1f} rad/s > {lim.max_rate_radps} rad/s"
                self._last_seq = sample.seq
                self._last_counts = sample.counts_unwrapped
                self._last_t_ard_us = sample.t_ard_us
                self._last_seq_change_ns = now_ns
        if self._last_seq_change_ns is not None:
            gap_ms = (now_ns - self._last_seq_change_ns) * 1e-6
            if gap_ms > lim.max_seq_gap_ms:
                return f"no new sequence number for {gap_ms:.1f} ms"
        if sample is not None and check_age:
            age_ms = (now_ns - sample.t_rx_ns) * 1e-6
            if age_ms > lim.max_age_ms:
                return f"sample age {age_ms:.2f} ms > {lim.max_age_ms} ms"
            if age_ms > lim.soft_age_ms:
                self._soft_run += 1
                if self._soft_run >= lim.soft_age_consecutive:
                    return f"sample age > {lim.soft_age_ms} ms for {self._soft_run} consecutive records"
            else:
                self._soft_run = 0
        return None

    def check_sample(self, sample: Optional[EncoderSample], now_ns: int, stats: dict) -> Optional[str]:
        """Content checks (jump / clock / fault burst) on ONE drained sample, WITHOUT the age /
        soft-age bookkeeping of :meth:`record`. The loop drains several 1 kHz samples per 500 Hz cycle;
        every one of them must be vetted, but sample age (and its consecutive-record counter) stays a
        once-per-cycle property of the newest sample, so no age limit is tightened or loosened."""
        return self.record(sample, now_ns, stats, check_age=False)

    def record(self, sample: Optional[EncoderSample], now_ns: int, stats: dict, check_age: bool = True) -> Optional[str]:
        if self._latched is not None:
            return self._latched
        reason = self._evaluate(sample, int(now_ns), stats, check_age=check_age)
        if reason is None:
            return None
        full = f"{SENSOR_TRIP_PREFIX} {reason}"
        self.last_reason = full
        if not self.armed:
            return None
        self._latched = full
        return full
