"""Pendulum-encoder SIDECAR: the pendulum angle is part of the robot state, for every real program.

One process-wide :class:`PendulumSidecar` owns the ONE :class:`~hardware.pendulum_encoder.PendulumEncoderReader`
(the Nano ESP32 resets whenever its port is opened, so the port is opened at most once per session). The link
layer (``hardware/link.py``, ``hardware/direct_torque_link.py``) starts it in ``connect()`` BEFORE any RTDE
object is built, attaches the latest sample to every state it returns (``state.pendulum``, captured at the same
``read_state()`` as ``q``/``qd``), and releases it in ``disconnect()``/``safe_stop()``. The shared run-record
helper :func:`attach_pendulum_summary` writes ``pendulum_encoder.jsonl`` and a ``pendulum_encoder`` summary block
saying either the encoder data or ``pendulum encoder: not available (<reason>)``.

LOGGING ONLY. Nothing here feeds a controller, trips a guard, stops or slows the arm. Reader faults mid-run are
counted in the status block; the run continues. The reader itself stays read-only (never writes to the port).
The one exception to "logging only" is ``hardware/pendulum_osc_transport.py``, which reads the SAME shared
reader through :meth:`PendulumSidecar.sensor` and keeps its own, unchanged cart-pole sensor guards.

Configuration: env ``UR5E_PENDULUM_ENCODER`` = ``auto`` (default) | ``off`` | ``require``; optional
``UR5E_PENDULUM_ENCODER_PORT`` (else USB-id discovery). ``auto``: try to start; no port / start failure / no valid
sample within ~1 s -> ``available=False`` with a reason, never raises. ``off``: serial is never touched.
``require``: raises :class:`PendulumEncoderUnavailableError` (from ``connect()``, before the robot is touched).
"""
from __future__ import annotations

import atexit
import json
import os
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from controller_core.cartpole.real_contracts import RAD_PER_COUNT
from hardware.pendulum_encoder import DEFAULT_BAUDRATE, PendulumEncoderReader
from hardware.timing import monotonic_ns

ENV_MODE = "UR5E_PENDULUM_ENCODER"
ENV_PORT = "UR5E_PENDULUM_ENCODER_PORT"
MODES = ("auto", "off", "require")
JSONL_NAME = "pendulum_encoder.jsonl"
#: ~10 min at 1 kHz. Past this the full-rate log stops appending and counts the drops.
DEFAULT_LOG_CAP = 600_000
FIRST_SAMPLE_TIMEOUT_S = 1.0

_RAD_TO_DEG = 180.0 / 3.141592653589793


#: Host-wide lock taken BEFORE the serial port is opened. Opening the port resets the Nano ESP32, so a second
#: program opening it while another logs would reset the board under the first one and interleave reads.
ENCODER_LOCK_PATH = os.environ.get("UR5E_PENDULUM_ENCODER_LOCK") or os.path.join(tempfile.gettempdir(), "ur5e_pendulum_encoder.lock")


def _acquire_port_lock(path: Optional[str] = None):
    """Non-blocking exclusive flock on ``path``. Returns the open file (keep it to hold the lock) or raises
    ``RuntimeError`` naming the holder's pid when another process holds it."""
    import fcntl

    path = path or ENCODER_LOCK_PATH
    try:
        fh = open(path, "a+")
    except OSError as exc:  # lock file not creatable here: run without the cross-process guard, say so
        print(f"pendulum encoder: WARNING cannot create lock {path} ({exc}); a second program could reset the board")
        return None
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.seek(0)
        holder = fh.read().strip() or "unknown"
        fh.close()
        raise RuntimeError(f"encoder port in use by another program (pid {holder}); lock {path}")
    fh.seek(0)
    fh.truncate()
    fh.write(str(os.getpid()))
    fh.flush()
    return fh


def _release_port_lock(fh) -> None:
    if fh is None:
        return
    try:
        import fcntl

        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    except Exception:  # noqa: BLE001
        pass
    try:
        fh.close()
    except Exception:  # noqa: BLE001
        pass


class PendulumEncoderUnavailableError(RuntimeError):
    """``require`` mode and the encoder is not usable. Raised before any robot connection."""


@dataclass(frozen=True)
class PendulumReading:
    """The latest encoder sample as seen at one state read. ``phi_rel_rad`` is relative to the session's first
    sample (no calibration needed); ``age_ms`` is host time since that sample's line arrived."""

    seq: int
    counts_unwrapped: int
    t_ard_us: int
    t_rx_ns: int
    age_ms: float
    phi_rel_rad: float

    def trace_fields(self) -> dict:
        return {
            "enc_counts_unwrapped": int(self.counts_unwrapped),
            "enc_seq": int(self.seq),
            "enc_age_ms": float(self.age_ms),
            "enc_phi_rel_rad": float(self.phi_rel_rad),
        }


class _TappedReader(PendulumEncoderReader):
    """The stock reader plus a full-rate tap. The tap only appends a tuple to a bounded list on the reader
    thread; the ring / ``latest()`` / ``drain()`` semantics (and any other consumer of them) are unchanged."""

    def __init__(self, *args, log: list, cap: int, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._tap_log = log
        self._tap_cap = int(cap)
        self.tap_dropped = 0

    def _handle_line(self, line: str, t_rx: int) -> None:
        before = self._latest
        super()._handle_line(line, t_rx)
        s = self._latest
        if s is not before and s is not None:
            if len(self._tap_log) < self._tap_cap:
                self._tap_log.append((t_rx, s.t_ard_us, s.seq, s.counts_unwrapped, 1))
            else:
                self.tap_dropped += 1


class _SharedSensor:
    """``PendulumSensor`` view of the shared reader for ``pendulum_osc_transport`` (same single instance).

    ``start()`` makes sure the sidecar is up (no second open); ``close()`` releases it."""

    def __init__(self, sidecar: "PendulumSidecar") -> None:
        self._sc = sidecar
        self._held = False

    def start(self) -> None:
        # The link normally started the sidecar already (this just adds a reference to the SAME reader).
        if not self._held:
            self._sc.start()
            self._held = True

    def close(self) -> None:
        if self._held:
            self._held = False
            self._sc.stop()

    def latest(self):
        r = self._sc.reader
        return None if r is None else r.latest()

    def drain(self) -> list:
        r = self._sc.reader
        return [] if r is None else r.drain()

    def stats(self) -> dict:
        r = self._sc.reader
        if r is None:
            return {"n_ok": 0, "n_bad_checksum": 0, "n_lost": 0, "n_malformed": 0, "n_resets": 0,
                    "reset_log": [], "reader_alive": False,
                    "reader_error": self._sc.reason or "pendulum encoder not available"}
        return r.stats()


class PendulumSidecar:
    def __init__(
        self,
        mode: Optional[str] = None,
        port: Optional[str] = None,
        serial_factory: Optional[Callable[[str, int], Any]] = None,
        *,
        baudrate: int = DEFAULT_BAUDRATE,
        first_sample_timeout_s: float = FIRST_SAMPLE_TIMEOUT_S,
        log_cap: int = DEFAULT_LOG_CAP,
        reader_factory: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.mode = self._resolve_mode(mode)
        self.port = port if port is not None else (os.environ.get(ENV_PORT) or None)
        self._serial_factory = serial_factory
        self._baudrate = int(baudrate)
        self._first_timeout_s = float(first_sample_timeout_s)
        self._log_cap = int(log_cap)
        self._reader_factory = reader_factory
        self._lock = threading.Lock()
        self._port_lock = None
        self._refs = 0
        self._n_sessions = 0
        self._printed_start = False
        self._reset_session_state()

    @staticmethod
    def _resolve_mode(mode: Optional[str]) -> str:
        m = (mode if mode is not None else os.environ.get(ENV_MODE, "auto") or "auto").strip().lower()
        if m not in MODES:
            raise ValueError(f"{ENV_MODE} must be one of {MODES}, got {m!r}")
        return m

    def _reset_session_state(self) -> None:
        self._log: list = []
        self.reader: Optional[Any] = None
        self.active = False
        self.available = False
        self.reason: Optional[str] = "not started (no link connected through the sidecar layer)"
        self._first_counts: Optional[int] = None
        self._max_age_ms = 0.0
        self._final_stats: Optional[dict] = None
        self._final_alive_error: Optional[str] = None
        self._tap_dropped = 0

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        """Reference-counted start. The first caller opens the port; later callers share it. ``require`` raises
        :class:`PendulumEncoderUnavailableError` when the encoder cannot be used (and holds no reference)."""
        with self._lock:
            if self._refs > 0 and self.active:
                self._refs += 1
                return
            self._begin_session_locked()
            self._refs = 1

    def _begin_session_locked(self) -> None:
        self._reset_session_state()
        self._n_sessions += 1
        if self.mode == "off":
            self.reason = f"disabled ({ENV_MODE}=off)"
            self._announce()
            return
        reader = None
        if self._reader_factory is None and self._serial_factory is None:
            try:
                self._port_lock = _acquire_port_lock()
            except Exception as exc:  # noqa: BLE001
                self.reason = str(exc)
                self._refs = 0
                self._fail_or_continue()
                return
        try:
            if self._reader_factory is not None:
                reader = self._reader_factory(self._log, self._log_cap)
            else:
                reader = _TappedReader(
                    port=self.port, baudrate=self._baudrate, serial_factory=self._serial_factory,
                    log=self._log, cap=self._log_cap,
                )
            reader.start()
        except Exception as exc:  # noqa: BLE001 - auto never raises; require re-raises as its own type below
            self.reason = f"could not start reader: {exc}"
            self._safe_close(reader)
            self._drop_port_lock()
            self._refs = 0
            self._fail_or_continue()
            return
        self.reader = reader
        t0 = time.monotonic()
        while reader.latest() is None and getattr(reader, "reader_alive", True):
            if time.monotonic() - t0 > self._first_timeout_s:
                break
            time.sleep(0.002)
        if reader.latest() is None:
            err = getattr(reader, "reader_error", None)
            self.reason = (f"reader died: {err}" if err else
                           f"no valid sample within {self._first_timeout_s:g} s")
            self._safe_close(reader)
            self._drop_port_lock()
            self.reader = None
            self._refs = 0
            self._fail_or_continue()
            return
        self.available = True
        self.active = True
        self.reason = None
        self._first_counts = int(self._log[0][3]) if self._log else int(reader.latest().counts_unwrapped)
        self._announce()

    def _drop_port_lock(self) -> None:
        _release_port_lock(self._port_lock)
        self._port_lock = None

    def _fail_or_continue(self) -> None:
        self._announce()
        if self.mode == "require":
            raise PendulumEncoderUnavailableError(
                f"{ENV_MODE}=require but pendulum encoder is not available ({self.reason}); "
                "refusing before any robot connection"
            )

    @staticmethod
    def _safe_close(reader) -> None:
        if reader is not None:
            try:
                reader.close()
            except Exception:  # noqa: BLE001
                pass

    def stop(self, force: bool = False) -> None:
        """Release one reference (``force``: all). The reader is closed when none are left; recorded data and
        counters are retained so :meth:`write` / :meth:`status` still work afterwards. Idempotent."""
        with self._lock:
            if self._refs <= 0 and not force:
                return
            self._refs = 0 if force else self._refs - 1
            if self._refs > 0:
                return
            reader = self.reader
            if reader is not None and self.active:
                self.active = False
                self._safe_close(reader)  # joins the reader thread: counters below are final
                self._drop_port_lock()
                try:
                    self._final_stats = dict(reader.stats())
                except Exception:  # noqa: BLE001
                    self._final_stats = None
                self._tap_dropped = int(getattr(reader, "tap_dropped", 0))
                # keep self.reader so a shared consumer can still read stats()/latest() after the stop

    def _announce(self) -> None:
        print(self.status_line(), flush=True)

    # -- per-cycle ---------------------------------------------------------
    def latest_reading(self) -> Optional[PendulumReading]:
        """Non-blocking, constant cost: one reference read and a few multiplications. No locks, no I/O."""
        if not self.active:
            return None
        r = self.reader
        s = r.latest() if r is not None else None
        if s is None:
            return None
        first = self._first_counts
        age_ms = (monotonic_ns() - s.t_rx_ns) * 1e-6
        if age_ms > self._max_age_ms:
            self._max_age_ms = age_ms
        return PendulumReading(
            seq=int(s.seq), counts_unwrapped=int(s.counts_unwrapped), t_ard_us=int(s.t_ard_us),
            t_rx_ns=int(s.t_rx_ns), age_ms=float(age_ms),
            phi_rel_rad=float((int(s.counts_unwrapped) - (first if first is not None else 0)) * RAD_PER_COUNT),
        )

    def drain(self) -> list:
        """Snapshot copy of the full-rate log: tuples (host_ns, t_ard_us, seq, counts_unwrapped, ok), bounded by
        ``log_cap``. Does not consume anything (the reader's own ring/``drain()`` is untouched)."""
        return list(self._log)

    def sensor(self) -> _SharedSensor:
        """``PendulumSensor`` over the shared reader, for ``pendulum_osc_transport`` (no second port open)."""
        return _SharedSensor(self)

    # -- reporting ---------------------------------------------------------
    def status_line(self) -> str:
        if self.available:
            return f"pendulum encoder: logging on {self.port or self._port_from_reader() or 'auto-discovered port'}"
        return f"pendulum encoder: not available ({self.reason})"

    def _port_from_reader(self) -> Optional[str]:
        r = self.reader
        return getattr(r, "_port_name", None) if r is not None else None

    def status(self) -> dict:
        stats: dict = {}
        r = self.reader
        if self._final_stats is not None:
            stats = dict(self._final_stats)
        elif r is not None:
            try:
                stats = dict(r.stats())
            except Exception:  # noqa: BLE001
                stats = {}
        log = list(self._log)
        n = len(log)
        rate = None
        if n >= 2 and log[-1][0] > log[0][0]:
            rate = (n - 1) / ((log[-1][0] - log[0][0]) * 1e-9)
        phi_min = phi_max = None
        if n and self._first_counts is not None:
            cs = [row[3] for row in log]
            phi_min = (min(cs) - self._first_counts) * RAD_PER_COUNT * _RAD_TO_DEG
            phi_max = (max(cs) - self._first_counts) * RAD_PER_COUNT * _RAD_TO_DEG
        dropped = self._tap_dropped if self._final_stats is not None else int(getattr(r, "tap_dropped", 0) or 0)
        reader_alive = bool(stats.get("reader_alive", False)) if not self.active else bool(getattr(r, "reader_alive", False))
        return {
            "mode": self.mode,
            "available": bool(self.available),
            "reason": self.reason,
            "port": self.port or self._port_from_reader(),
            "message": self.status_line(),
            "n_samples": n,
            "n_log_dropped": dropped,
            "n_ok": int(stats.get("n_ok", 0)),
            "n_bad_checksum": int(stats.get("n_bad_checksum", 0)),
            "n_lost": int(stats.get("n_lost", 0)),
            "n_malformed": int(stats.get("n_malformed", 0)),
            "n_resets": int(stats.get("n_resets", 0)),
            "reader_alive": reader_alive,
            "reader_error": (getattr(r, "reader_error", None) if r is not None else None) or stats.get("reader_error"),
            "sample_rate_hz": rate,
            "max_age_ms": float(self._max_age_ms),
            "phi_rel_deg_min": phi_min,
            "phi_rel_deg_max": phi_max,
            "n_sessions": self._n_sessions,
            "file": None,
        }

    def write(self, output_dir: Optional[Path | str]) -> dict:
        """Write the full-rate log to ``<output_dir>/pendulum_encoder.jsonl`` (when there is data) and return the
        status block for the summary. Works after :meth:`stop`."""
        status = self.status()
        if output_dir is not None and self.available and self._log:
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            path = out / JSONL_NAME
            with path.open("w", encoding="utf-8") as fh:
                for t_rx, t_us, seq, counts, ok in list(self._log):
                    fh.write(json.dumps({"t_host_ns": t_rx, "t_us": t_us, "seq": seq,
                                         "counts_unwrapped": counts, "ok": bool(ok)}) + "\n")
            status["file"] = JSONL_NAME
        return status


# -- process-wide accessor -----------------------------------------------------------------------
_SIDECAR: Optional[PendulumSidecar] = None
_SIDECAR_LOCK = threading.Lock()


def get_sidecar() -> PendulumSidecar:
    """The one sidecar every layer shares (created lazily from the environment)."""
    global _SIDECAR
    with _SIDECAR_LOCK:
        if _SIDECAR is None:
            _SIDECAR = PendulumSidecar()
        return _SIDECAR


def set_sidecar(sidecar: Optional[PendulumSidecar]) -> None:
    """Install (or, with ``None``, drop) the process-wide sidecar. Stops the previous one. Tests / tools."""
    global _SIDECAR
    with _SIDECAR_LOCK:
        old, _SIDECAR = _SIDECAR, sidecar
    if old is not None and old is not sidecar:
        old.stop(force=True)


def configure_sidecar(mode: Optional[str] = None, port: Optional[str] = None,
                      serial_factory: Optional[Callable[[str, int], Any]] = None, **kwargs) -> PendulumSidecar:
    """Replace the process-wide sidecar with one configured explicitly (a tool's own choice, e.g. ``require``).
    Must be called before the link connects."""
    sc = PendulumSidecar(mode=mode, port=port, serial_factory=serial_factory, **kwargs)
    set_sidecar(sc)
    return sc


atexit.register(lambda: _SIDECAR.stop(force=True) if _SIDECAR is not None else None)


class PendulumLinkMixin:
    """Gives a link class the sidecar lifecycle + the per-read capture. One reference per link, released once."""

    _pendulum_held: bool = False
    _pendulum_sidecar: Optional[PendulumSidecar] = None

    def _pendulum_start(self, error_cls: type = RuntimeError) -> None:
        """Start (or share) the sidecar. Call BEFORE opening any RTDE object. ``require`` -> ``error_cls``."""
        if self._pendulum_held:
            return
        sc = get_sidecar()
        try:
            sc.start()
        except PendulumEncoderUnavailableError as exc:
            raise error_cls(str(exc)) from exc
        self._pendulum_sidecar = sc
        self._pendulum_held = True

    def _pendulum_stop(self) -> None:
        if self._pendulum_held:
            self._pendulum_held = False
            sc, self._pendulum_sidecar = self._pendulum_sidecar, None
            if sc is not None:
                try:
                    sc.stop()
                except Exception:  # noqa: BLE001 - logging only, never break a stop path
                    pass

    def _pendulum_reading(self) -> Optional[PendulumReading]:
        sc = self._pendulum_sidecar
        if sc is None:
            return None
        try:
            return sc.latest_reading()
        except Exception:  # noqa: BLE001 - logging only
            return None


class PendulumHold(PendulumLinkMixin):
    """A holder for callers that have no link object (e.g. the URScript loop's bare RTDE interfaces)."""


def current_pendulum_reading() -> Optional[PendulumReading]:
    """Latest reading of the process-wide sidecar (None when it is not running). For state readers that are
    not a link class."""
    try:
        return get_sidecar().latest_reading()
    except Exception:  # noqa: BLE001 - logging only
        return None


# -- shared helpers for the link / trace / run-record layers ---------------------------------------
def add_pendulum_trace_fields(row: dict, state: Any) -> dict:
    """Add the pendulum fields from the SAME state object that supplied q/qd, if it carries a sample.
    Rows of a run without an encoder keep their previous shape."""
    reading = getattr(state, "pendulum", None)
    if reading is not None:
        row.update(reading.trace_fields())
    return row


def attach_pendulum_summary(summary: dict, output_dir: Optional[Path | str] = None) -> dict:
    """The shared run-record hook: ``summary["pendulum_encoder"]`` = the encoder block (data) or the
    ``not available (<reason>)`` statement; writes ``pendulum_encoder.jsonl``; prints the end-of-run line.
    Never raises (logging must not break a run's record)."""
    try:
        block = get_sidecar().write(output_dir)
    except Exception as exc:  # noqa: BLE001
        block = {"mode": None, "available": False, "reason": f"sidecar error: {exc!r}",
                 "message": f"pendulum encoder: not available (sidecar error: {exc!r})"}
    summary["pendulum_encoder"] = block
    try:
        if block.get("available"):
            lo, hi = block.get("phi_rel_deg_min"), block.get("phi_rel_deg_max")
            rng = "n/a" if lo is None else f"[{lo:.2f}, {hi:.2f}] deg"
            print(f"pendulum encoder: phi_rel range {rng} over {block.get('n_samples')} samples", flush=True)
        else:
            print(block.get("message"), flush=True)
    except Exception:  # noqa: BLE001
        pass
    return block
