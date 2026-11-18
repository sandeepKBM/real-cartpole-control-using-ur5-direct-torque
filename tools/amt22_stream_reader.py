#!/usr/bin/env python3
"""Read the AMT22 pendulum-encoder stream on the remote host (via the SSH tunnel).

Read-only: it connects to a localhost TCP port that the laptop's
``tools/amt22_serial_bridge.py`` feeds through ``RemoteForward``. It never
writes to the encoder or the Arduino.

    python tools/amt22_stream_reader.py                     # live print, Ctrl+C to stop
    python tools/amt22_stream_reader.py --duration 10 --log enc.jsonl

The zero is the first good sample unless --zero-pos14 is given, so let the
pendulum hang still when you start it (phi = 0 hanging, |phi| = pi inverted).
Prints a summary at the end: rate, period jitter, drops, checksum failures,
and whether the encoder is 14-bit (low 2 bits ever nonzero).
"""

from __future__ import annotations

import argparse
import json
import math
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hardware.amt22_stream import (  # noqa: E402
    DEFAULT_TCP_PORT,
    StreamTracker,
    iter_tcp_lines,
    parse_line,
)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=DEFAULT_TCP_PORT)
    p.add_argument("--duration", type=float, default=0.0, help="seconds; 0 = until Ctrl+C")
    p.add_argument("--zero-pos14", type=int, default=None, help="hanging zero in counts (default: first sample)")
    p.add_argument("--log", help="optional JSONL output, one record per good sample")
    p.add_argument("--print-every-s", type=float, default=0.25)
    args = p.parse_args(argv)

    tr = StreamTracker(zero_pos14=args.zero_pos14)
    log = open(args.log, "w", buffering=1) if args.log else None
    n_malformed = 0
    periods: list[float] = []
    last_t = None
    last = None
    t_wall0 = time.monotonic()
    next_print = t_wall0
    try:
        for line in iter_tcp_lines(args.host, args.port):
            try:
                s = parse_line(line)
            except ValueError:
                n_malformed += 1
                continue
            if s is None:
                if line.startswith("#"):
                    print(line, file=sys.stderr)
                continue
            ts = tr.update(s)
            if ts is None:  # checksum failed (e.g. encoder not connected): still honor status/duration
                now = time.monotonic()
                if now >= next_print:
                    print(f"seq={s.seq}  raw={s.raw:04X}  CHECKSUM FAIL  ok={tr.n_ok}  "
                          f"bad={tr.n_bad_checksum}  lost={tr.n_lost}")
                    next_print = now + args.print_every_s
                if args.duration and now - t_wall0 >= args.duration:
                    break
                continue
            if last_t is not None and ts.seq_gap == 0:
                periods.append(ts.t_s - last_t)
            last_t = ts.t_s
            last = ts
            if log is not None:
                log.write(json.dumps({"t_s": ts.t_s, "seq": ts.seq, "pos14": s.pos14,
                                      "phi_rad": ts.phi_rad, "theta_unwrapped_rad": ts.theta_unwrapped_rad,
                                      "omega_radps": ts.omega_radps, "seq_gap": ts.seq_gap}) + "\n")
            now = time.monotonic()
            if now >= next_print:
                om = "   n/a" if ts.omega_radps is None else f"{ts.omega_radps:+7.2f}"
                print(f"t={ts.t_s:8.3f}s  phi={math.degrees(ts.phi_rad):+8.2f} deg  omega={om} rad/s  "
                      f"pos14={s.pos14:5d}  lost={tr.n_lost}  bad={tr.n_bad_checksum}")
                next_print = now + args.print_every_s
            if args.duration and now - t_wall0 >= args.duration:
                break
    except (ConnectionRefusedError, socket.timeout, OSError) as exc:
        print(f"stream error: {exc!r}  (bridge running on the laptop? RemoteForward active?)", file=sys.stderr)
    except KeyboardInterrupt:
        pass
    finally:
        if log is not None:
            log.close()

    print("---- summary")
    print(f"good samples      {tr.n_ok}")
    print(f"checksum failures {tr.n_bad_checksum}")
    print(f"lost lines (seq)  {tr.n_lost}")
    print(f"malformed lines   {n_malformed}")
    if periods:
        periods.sort()
        mean = sum(periods) / len(periods)
        print(f"period mean {mean*1e3:.3f} ms ({1/mean:.1f} Hz)  "
              f"p99 {periods[int(0.99*(len(periods)-1))]*1e3:.3f} ms  max {periods[-1]*1e3:.3f} ms")
    print(f"zero_pos14        {tr.zero_pos14}")
    print(f"resolution        {'14-bit (low bits seen)' if tr.low2_nonzero_seen else 'low 2 bits always 0 so far (12-bit, or not moved yet)'}")
    if last is not None:
        print(f"last phi          {math.degrees(last.phi_rad):+.2f} deg")
    return 0 if tr.n_ok else 1


if __name__ == "__main__":
    sys.exit(main())
