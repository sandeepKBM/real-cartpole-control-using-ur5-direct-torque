#!/usr/bin/env python3
"""Check the pendulum encoder USB-serial read path (run on the RTDE host).

NEVER touches the robot: no RTDE, no control interface. It only reads the
Arduino's serial stream (read-only; nothing is written to the port).

    python tools/pendulum_encoder_check.py --duration-s 10 --log enc.jsonl
    python tools/pendulum_encoder_check.py --port /dev/ttyACM0
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from controller_core.cartpole.real_contracts import RAD_PER_COUNT  # noqa: E402
from hardware.pendulum_encoder import DEFAULT_BAUDRATE, PendulumEncoderReader  # noqa: E402
from hardware.timing import monotonic_ns  # noqa: E402


def _pct(v, p):
    if not v:
        return float("nan")
    v = sorted(v)
    return v[min(len(v) - 1, int(round(p / 100.0 * (len(v) - 1))))]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default=None, help="serial device (default: auto-detect USB 2341:0070 or 303a:1001)")
    ap.add_argument("--baudrate", type=int, default=DEFAULT_BAUDRATE)
    ap.add_argument("--duration-s", type=float, default=10.0)
    ap.add_argument("--print-hz", type=float, default=5.0)
    ap.add_argument("--log", type=Path, default=None, help="JSONL: every sample")
    args = ap.parse_args(argv)

    print("pendulum_encoder_check: READ-ONLY serial check. This never touches the robot.")
    reader = PendulumEncoderReader(port=args.port, baudrate=args.baudrate)
    reader.start()
    log = args.log.open("w", encoding="utf-8") if args.log else None
    rx, ages, first_counts = [], [], None
    prev_rx = None
    t0 = time.monotonic()
    next_print = t0
    try:
        while time.monotonic() - t0 < args.duration_s and reader.reader_alive:
            time.sleep(0.005)
            for s in reader.drain():
                if first_counts is None:
                    first_counts = s.counts_unwrapped
                if prev_rx is not None:
                    rx.append((s.t_rx_ns - prev_rx) * 1e-6)
                prev_rx = s.t_rx_ns
                if log is not None:
                    log.write(json.dumps({"seq": s.seq, "t_ard_us": s.t_ard_us, "t_rx_ns": s.t_rx_ns,
                                          "pos14": s.pos14, "counts_unwrapped": s.counts_unwrapped}) + "\n")
            cur = reader.latest()
            if cur is not None:
                ages.append((monotonic_ns() - cur.t_rx_ns) * 1e-6)
                if time.monotonic() >= next_print:
                    deg = math.degrees(cur.counts_unwrapped * RAD_PER_COUNT)
                    print(f"seq={cur.seq}  pos14={cur.pos14:5d}  angle={deg:+9.2f} deg (raw, unzeroed)")
                    next_print = time.monotonic() + 1.0 / args.print_hz
    except KeyboardInterrupt:
        pass
    finally:
        reader.close()
        if log is not None:
            log.close()
    st = reader.stats()
    print("---- summary")
    for k, v in st.items():
        print(f"{k:16s} {v}")
    if rx:
        print(f"rx period ms  p50 {_pct(rx,50):.3f}  p99 {_pct(rx,99):.3f}  p99.9 {_pct(rx,99.9):.3f}  max {max(rx):.3f}")
    if ages:
        print(f"age ms        p50 {_pct(ages,50):.3f}  p99 {_pct(ages,99):.3f}  max {max(ages):.3f}")
    return 0 if st["n_ok"] and st["reader_error"] is None else 1


if __name__ == "__main__":
    sys.exit(main())
