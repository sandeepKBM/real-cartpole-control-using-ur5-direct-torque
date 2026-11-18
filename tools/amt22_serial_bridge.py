#!/usr/bin/env python3
"""Serial -> localhost TCP bridge for the AMT22 encoder Arduino (runs on the LAPTOP).

Standalone: needs only Python 3.8+ and ``pip install pyserial``. No repo imports,
so you can copy this single file to Windows.

    python amt22_serial_bridge.py --list
    python amt22_serial_bridge.py --port COM5
    python amt22_serial_bridge.py --port COM5 --log encoder_log.csv

It reads lines from the Arduino and re-sends every line, unchanged, to every
client connected to 127.0.0.1:<tcp-port> (default 47022). With
``RemoteForward 47022 localhost:47022`` in your laptop's ~/.ssh/config, the
same port appears on the remote host, where ``tools/amt22_stream_reader.py``
reads it.

Opening the serial port RESETS the Uno (DTR); the first ~0.3 s is the boot
delay and a '#' header line. The bridge only reads -- it never writes to the
Arduino.
"""

from __future__ import annotations

import argparse
import socket
import sys
import threading
import time


class LineBroadcaster:
    """Accepts TCP clients on a background thread; send() fans a line out to all."""

    def __init__(self, bind: str, port: int) -> None:
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind((bind, port))
        self._srv.listen(4)
        self.port = self._srv.getsockname()[1]
        self._clients: list[socket.socket] = []
        self._lock = threading.Lock()
        self._closed = False
        threading.Thread(target=self._accept_loop, daemon=True).start()

    def _accept_loop(self) -> None:
        while not self._closed:
            try:
                conn, addr = self._srv.accept()
            except OSError:
                return
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.settimeout(0.5)  # a stalled client is dropped, never blocks the serial read
            with self._lock:
                self._clients.append(conn)
            print(f"[bridge] client connected from {addr}", file=sys.stderr)

    @property
    def n_clients(self) -> int:
        with self._lock:
            return len(self._clients)

    def send(self, data: bytes) -> None:
        with self._lock:
            alive = []
            for c in self._clients:
                try:
                    c.sendall(data)
                    alive.append(c)
                except OSError:
                    c.close()
                    print("[bridge] client dropped", file=sys.stderr)
            self._clients = alive

    def close(self) -> None:
        self._closed = True
        self._srv.close()
        with self._lock:
            for c in self._clients:
                c.close()
            self._clients = []


COUNTS_PER_REV = 16384  # AMT22 14-bit field (a 12-bit part leaves the low 2 bits zero)


def angle_text(line: bytes, zero_pos14: int | None = None) -> str:
    """Human-readable angle for one stream line, for the status display only.

    Without a zero: absolute encoder angle in [0, 360) deg. With ``zero_pos14``
    (the count when hanging still): angle from hanging, wrapped to [-180, 180).
    """
    fields = line.strip().split(b",")
    if len(fields) != 5:
        return "angle=     n/a"
    if fields[3] != b"1":
        return "angle=     --- (encoder not answering)"
    try:
        pos = int(fields[4])
    except ValueError:
        return "angle=     n/a"
    if zero_pos14 is None:
        return f"angle={pos * 360.0 / COUNTS_PER_REV:7.2f} deg (absolute)"
    rel = ((pos - zero_pos14) * 360.0 / COUNTS_PER_REV + 180.0) % 360.0 - 180.0
    return f"angle={rel:+8.2f} deg (from hanging)"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", action="store_true", help="list serial ports and exit")
    p.add_argument("--port", help="serial port, e.g. COM5 (Windows) or /dev/ttyACM0")
    p.add_argument("--baud", type=int, default=1000000, help="must match the sketch (default 1000000)")
    p.add_argument("--bind", default="127.0.0.1", help="TCP bind address (keep localhost)")
    p.add_argument("--tcp-port", type=int, default=5760,
                   help="laptop-side port (default 5760; tunnel: ssh -N -R 47022:127.0.0.1:5760 ...)")
    p.add_argument("--log", help="optional: also append every line to this CSV file")
    p.add_argument("--status-every-s", type=float, default=0.5)
    p.add_argument("--zero-pos14", type=int, default=None,
                   help="encoder count when hanging still; status then shows angle from hanging")
    args = p.parse_args(argv)

    try:
        import serial
        import serial.tools.list_ports
    except ImportError:
        print("pyserial missing: run  pip install pyserial", file=sys.stderr)
        return 2

    if args.list:
        for info in serial.tools.list_ports.comports():
            print(f"{info.device:10s} {info.description}  [{info.hwid}]")
        return 0
    if not args.port:
        p.error("--port is required (use --list to find it)")

    bc = LineBroadcaster(args.bind, args.tcp_port)
    log = open(args.log, "a", buffering=1) if args.log else None
    print(f"[bridge] {args.port}@{args.baud} -> tcp {args.bind}:{bc.port}  (Ctrl+C to stop)", file=sys.stderr)
    n_lines = n_bad = 0
    last_status = time.monotonic()
    last_line = b""
    try:
        with serial.Serial(args.port, args.baud, timeout=1.0) as ser:
            while True:
                line = ser.readline()
                if not line:
                    print("[bridge] no data for 1 s (sketch uploaded? baud matches?)", file=sys.stderr)
                    continue
                if not line.endswith(b"\n"):
                    continue  # partial line at timeout; drop it
                bc.send(line)
                if log is not None:
                    log.write(line.decode("ascii", errors="replace").rstrip("\r\n") + "\n")
                if line.startswith(b"#"):
                    print(f"[bridge] header: {line.decode(errors='replace').strip()}", file=sys.stderr)
                else:
                    n_lines += 1
                    fields = line.split(b",")
                    if len(fields) == 5 and fields[3] == b"0":
                        n_bad += 1
                    last_line = line
                now = time.monotonic()
                if now - last_status >= args.status_every_s:
                    rate = n_lines / (now - last_status)
                    print(f"[bridge] {angle_text(last_line, args.zero_pos14)}  |  {rate:6.1f} lines/s  "
                          f"bad_checksum={n_bad}  clients={bc.n_clients}  "
                          f"last={last_line.decode(errors='replace').strip()}", file=sys.stderr)
                    n_lines = n_bad = 0
                    last_status = now
    except KeyboardInterrupt:
        pass
    finally:
        bc.close()
        if log is not None:
            log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
