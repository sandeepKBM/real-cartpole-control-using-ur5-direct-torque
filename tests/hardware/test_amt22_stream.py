"""AMT22 encoder stream: checksum, parsing, tracking, and the bridge's TCP fan-out.

No hardware and no serial port: the bridge is exercised over loopback TCP only.
"""

from __future__ import annotations

import importlib.util
import math
import socket
import threading
import time
from pathlib import Path

import pytest

from hardware.amt22_stream import (
    COUNTS_PER_REV,
    RAD_PER_COUNT,
    Amt22Sample,
    StreamTracker,
    checksum_ok,
    iter_tcp_lines,
    make_raw,
    parse_line,
    pos14_to_rad,
)

REPO = Path(__file__).resolve().parents[2]


def _line(t_us, seq, pos14, *, raw=None):
    raw = make_raw(pos14) if raw is None else raw
    return f"{t_us},{seq},{raw:X},{int(checksum_ok(raw))},{raw & 0x3FFF}"


def _sample(t_us, seq, pos14):
    return parse_line(_line(t_us, seq, pos14))


# ---- checksum -------------------------------------------------------------

def test_checksum_matches_bitwise_odd_parity_definition():
    # Datasheet form: K1 (bit15) = !(b13^b11^...^b1), K0 (bit14) = !(b12^b10^...^b0).
    for pos in list(range(0, COUNTS_PER_REV, 97)) + [0, 1, 2, 3, COUNTS_PER_REV - 1]:
        odd = even = 0
        for b in range(1, 14, 2):
            odd ^= (pos >> b) & 1
        for b in range(0, 14, 2):
            even ^= (pos >> b) & 1
        expected = ((odd ^ 1) << 15) | ((even ^ 1) << 14) | pos
        assert make_raw(pos) == expected
        assert checksum_ok(expected)


def test_checksum_rejects_every_single_bit_flip():
    for pos in (0, 1, 5000, COUNTS_PER_REV - 1):
        raw = make_raw(pos)
        for bit in range(16):
            assert not checksum_ok(raw ^ (1 << bit)), (pos, bit)


def test_checksum_rejects_disconnected_bus_patterns():
    assert not checksum_ok(0x0000)  # MISO pulled low
    assert not checksum_ok(0xFFFF)  # MISO floating high


# ---- parse_line -----------------------------------------------------------

def test_parse_valid_line_and_header():
    s = parse_line(_line(1234, 7, 8192) + "\r\n")
    assert s == Amt22Sample(t_us=1234, seq=7, raw=make_raw(8192), ok=True, pos14=8192)
    assert parse_line("# amt22_reader v1 fields=...") is None
    assert parse_line("   ") is None


def test_parse_bad_checksum_sample_is_returned_not_raised():
    s = parse_line("10,1,FFFF,0,16383")
    assert s is not None and s.ok is False


@pytest.mark.parametrize("text", [
    "1,2,3",                              # too few fields
    "a,1,C000,1,0",                       # non-numeric
    "1,1,1C000,1,0",                      # raw > 16 bits
    "1,1,C000,0,0",                       # ok flag disagrees with raw
    "1,1,C000,1,5",                       # pos14 disagrees with raw
])
def test_parse_rejects_malformed_or_corrupted(text):
    with pytest.raises(ValueError):
        parse_line(text)


# ---- angle conversion ------------------------------------------------------

def test_pos14_to_rad_wraps_and_zeros():
    assert pos14_to_rad(0) == 0.0
    assert pos14_to_rad(4096) == pytest.approx(math.pi / 2)
    assert pos14_to_rad(8192) == pytest.approx(-math.pi)          # inverted -> wraps to -pi
    assert pos14_to_rad(100, zero_pos14=16300) == pytest.approx(184 * RAD_PER_COUNT)


# ---- StreamTracker ----------------------------------------------------------

def test_tracker_zeroes_on_first_good_sample_and_computes_velocity():
    tr = StreamTracker()
    a = tr.update(_sample(1000, 0, 5000))
    b = tr.update(_sample(2000, 1, 5010))
    assert tr.zero_pos14 == 5000
    assert a.phi_rad == 0.0 and a.omega_radps is None
    assert b.t_s == pytest.approx(1e-3)
    assert b.omega_radps == pytest.approx(10 * RAD_PER_COUNT / 1e-3)


def test_tracker_unwraps_multi_turn_angle():
    tr = StreamTracker(zero_pos14=0)
    thetas = []
    pos = 16000
    for k in range(10):  # cross the 16383 -> 0 boundary going positive
        pos = (pos + 100) % COUNTS_PER_REV
        thetas.append(tr.update(_sample(1000 * k, k, pos)).theta_unwrapped_rad)
    # 16100 -> 616 counts across the wrap: continuous +900 counts, monotone, no 2*pi jump
    assert thetas[-1] - thetas[0] == pytest.approx(900 * RAD_PER_COUNT)
    assert all(b > a for a, b in zip(thetas, thetas[1:]))
    # and a full extra turn accumulates instead of wrapping
    for k in range(10, 10 + 164):
        pos = (pos + 100) % COUNTS_PER_REV
        thetas.append(tr.update(_sample(1000 * k, k, pos)).theta_unwrapped_rad)
    assert thetas[-1] - thetas[0] == pytest.approx((900 + 16400) * RAD_PER_COUNT)


def test_tracker_handles_micros_wraparound():
    tr = StreamTracker()
    tr.update(_sample(2**32 - 500, 0, 100))
    b = tr.update(_sample(500, 1, 100))
    assert b.t_s == pytest.approx(1000e-6)


def test_tracker_counts_seq_gaps_and_checksum_failures():
    tr = StreamTracker()
    tr.update(_sample(0, 0, 100))
    assert tr.update(parse_line("1000,1,FFFF,0,16383")) is None
    g = tr.update(_sample(5000, 5, 100))
    assert g.seq_gap == 3
    assert tr.n_lost == 3 and tr.n_bad_checksum == 1 and tr.n_ok == 2


def test_tracker_detects_14_bit_resolution():
    tr = StreamTracker()
    tr.update(_sample(0, 0, 4))      # low 2 bits zero: consistent with 12-bit
    assert not tr.low2_nonzero_seen
    tr.update(_sample(1000, 1, 5))   # low bit set: must be 14-bit
    assert tr.low2_nonzero_seen


# ---- bridge fan-out + reader over loopback TCP ------------------------------

def _load_bridge():
    spec = importlib.util.spec_from_file_location("amt22_serial_bridge", REPO / "tools" / "amt22_serial_bridge.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bridge_broadcasts_lines_that_iter_tcp_lines_parses():
    bridge = _load_bridge()
    bc = bridge.LineBroadcaster("127.0.0.1", 0)  # ephemeral port
    received: list[str] = []

    def reader():
        for ln in iter_tcp_lines("127.0.0.1", bc.port, timeout_s=3.0):
            received.append(ln)
            if len(received) == 3:
                return

    th = threading.Thread(target=reader)
    th.start()
    deadline = time.monotonic() + 3.0
    while bc.n_clients == 0 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert bc.n_clients == 1
    payload = ["# header", _line(1000, 0, 42), _line(2000, 1, 43)]
    # split one line across two writes, as a serial read could
    data = ("\r\n".join(payload) + "\r\n").encode()
    bc.send(data[:20])
    bc.send(data[20:])
    th.join(timeout=3.0)
    bc.close()
    assert received == payload
    assert parse_line(received[2]).pos14 == 43


def test_bridge_angle_text_absolute_and_from_hanging():
    bridge = _load_bridge()
    # values from the 2026-11-18 bench log
    assert bridge.angle_text(b"318822228,317479,903C,1,4156\r\n") == "angle=  91.32 deg (absolute)"
    assert bridge.angle_text(b"1,2,C000,1,0\n") == "angle=   0.00 deg (absolute)"
    assert bridge.angle_text(b"1,2,C000,1,0\n", zero_pos14=4096) == "angle=  -90.00 deg (from hanging)"
    assert bridge.angle_text(b"1,2,X,1,12288\n", zero_pos14=4096) == "angle= -180.00 deg (from hanging)"
    assert "not answering" in bridge.angle_text(b"334822228,333479,0,0,0\n")
    assert bridge.angle_text(b"# header\n") == "angle=     n/a"
    # consistent with the host-side converter
    from hardware.amt22_stream import pos14_to_rad
    assert math.degrees(pos14_to_rad(0, zero_pos14=4096)) == pytest.approx(-90.0)


def test_bridge_drops_dead_client_without_raising():
    bridge = _load_bridge()
    bc = bridge.LineBroadcaster("127.0.0.1", 0)
    c = socket.create_connection(("127.0.0.1", bc.port))
    deadline = time.monotonic() + 3.0
    while bc.n_clients == 0 and time.monotonic() < deadline:
        time.sleep(0.01)
    c.close()
    for _ in range(50):  # a closed peer errors on a later send
        bc.send(b"x" * 1024 + b"\n")
        if bc.n_clients == 0:
            break
        time.sleep(0.01)
    assert bc.n_clients == 0
    bc.close()
