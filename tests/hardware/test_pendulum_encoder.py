"""Tests for hardware.pendulum_encoder (fake ports only; no real serial/TCP/RTDE)."""
from __future__ import annotations

import queue
import threading
import time

import pytest

from controller_core.cartpole.real_contracts import SENSOR_TRIP_PREFIX, EncoderSample
from hardware.amt22_stream import make_raw
from hardware.pendulum_encoder import (
    PendulumEncoderReader,
    PendulumSensorLimits,
    PendulumSensorMonitor,
)

MS = 1_000_000


def line(seq, pos14, t_us=None, bad=False):
    t_us = seq * 1000 if t_us is None else t_us
    raw = make_raw(pos14)
    if bad:
        raw ^= 0x4000  # flip a check bit
    ok = 0 if bad else 1
    return f"{t_us},{seq},{raw:X},{ok},{raw & 0x3FFF}\n".encode()


class FakePort:
    def __init__(self, lines=(), raise_after=None):
        self.q: queue.Queue = queue.Queue()
        for l in lines:
            self.q.put(l)
        self.writes = []
        self.closed = False
        self.raise_after = raise_after
        self.n = 0

    def feed(self, l):
        self.q.put(l)

    def readline(self):
        if self.raise_after is not None and self.n >= self.raise_after:
            raise OSError("device unplugged")
        try:
            l = self.q.get(timeout=0.02)
        except queue.Empty:
            return b""
        self.n += 1
        return l

    def write(self, data):
        self.writes.append(data)

    def close(self):
        self.closed = True


def run_reader(lines, **kw):
    port = FakePort(lines, **kw)
    r = PendulumEncoderReader(port="fake", serial_factory=lambda p, b: port)
    r.start()
    return r, port


def wait_for(cond, t=3.0):
    t0 = time.time()
    while time.time() - t0 < t:
        if cond():
            return True
        time.sleep(0.002)
    return False


def test_parse_publish_and_unwrap_seam_both_directions():
    pos = [16380, 16383, 2, 5, 3, 16382, 16379]
    r, port = run_reader([line(i, p) for i, p in enumerate(pos)])
    assert wait_for(lambda: r.n_ok == len(pos))
    s = r.drain()
    r.close()
    c = [x.counts_unwrapped for x in s]
    assert c == [16380, 16383, 16386, 16389, 16387, 16382, 16379]
    assert all(abs(b - a) <= 5 for a, b in zip(c, c[1:]))
    assert c[2] > 16383 and c[-1] < c[2]  # crossed up through the seam, came back down
    assert r.stats()["reader_error"] is None


def test_micros_wrap_and_latest():
    r, _ = run_reader([line(0, 100, t_us=(1 << 32) - 500), line(1, 101, t_us=500)])
    assert wait_for(lambda: r.n_ok == 2)
    s = r.drain()
    r.close()
    assert s[1].t_ard_us - s[0].t_ard_us == 1000
    assert r.latest() is s[1]


def test_checksum_fail_counted_not_published_and_lost_counted():
    r, _ = run_reader([line(0, 10), line(1, 11, bad=True), line(2, 12), line(5, 13)])
    assert wait_for(lambda: r.n_ok == 3)
    s = r.drain()
    r.close()
    st = r.stats()
    assert st["n_bad_checksum"] == 1 and st["n_lost"] == 2
    assert [x.seq for x in s] == [0, 2, 5]


def test_malformed_counted():
    r, _ = run_reader([b"garbage\n", b"# header\n", line(0, 1)])
    assert wait_for(lambda: r.n_ok == 1)
    r.close()
    assert r.stats()["n_malformed"] == 1


def test_read_only_zero_writes():
    r, port = run_reader([line(i, i) for i in range(50)])
    assert wait_for(lambda: r.n_ok == 50)
    r.close()
    assert port.writes == [] and port.closed


def test_drain_returns_each_sample_exactly_once():
    port = FakePort()
    r = PendulumEncoderReader(port="f", serial_factory=lambda p, b: port)
    r.start()
    got, n = [], 3000
    for i in range(n):
        port.feed(line(i, i % 16384))
        if i % 100 == 0:
            got += r.drain()
    assert wait_for(lambda: r.n_ok == n)
    got += r.drain()
    r.close()
    assert [x.seq for x in got] == list(range(n))


def test_reader_exception_trips_monitor():
    r, _ = run_reader([line(0, 1)], raise_after=1)
    assert wait_for(lambda: not r.reader_alive)
    st = r.stats()
    assert st["reader_error"] and "unplugged" in st["reader_error"]
    m = PendulumSensorMonitor()
    reason = m.record(r.latest(), time.monotonic_ns(), st)
    r.close()
    assert reason and reason.startswith(SENSOR_TRIP_PREFIX)


# ---- monitor table ---------------------------------------------------------
def good_stats(**kw):
    d = dict(n_ok=100, n_bad_checksum=0, n_lost=0, n_malformed=0, reader_alive=True, reader_error=None)
    d.update(kw)
    return d


def smp(seq, now, age_ms=0.5, counts=1000, t_ard=None):
    return EncoderSample(seq, seq * 1000 if t_ard is None else t_ard, int(now - age_ms * MS), counts % 16384, counts)


def test_monitor_ok_baseline():
    m = PendulumSensorMonitor()
    now = 10 * MS
    for i in range(50):
        now += 2 * MS
        assert m.record(smp(i, now), now, good_stats(n_ok=i + 1)) is None


def test_age_single_trip_and_below_threshold():
    m = PendulumSensorMonitor()
    assert m.record(smp(1, 10 * MS, age_ms=4.9), 10 * MS, good_stats()) is None
    m2 = PendulumSensorMonitor()
    r = m2.record(smp(1, 10 * MS, age_ms=5.5), 10 * MS, good_stats())
    assert r and r.startswith(SENSOR_TRIP_PREFIX) and "age" in r


def test_age_soft_three_consecutive():
    m = PendulumSensorMonitor()
    now = 10 * MS
    assert m.record(smp(1, now, 3.5), now, good_stats()) is None
    now += 2 * MS
    assert m.record(smp(2, now, 3.5), now, good_stats()) is None
    now += 2 * MS
    assert m.record(smp(3, now, 3.5), now, good_stats()) is not None
    m = PendulumSensorMonitor()
    now = 10 * MS
    for i, a in enumerate([3.5, 3.5, 1.0, 3.5, 3.5, 1.0]):
        now += 2 * MS
        assert m.record(smp(i, now, a), now, good_stats()) is None


def test_no_new_seq_trip():
    m = PendulumSensorMonitor()
    s = smp(1, 10 * MS)
    assert m.record(s, 10 * MS, good_stats()) is None
    s2 = EncoderSample(1, 1000, 19 * MS, 1000, 1000)  # same seq, fresh stamp
    assert m.record(s2, 19 * MS, good_stats()) is None  # 9 ms: below
    r = m.record(s2, 21 * MS, good_stats())
    assert r and "sequence" in r


def test_fault_window():
    m = PendulumSensorMonitor()
    now = 10 * MS
    m.record(smp(1, now), now, good_stats(n_ok=100))
    now += 2 * MS
    # 2 isolated faults tolerated
    assert m.record(smp(2, now), now, good_stats(n_ok=101, n_bad_checksum=1, n_lost=1)) is None
    now += 2 * MS
    r = m.record(smp(3, now), now, good_stats(n_ok=102, n_bad_checksum=2, n_lost=1))
    assert r and "faults" in r


def test_fault_window_slides_out():
    m = PendulumSensorMonitor()
    now = 10 * MS
    n_ok = 100
    m.record(smp(0, now), now, good_stats(n_ok=n_ok))
    for k in range(5):  # one fault every 20 samples never trips
        for j in range(20):
            n_ok += 1
            now += 2 * MS
            assert m.record(smp(n_ok, now), now, good_stats(n_ok=n_ok, n_bad_checksum=k)) is None


def test_jump_trip_and_below():
    m = PendulumSensorMonitor()
    now = 10 * MS
    assert m.record(smp(1, now, counts=1000, t_ard=1000), now, good_stats()) is None
    now += 2 * MS
    # 100 counts / 1 ms = 0.0383 rad/ms = 38 rad/s: ok
    assert m.record(smp(2, now, counts=1100, t_ard=2000), now, good_stats()) is None
    now += 2 * MS
    r = m.record(smp(3, now, counts=1200 + 100, t_ard=3000), now, good_stats())  # 200 counts/ms = 77 rad/s
    assert r and "jump" in r


def test_reader_dead_trips():
    m = PendulumSensorMonitor()
    assert m.record(smp(1, 10 * MS), 10 * MS, good_stats(reader_alive=False)) is not None
    m = PendulumSensorMonitor()
    assert m.record(smp(1, 10 * MS), 10 * MS, good_stats(reader_error="boom")) is not None


def test_none_sample_startup_grace_and_stale():
    m = PendulumSensorMonitor()
    assert m.record(None, 0, good_stats()) is None
    assert m.record(None, 400 * MS, good_stats()) is None
    r = m.record(None, 600 * MS, good_stats())
    assert r and "grace" in r
    m = PendulumSensorMonitor()
    assert m.record(smp(1, 10 * MS), 10 * MS, good_stats()) is None
    assert m.record(None, 15 * MS, good_stats()) is None
    assert m.record(None, 25 * MS, good_stats()) is not None


def test_disarmed_logs_only_and_armed_latches():
    m = PendulumSensorMonitor(armed=False)
    assert m.record(smp(1, 10 * MS, age_ms=9), 10 * MS, good_stats()) is None
    assert m.last_reason and m.last_reason.startswith(SENSOR_TRIP_PREFIX)
    m = PendulumSensorMonitor(armed=True)
    r = m.record(smp(1, 10 * MS, age_ms=9), 10 * MS, good_stats())
    assert r
    now = 12 * MS
    assert m.record(smp(2, now), now, good_stats()) == r  # latched


def test_custom_limits():
    m = PendulumSensorMonitor(PendulumSensorLimits(max_age_ms=20.0, soft_age_ms=20.0))
    assert m.record(smp(1, 30 * MS, age_ms=10), 30 * MS, good_stats()) is None


# ---- LOADED test: production setting ---------------------------------------
def _loop_500hz(duration_s, work):
    period = 2 * MS
    late, cost = [], []
    t_next = time.monotonic_ns() + period
    end = t_next + int(duration_s * 1e9)
    while t_next < end:
        while True:
            now = time.monotonic_ns()
            if now >= t_next:
                break
            if t_next - now > 300_000:
                time.sleep(0.0002)
        late.append((now - t_next) / 1e6)
        t0 = time.perf_counter_ns()
        work()
        cost.append((time.perf_counter_ns() - t0) / 1e3)
        t_next += period
    return late, cost


def _p99(v):
    v = sorted(v)
    return v[int(0.99 * (len(v) - 1))]


def test_loaded_1khz_reader_does_not_hurt_500hz_loop():
    base_late, _ = _loop_500hz(2.0, lambda: None)

    port = FakePort()
    r = PendulumEncoderReader(port="f", serial_factory=lambda p, b: port)
    r.start()
    stop = threading.Event()

    def writer():
        i = 0
        t_next = time.monotonic_ns()
        while not stop.is_set():
            port.feed(line(i % (1 << 31), (i * 3) % 16384, t_us=(i * 1000) % (1 << 32)))
            i += 1
            t_next += MS
            while time.monotonic_ns() < t_next and not stop.is_set():
                time.sleep(0.0002)

    w = threading.Thread(target=writer, daemon=True)
    w.start()
    assert wait_for(lambda: r.latest() is not None)
    mon = PendulumSensorMonitor(PendulumSensorLimits(max_rate_radps=1e9), armed=False)

    def work():
        mon.record(r.latest(), time.monotonic_ns(), r.stats())

    late, cost = _loop_500hz(2.0, work)
    stop.set()
    w.join(1)
    r.close()
    assert r.n_ok > 1500, "reader must have kept up with ~1 kHz"
    assert _p99(late) <= _p99(base_late) + 0.5, (_p99(late), _p99(base_late))
    assert _p99(cost) < 50.0, _p99(cost)


# ---------------------------------------------------------------- Arduino reset mid-run (review item 1)
def test_reader_offsets_t_ard_across_arduino_reset_and_counts_it():
    lines = [line(i, 100 + i, t_us=5_000_000 + i * 1000) for i in range(10)]
    lines += [line(i, 110 + i, t_us=2000 + i * 1000) for i in range(10)]  # seq and t restart near 0
    r, _ = run_reader(lines)
    assert wait_for(lambda: r.n_ok == 20)
    s = r.drain()
    r.close()
    assert r.n_resets == 1
    t = [x.t_ard_us for x in s]
    assert all(b > a for a, b in zip(t, t[1:])), "t_ard_us must stay strictly monotone across a reset"
    assert r.reset_log and r.reset_log[0]["t_offset_us"] != 0


def test_monitor_trips_when_n_resets_increases():
    m = PendulumSensorMonitor()
    now = 10 * MS
    for i in range(5):
        now += 2 * MS
        assert m.record(smp(i, now), now, good_stats(n_ok=i + 1)) is None
    now += 2 * MS
    st = good_stats(n_ok=6)
    st["n_resets"] = 1
    r = m.record(smp(5, now), now, st)
    assert r and r.startswith(SENSOR_TRIP_PREFIX) and "reset" in r


def test_monitor_trips_on_new_seq_with_non_advancing_t_ard():
    m = PendulumSensorMonitor()
    now = 10 * MS
    for i in range(5):
        now += 2 * MS
        assert m.record(smp(i, now), now, good_stats(n_ok=i + 1)) is None
    now += 2 * MS
    r = m.record(smp(5, now, t_ard=2000), now, good_stats(n_ok=6))  # new seq, clock went back
    assert r and r.startswith(SENSOR_TRIP_PREFIX) and "advance" in r


def _fake_list_ports(monkeypatch, ports):
    import sys
    import types

    serial_mod = types.ModuleType("serial")
    tools_mod = types.ModuleType("serial.tools")
    lp_mod = types.ModuleType("serial.tools.list_ports")
    lp_mod.comports = lambda: [types.SimpleNamespace(device=d, vid=v, pid=p) for d, v, p in ports]
    tools_mod.list_ports = lp_mod
    serial_mod.tools = tools_mod
    monkeypatch.setitem(sys.modules, "serial", serial_mod)
    monkeypatch.setitem(sys.modules, "serial.tools", tools_mod)
    monkeypatch.setitem(sys.modules, "serial.tools.list_ports", lp_mod)


def test_discover_port_accepts_tinyusb_and_hwcdc_ids_and_rejects_ambiguity(monkeypatch):
    import pytest

    from hardware.pendulum_encoder import discover_port

    _fake_list_ports(monkeypatch, [("/dev/ttyACM0", 0x303A, 0x1001), ("/dev/ttyS0", None, None)])
    assert discover_port() == "/dev/ttyACM0"
    _fake_list_ports(monkeypatch, [("/dev/ttyACM1", 0x2341, 0x0070)])
    assert discover_port() == "/dev/ttyACM1"
    _fake_list_ports(monkeypatch, [("/dev/ttyACM0", 0x303A, 0x1001), ("/dev/ttyACM1", 0x2341, 0x0070)])
    with pytest.raises(RuntimeError, match="found 2"):
        discover_port()
    _fake_list_ports(monkeypatch, [("/dev/ttyUSB0", 0x1A86, 0x7523)])
    with pytest.raises(RuntimeError, match="found 0"):
        discover_port()
