# Pendulum encoder (AMT22) — bring-up runbook

Read-only angle sensing for the real pendulum hinge. Brought up 2026-11-18.

```
AMT22 --SPI--> Arduino Nano ESP32 --USB CDC--> amt22_serial_bridge.py (Windows laptop, 127.0.0.1:5760)
      --ssh -R 47022:127.0.0.1:5760--> westeros 127.0.0.1:47022 --> amt22_stream_reader.py / hardware.amt22_stream
```

Nothing in this chain writes to the encoder (the AMT22 set-zero command, which writes its
non-volatile memory, is never sent) or drives anything.

## Hardware

| item | value |
|---|---|
| encoder | CUI / Same Sky AMT22 family (AMT222B per the CAD model), **14-bit confirmed** on the bench (low bits toggle) -> 16384 counts/rev, 0.022 deg/count |
| MCU | **Arduino Nano ESP32** (USB `2341:0070`, ESP32-S3) — not an Uno. Signal pins are **3.3 V only** |
| SPI | mode 0, 500 kHz, 3 us inter-byte gaps; pins D13 SCK, D11 MOSI, D12 MISO, D10 /CS |
| AMT22 cable | 1 +5V, 2 SCLK, 3 MOSI, 4 GND, 5 MISO, 6 /CS (verify against the cable label) |

**OPEN — supply voltage.** The standard AMT22 is a 5 V part; the Nano ESP32 GPIOs are not 5 V
tolerant. Powering the encoder from VBUS/5V with MISO wired straight to D12 drives ~5 V into a
3.3 V pin. Either power it from 3V3 (only if the label's part number is a 3.3 V variant, or
accepting out-of-spec supply) or put a 3.3 V <-> 5 V level shifter on the four signal lines.
As of 2026-11-18 the bench wiring's supply pin was not recorded.

## Files

| path | runs on | role |
|---|---|---|
| `hardware/arduino/amt22_reader/amt22_reader.ino` | Nano ESP32 | 1 kHz fixed-rate read, prints `t_us,seq,raw_hex,ok,pos14` |
| `tools/amt22_serial_bridge.py` | laptop (standalone, `pyserial`) | serial -> localhost TCP fan-out; never writes to the board |
| `hardware/amt22_stream.py` | westeros | parse + checksum re-verify, micros()/angle unwrap, drop/fail counters, TCP line reader |
| `tools/amt22_stream_reader.py` | westeros | live print, JSONL log, end-of-run summary |
| `tests/hardware/test_amt22_stream.py` | — | checksum vs datasheet definition, parser, tracker, bridge fan-out over loopback |

Line format: `t_us` = Arduino `micros()` (uint32, wraps ~71.6 min; unwrapped on host), `seq`
counts every sample (gaps = lost lines), `ok` = AMT22 check bits verify, `pos14 = raw & 0x3FFF`.
`angle = pos14/16384*2pi` is correct for 12- and 14-bit parts alike.

## Bring-up steps

1. **Flash**: Arduino IDE 2.x, board "Arduino Nano ESP32" (package "Arduino ESP32 Boards"),
   upload `amt22_reader.ino` (DFU; double-tap RESET if it hangs). Press RESET once after upload.
2. **Check**: Serial Monitor (baud irrelevant on native USB). Encoder unplugged -> lines end
   `,0,16383` / `,0,0` (both correctly rejected). Plugged -> `ok=1`. Close the monitor.
3. **Bridge** (laptop PowerShell 1):
   `py -m pip install pyserial` then `py amt22_serial_bridge.py --list`, and
   `py amt22_serial_bridge.py --port COM7` (laptop port defaults to 5760) -> ~1000 lines/s and
   the live angle every 0.5 s (absolute 0-360 deg; add `--zero-pos14 <count when hanging>` for
   degrees from hanging).
4. **Tunnel** (laptop PowerShell 2): `ssh -N -R 47022:127.0.0.1:5760 ss5772@westeros.cs.rutgers.edu`
   — silent by design; leave open. Check on westeros: `ss -ltn | grep 47022`.
5. **Read** (westeros, pendulum hanging still — the first good sample becomes `phi = 0`):
   `python tools/amt22_stream_reader.py --duration 10 --log enc.jsonl`.

Laptop deliverables (sketch, bridge, README, manifest):
`/common/users/ss5772/downloads/real_Cartpole/2026-11-18_amt22_encoder/`.

## Bring-up record 2026-11-18 (encoder connected, rod turned by hand)

| metric | value |
|---|---|
| good samples / 10 s | 9910 |
| checksum failures, lost lines, malformed | 0, 0, 0 |
| sample period (Arduino clock) | mean 1.000 ms, p99 1.001 ms, max 1.002 ms |
| resolution | 14-bit |
| hand rotation | 0 -> +88.2 deg, tracked smoothly, steady when held |

Also verified offline: the sketch's checksum routine (compiled with g++) accepts exactly the
same 16384 words as the Python one; a pty-fed end-to-end run (fake Arduino -> real bridge ->
TCP -> real reader) detected a planted checksum failure and a planted dropped line.

## Limits and gotchas

- **Not a control-loop sensor path.** The laptop -> SSH -> westeros hop adds several ms of
  variable latency. For closed-loop balance the encoder must be read on the host running the
  500 Hz RTDE loop. Use this path for logging, sign/zero calibration, and friction ID.
- **Sign and zero are not yet mapped to the sim.** `phi` sign depends on encoder mounting;
  check it against the sim's hinge convention (`phi = theta - theta_hanging`, `|phi| = pi`
  inverted) before any controller consumes it.
- Velocity from the tracker is a raw one-step finite difference: one count at 1 kHz is
  0.38 rad/s of quantization noise. Filter before use.
- Windows port conflicts: if the bridge fails with `WinError 10013`, find the holder with
  `netstat -ano | findstr <port>` and **identify it with `tasklist /FI "PID eq <pid>"` before
  killing anything** — on 2026-11-18 the holder of 47022 was a VS Code process, and killing it
  dropped the Remote-SSH session. Using laptop port 5760 with `-R 47022:127.0.0.1:5760` avoids
  the clash; also set VS Code `"remote.portsAttributes": {"47022": {"onAutoForward": "ignore"}}`.
- Opening the COM port may reset the board; only one program can hold the COM port.
