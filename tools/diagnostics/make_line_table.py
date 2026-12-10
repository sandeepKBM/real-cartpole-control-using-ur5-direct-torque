#!/usr/bin/env python3
"""Turn (t, x) arrays into a valid ``--trajectory-profile table`` JSON file (offline, no robot).

    python tools/diagnostics/make_line_table.py --csv path.csv --out table.json      # columns: t_s, x_m
    python tools/diagnostics/make_line_table.py --demo min_jerk_out_and_back --amplitude-m 0.05 \
        --duration-s 3.0 --out table.json

The file is validated with the same rules the sim and real loops apply (strict keys, t from 0 with dt <= 0.01 s,
duration <= 15 s, x[0] == 0, |x[-1]| <= 1 mm, start/end speed <= 5 mm/s, finite). x_m is the line-X OFFSET
from the run start in metres. Limits against the active TCP speed/accel and the workspace cylinder are checked
later, at run time, by the transport tools (before any connection).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from simulation.line_table import load_line_table, table_plan, write_line_table  # noqa: E402


def make_table(t_s, x_m, out, *, provenance=None, v_mps=None, a_mps2=None) -> Path:
    """Validate and write; returns the path. Raises ValueError for an invalid table."""
    return write_line_table(out, np.asarray(t_s, float), np.asarray(x_m, float),
                            v_mps=v_mps, a_mps2=a_mps2, provenance=provenance)


def demo_min_jerk_out_and_back(amplitude_m: float, duration_s: float, dt_s: float = 0.01):
    """Out to +amplitude in duration/2 and back, each leg a minimum-jerk (zero v and a at the ends)."""
    t = np.arange(0.0, duration_s + 0.5 * dt_s, dt_s)
    t[-1] = duration_s
    half = duration_s / 2.0
    s = np.clip(t / half, 0.0, 1.0)
    out = 10 * s**3 - 15 * s**4 + 6 * s**5
    s2 = np.clip((t - half) / half, 0.0, 1.0)
    back = 10 * s2**3 - 15 * s2**4 + 6 * s2**5
    return t, amplitude_m * (out - back)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv", type=Path, help="CSV with a header and two columns: t_s, x_m")
    src.add_argument("--demo", choices=("min_jerk_out_and_back",))
    p.add_argument("--amplitude-m", type=float, default=0.05, help="demo only")
    p.add_argument("--duration-s", type=float, default=3.0, help="demo only")
    args = p.parse_args()
    if args.csv is not None:
        arr = np.loadtxt(args.csv, delimiter=",", skiprows=1)
        if arr.ndim != 2 or arr.shape[1] < 2:
            print("Refusing: --csv needs a header row and two columns (t_s, x_m)", file=sys.stderr)
            return 2
        t, x = arr[:, 0], arr[:, 1]
        prov = {"source": str(args.csv), "generator": "tools/diagnostics/make_line_table.py"}
    else:
        t, x = demo_min_jerk_out_and_back(args.amplitude_m, args.duration_s)
        prov = {"source": f"demo:{args.demo}", "amplitude_m": args.amplitude_m, "duration_s": args.duration_s,
                "generator": "tools/diagnostics/make_line_table.py"}
    try:
        make_table(t, x, args.out, provenance=prov)
        plan = table_plan(load_line_table(args.out))
    except ValueError as exc:
        print(f"Refusing: {exc}", file=sys.stderr)
        return 2
    print(f"wrote {args.out}: duration={plan['duration_s']:.3f} s samples={plan['samples']} "
          f"peak_|x|={plan['peak_abs_x_m']:.4f} m peak_speed={plan['peak_abs_v_mps']:.4f} m/s "
          f"peak_accel={plan['peak_abs_a_mps2']:.4f} m/s^2 sha256={plan['table_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
