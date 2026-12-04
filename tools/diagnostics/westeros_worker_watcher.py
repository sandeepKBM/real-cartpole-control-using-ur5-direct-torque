#!/usr/bin/env python3
"""Keep file-queue search workers on westeros (Intel, NOT Slurm) sized to the machine's free headroom.

    n_workers = max(0, floor(0.9 * ncpu - load1 - 2))        (ncpu = 72)

Rechecked every ``--interval`` seconds. Adds workers when there is room; when load rises it stops ITS OWN workers
(by PID, SIGTERM = finish the current task, then exit; never by pattern, never anyone else's process). westeros is a
shared machine, so this almost always yields 0 when other users are busy. 1 thread per worker.

Workers are single-process ``goal1_noisy_search.py worker --queue Q --procs 1`` (same queue as the Slurm hold steps).
Offline only.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
NCPU_DEFAULT = 72


def target_workers(load1: float, ncpu: int = NCPU_DEFAULT, frac: float = 0.9, reserve: float = 2.0) -> int:
    """The worker-count rule: max(0, floor(frac * ncpu - load1 - reserve)). ``load1`` includes our own workers."""
    return max(0, int(math.floor(frac * ncpu - load1 - reserve)))


def desired_after_own(load1: float, n_own: int, ncpu: int = NCPU_DEFAULT) -> int:
    """Target TOTAL own workers given the current load1 (which already counts our n_own running workers): the
    rule is applied to the load WITHOUT us, so our own workers do not make us shrink ourselves."""
    return target_workers(max(0.0, load1 - n_own), ncpu)


def decide(load1: float, n_own: int, ncpu: int = NCPU_DEFAULT, cap: int | None = None) -> int:
    """Signed change in own worker count: >0 start that many, <0 stop that many, 0 keep."""
    want = desired_after_own(load1, n_own, ncpu)
    if cap is not None:
        want = min(want, cap)
    return want - n_own


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return False   # not ours
    # a zombie child counts as gone
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queue", required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--interval", type=float, default=120.0)
    ap.add_argument("--ncpu", type=int, default=NCPU_DEFAULT)
    ap.add_argument("--cap", type=int, default=None, help="hard upper bound on own workers")
    ap.add_argument("--state", type=Path, required=True, help="JSON file with our PIDs (so a restart adopts them)")
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args(argv)
    pids: list[int] = []
    if a.state.exists():
        pids = [p for p in json.loads(a.state.read_text()).get("pids", []) if alive(p)]
    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", MUJOCO_GL="egl")
    while not stop["flag"]:
        pids = [p for p in pids if alive(p)]
        load1 = os.getloadavg()[0]
        d = decide(load1, len(pids), a.ncpu, a.cap)
        if d > 0:
            for _ in range(d):
                pr = subprocess.Popen([a.python, str(REPO / "tools" / "diagnostics" / "goal1_noisy_search.py"), "worker",
                                       "--queue", a.queue, "--procs", "1"], cwd=REPO, env=env,
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
                pids.append(pr.pid)
        elif d < 0:
            for p in pids[d:]:       # the most recently started ones
                os.kill(p, signal.SIGTERM)   # drain: finish the current task, then exit
        a.state.write_text(json.dumps({"pids": pids, "t": time.time()}))
        with a.log.open("a") as fh:
            fh.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "load1": load1, "n_own": len(pids),
                                 "target_total": desired_after_own(load1, len(pids), a.ncpu), "delta": d}) + "\n")
        if a.once:
            break
        for _ in range(int(a.interval)):
            if stop["flag"]:
                break
            time.sleep(1.0)
    # watcher exit: leave workers draining (SIGTERM) -- never orphan running work
    for p in pids:
        if alive(p):
            os.kill(p, signal.SIGTERM)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
