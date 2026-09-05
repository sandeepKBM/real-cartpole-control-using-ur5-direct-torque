"""Video of the velocity-pump -> torque-LQR flip -> catch -> hold, with a HUD
carrying real numbers (phi, thetadot, the unstable-mode coordinate s, phase,
and guard state) -- same approach and same reasoning as
render_flip_catch_hold_video.py: a video with no numbers burned into it is
not evidence, per this repo's own documented history of a reference MP4 that
looked like a flip and was not.

Kinematic replay of the qpos history recorded by
pendulum_velpump_torque_hold.py (``--track-history``), not a second
simulation -- so the video cannot silently disagree with the run it claims
to show.

  MUJOCO_GL=egl python tools/diagnostics/render_velpump_torque_hold_video.py \\
      --result-json <path from --output-json --track-history> \\
      --output outputs/worldX_flip_hold/velpump_torque_hold.mp4
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from simulation.ur5e_pendulum_compose import compose_ur5e_pendulum_model  # noqa: E402
from tools.diagnostics.pendulum_swingup_energy_shaping import CONTROL_DT  # noqa: E402

WIDTH, HEIGHT = 960, 720
FPS = 30.0


def _hud(frame: np.ndarray, lines, colors) -> np.ndarray:
    from tools.diagnostics._hud_font import draw_text  # local, tiny
    for i, (line, color) in enumerate(zip(lines, colors)):
        draw_text(frame, line, x=12, y=12 + i * 26, color=color, scale=3)
    return frame


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--result-json", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--azimuth", type=float, default=100.0)
    ap.add_argument("--elevation", type=float, default=-15.0)
    ap.add_argument("--distance", type=float, default=1.4)
    ap.add_argument("--lookat", type=float, nargs=3, default=[-0.30, -0.20, 0.45])
    args = ap.parse_args(argv)

    payload = json.loads(Path(args.result_json).read_text())
    res = payload["result"]
    hist = res.get("history")
    if not hist:
        raise SystemExit("result JSON has no history -- re-run with --track-history")
    if "qpos" not in hist[0]:
        raise SystemExit("history has no qpos -- re-run with the current runner")

    model = compose_ur5e_pendulum_model(pendulum_xml=str(payload["context"]["pendulum_xml"]))
    data = mujoco.MjData(model)
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), WIDTH)
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), HEIGHT)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    cam.azimuth, cam.elevation, cam.distance = args.azimuth, args.elevation, args.distance
    cam.lookat[:] = np.asarray(args.lookat, dtype=np.float64)
    renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen([
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS), "-i", "-",
        "-pix_fmt", "yuv420p", str(args.output),
    ], stdin=subprocess.PIPE)

    stride = max(1, round(1.0 / (FPS * CONTROL_DT)))
    sw = res.get("switch") or {}
    guard_note = "GUARDS: DRIFT WIDENED (see report) - NOT a stock-guard pass" \
        if payload.get("guard_note") else None
    written = 0
    try:
        for row in hist[::stride]:
            data.qpos[:] = np.asarray(row["qpos"], dtype=np.float64)
            data.qvel[:] = 0.0
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=cam)
            frame = np.ascontiguousarray(renderer.render())

            is_lqr = row["phase"] == "lqr"
            phase_txt = "TORQUE-LQR CATCH+HOLD" if is_lqr else "VELOCITY-PUMP SWING-UP"
            lines = [
                f"T {row['t']:5.2f}S   {phase_txt}",
                f"ANGLE FROM INVERTED {row['phi_up_deg']:+7.2f} DEG",
                f"THETADOT {row['thetadot']:+6.2f} RAD/S",
                f"UNSTABLE MODE S {row['s_unstable']:+6.2f}  (BAND |S|<1.2)",
                f"CART ACCEL/TORQUE CMD {row['u']:+6.2f}   X DEV {row['x_dev']:+.3f} M",
                "GUARDS ON - NONE FIRED" if not res["guard_fired"] else "GUARD FIRED",
            ]
            green, white, yellow = (80, 255, 120), (255, 255, 255), (255, 220, 80)
            colors = [green if is_lqr else yellow, white, white,
                      green if abs(row["s_unstable"]) <= 1.2 else white, white, green]
            if sw and row["t"] >= sw["t_s"]:
                lines.append(f"CAUGHT AT {sw['phi_from_inverted_deg']:+.1f} DEG, "
                             f"THETADOT {sw['thetadot_radps']:+.2f}")
                colors.append(green)
            if guard_note:
                lines.append(guard_note)
                colors.append((255, 120, 80))
            try:
                frame = _hud(frame, lines, colors)
            except Exception:
                pass  # a missing HUD must not cost the whole render
            proc.stdin.write(frame.tobytes())
            written += 1
    finally:
        if proc.stdin:
            proc.stdin.close()
        proc.wait()

    print(f"wrote {written} frames ({written / FPS:.1f}s) to {args.output}")
    print(f"  flip_and_hold={res['flip_and_hold']}  guard_fired={res['guard_fired']}  "
          f"final |phi|={res['final_abs_phi_deg']:.2f} deg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
