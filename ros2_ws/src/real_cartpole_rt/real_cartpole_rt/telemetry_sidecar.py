"""Non-blocking telemetry publisher for the RT control node.

The control loop calls submit() (O(1), drop-oldest on backpressure); a daemon
thread drains the queue and does the actual ROS publish. This keeps ROS I/O off
the 500 Hz control thread's critical path -- the same principle as the archived
hardware_rtde_v1/ros_topics.py, adapted to this package's message types and reusing
the node's own publishers (no second rclpy.init).
"""

from __future__ import annotations

import queue
import threading
from typing import Any

import numpy as np
from sensor_msgs.msg import JointState

from real_cartpole_msgs.msg import ControlOutputStamped, FlipHoldState, GuardStatus, RobotStateStamped
from real_cartpole_rt.messages import UR5_JOINT_NAMES


class TelemetrySidecar:
    def __init__(
        self,
        node,
        *,
        joint_names: tuple[str, ...] = UR5_JOINT_NAMES,
        queue_size: int = 256,
    ) -> None:
        self._node = node
        self._joint_names = list(joint_names)
        self._q: "queue.Queue[dict[str, Any]]" = queue.Queue(maxsize=int(queue_size))
        self._stop = threading.Event()
        self._dropped = 0

        self.robot_state_pub = node.create_publisher(RobotStateStamped, "/cartpole/robot_state", 10)
        self.control_output_pub = node.create_publisher(ControlOutputStamped, "/cartpole/control_output", 10)
        self.guard_pub = node.create_publisher(GuardStatus, "/cartpole/guard_status", 10)
        self.flip_hold_pub = node.create_publisher(FlipHoldState, "/cartpole/flip_hold_state", 10)
        self.joint_state_pub = node.create_publisher(JointState, "/joint_states", 10)

        self._thread = threading.Thread(target=self._run, name="cartpole_telemetry", daemon=True)
        self._thread.start()

    @property
    def dropped(self) -> int:
        return int(self._dropped)

    def submit(self, sample: dict[str, Any]) -> None:
        """Enqueue a telemetry sample; never blocks the caller (drop-oldest)."""
        try:
            self._q.put_nowait(sample)
        except queue.Full:
            try:
                self._q.get_nowait()
                self._dropped += 1
                self._q.put_nowait(sample)
            except queue.Empty:  # pragma: no cover - race
                pass

    def stop(self) -> None:
        self._stop.set()
        try:
            self._thread.join(timeout=1.0)
        except RuntimeError:  # pragma: no cover
            pass

    # -- draining thread --------------------------------------------------
    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                sample = self._q.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                self._publish(sample)
            except Exception:  # pragma: no cover - never let telemetry kill the thread
                continue

    def _stamp(self):
        return self._node.get_clock().now().to_msg()

    def _publish(self, s: dict[str, Any]) -> None:
        stamp = self._stamp()
        state = s.get("state")
        if state is not None:
            self._publish_robot_state(state, stamp)
            self._publish_joint_state(state, stamp)
        guard = s.get("guard")
        if guard is not None:
            self._publish_guard(guard, stamp)
        out = s.get("control_output")
        if out is not None:
            self._publish_control_output(out, stamp)
        flip = s.get("flip_hold")
        if flip is not None:
            self._publish_flip_hold(flip, stamp)

    def _publish_robot_state(self, st: dict[str, Any], stamp) -> None:
        m = RobotStateStamped()
        m.header.stamp = stamp
        m.header.frame_id = "base"
        m.q = np.asarray(st["q"], dtype=np.float64).reshape(6).tolist()
        m.qd = np.asarray(st["qd"], dtype=np.float64).reshape(6).tolist()
        m.ee_pos = np.asarray(st["ee_pos"], dtype=np.float64).reshape(3).tolist()
        m.ee_quat = np.asarray(st["ee_quat"], dtype=np.float64).reshape(4).tolist()
        m.ee_lin_vel = np.asarray(st["ee_lin_vel"], dtype=np.float64).reshape(3).tolist()
        m.ee_ang_vel = np.asarray(st["ee_ang_vel"], dtype=np.float64).reshape(3).tolist()
        m.jacobian = np.asarray(st["jacobian"], dtype=np.float64).reshape(36).tolist()
        m.target_x = float(st.get("target_x", 0.0))
        m.target_x_vel = float(st.get("target_x_vel", 0.0))
        m.target_x_accel = float(st.get("target_x_accel", 0.0))
        m.transport_axis_index = int(st.get("transport_axis_index", 0))
        m.dt_s = float(st.get("dt_s", 0.0))
        self.robot_state_pub.publish(m)

    def _publish_joint_state(self, st: dict[str, Any], stamp) -> None:
        m = JointState()
        m.header.stamp = stamp
        m.name = self._joint_names
        m.position = np.asarray(st["q"], dtype=np.float64).reshape(6).tolist()
        m.velocity = np.asarray(st["qd"], dtype=np.float64).reshape(6).tolist()
        self.joint_state_pub.publish(m)

    def _publish_guard(self, g: dict[str, Any], stamp) -> None:
        m = GuardStatus()
        m.header.stamp = stamp
        m.ok = bool(g.get("ok", True))
        m.estop_latched = bool(g.get("estop_latched", False))
        m.monitor = str(g.get("monitor", ""))
        m.reason = str(g.get("reason", ""))
        m.margin = float(g.get("margin", 0.0))
        m.detail = [float(x) for x in g.get("detail", [])]
        self.guard_pub.publish(m)

    def _publish_control_output(self, o: dict[str, Any], stamp) -> None:
        m = ControlOutputStamped()
        m.header.stamp = stamp
        m.mode = str(o.get("mode", "torque"))
        m.tau = np.asarray(o.get("tau", np.zeros(6)), dtype=np.float64).reshape(6).tolist()
        m.fx = float(o.get("fx", 0.0))
        m.x_error = float(o.get("x_error", 0.0))
        m.orientation_error_norm = float(o.get("orientation_error_norm", 0.0))
        m.jacobian_cond = float(o.get("jacobian_cond", 0.0))
        m.singular_scale = float(o.get("singular_scale", 1.0))
        m.saturated = bool(o.get("saturated", False))
        self.control_output_pub.publish(m)

    def _publish_flip_hold(self, f: dict[str, Any], stamp) -> None:
        m = FlipHoldState()
        m.header.stamp = stamp
        m.phase = str(f.get("phase", "idle"))
        m.theta = float(f.get("theta", 0.0))
        m.thetadot = float(f.get("thetadot", 0.0))
        m.phi_up = float(f.get("phi_up", 0.0))
        m.s_unstable = float(f.get("s_unstable", 0.0))
        m.v_des = float(f.get("v_des", 0.0))
        m.switched = bool(f.get("switched", False))
        m.hold_elapsed_s = float(f.get("hold_elapsed_s", 0.0))
        self.flip_hold_pub.publish(m)
