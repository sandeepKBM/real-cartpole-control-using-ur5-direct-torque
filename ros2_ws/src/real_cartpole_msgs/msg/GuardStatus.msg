# Safety-guard status published by the RT node. OBSERVE-ONLY: ROS never gates a
# trip decision -- the in-process EStopLatch is authoritative. This just reports it.
std_msgs/Header header
bool ok                  # true = all monitors clean this cycle
bool estop_latched       # the one-way EStopLatch has tripped
string monitor           # which monitor reported: impedance | cartesian_move | deadline |
                         # stale | robot_safety | contact | tcp_force | "" (ok)
string reason            # human-readable reason string (empty when ok)
float64 margin           # smallest margin-to-trip across monitors (implementation-defined units)
float64[] detail         # optional extra scalars (e.g. y_drift, z_drift, qd_max, cycle_ms);
                         # on a trip this also carries the pre-trip-trend payload
