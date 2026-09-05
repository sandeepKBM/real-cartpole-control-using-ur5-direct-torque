# Telemetry mirror of the controller's per-cycle output + diagnostics.
std_msgs/Header header
string mode                      # "torque" | "cartesian_x_force"
float64[6] tau                   # commanded joint torque (post-clip), Nm
float64 fx                       # commanded transport-axis force (cartesian_x_force mode)
float64 x_error                  # transport-axis tracking error, m
float64 orientation_error_norm   # rad
float64 jacobian_cond            # cond(J) this cycle
float64 singular_scale           # singular-value wrench scale in [0, 1]
bool saturated                   # any joint torque hit the clip
