# Telemetry mirror of controller_core/state_types.RobotState.
# This is a WIRE MIRROR for logging / RViz / mission observation only -- it is
# never the object the 500 Hz torque loop reads (that stays in-process numpy).
std_msgs/Header header
float64[6] q                 # joint positions, canonical order
                             # [shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3]
float64[6] qd                # joint velocities
float64[3] ee_pos            # end-effector position (world)
float64[4] ee_quat           # end-effector orientation, [w, x, y, z]
float64[3] ee_lin_vel        # world-frame linear velocity
float64[3] ee_ang_vel        # world-frame angular velocity
float64[36] jacobian         # 6x6 geometric Jacobian, row-major, [J_pos; J_rot]
float64 target_x             # transport-axis position target
float64 target_x_vel         # transport-axis velocity feedforward
float64 target_x_accel       # transport-axis acceleration feedforward
int32 transport_axis_index   # 0=X, 1=Y, 2=Z
float64 dt_s                 # measured cycle interval
