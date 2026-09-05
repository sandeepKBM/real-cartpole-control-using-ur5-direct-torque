# Cartpole flip-hold cascade state, published by the RT node so the mission
# orchestrator can advance/abort the state machine (it OBSERVES the sub-ms
# source switch the RT loop makes; it does not command the per-step switch).
std_msgs/Header header
string phase             # "idle" | "pump" | "catch" | "hold"
float64 theta            # raw hinge angle, rad
float64 thetadot         # hinge angular velocity, rad/s
float64 phi_up           # wrapped angle from inverted, rad (0 = upright)
float64 s_unstable       # unstable mode s = thetadot + omega*phi_up
float64 v_des            # commanded cart velocity along the drive axis, m/s
bool switched            # pump->catch source switch has fired
float64 hold_elapsed_s   # time held since the switch (0 during pump)
