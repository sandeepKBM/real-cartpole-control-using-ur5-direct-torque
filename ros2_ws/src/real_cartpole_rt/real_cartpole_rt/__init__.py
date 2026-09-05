"""real_cartpole_rt: the single in-process real-time UR5e control node.

controller_core/ and hardware/ are imported as plain Python libraries (see
repo_path.ensure_repo_on_path). Nothing in this package imports mujoco -- the
MuJoCo model is a design-time tool only; runtime gains load from a frozen JSON.
"""
