"""config/ur5e_real_velocity_goal1_xline.yaml parses to what the real X-line velocity moves need."""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from controller_core.cartesian_velocity_controller.config import CartesianVelocityConfig  # noqa: E402
from hardware.position_transport import _load_cartesian_limits  # noqa: E402

CONFIG = REPO_ROOT / "config" / "ur5e_real_velocity_goal1_xline.yaml"


def test_full_six_d_hold_with_untuned_unit_gains():
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    vc = CartesianVelocityConfig.from_controller_yaml_section(cfg["controller"])
    assert vc.reduced_task_dims is False
    assert vc.split_base_wrist_task is False and vc.ik_seeded_resolution is False
    assert (vc.kp_x, vc.kp_y, vc.kp_z, vc.kp_rot) == (2.0, 2.0, 2.0, 2.0)
    assert vc.max_lin_speed_mps == 0.25 and vc.max_ang_speed_radps == 0.5


def test_ten_cm_x_line_cylinder_and_model_rate_guards():
    limits = _load_cartesian_limits(CONFIG, "172.16.71.77")  # real address: real-arm limits, not URSim
    vol = limits.workspace_volume
    assert type(vol).__name__ == "XLineCylinderVolume"
    assert vol.radius_m == 0.10 and vol.x_half_length_m == 0.40
    assert limits.tcp_rate_source == "model"
    assert limits.max_tcp_speed_mps == 0.05 and limits.max_tcp_accel_mps2 == 0.5
    assert limits.qd_max_radps == 3.0


def test_measured_polyscope_tcp_offset():
    hw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["hardware"]
    assert hw["tcp_offset_in_flange_m"] == [-0.001, 0.0013, 0.0312]
    assert hw["robot_ip"] == "172.16.71.77"
