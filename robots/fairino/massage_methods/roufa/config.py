"""Safety-first configuration gate for the rubbing method."""

import os
from dataclasses import dataclass


def _enabled() -> bool:
    return os.environ.get("FT_ROU_FA_ENABLED", "0").strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class RouFaConfig:
    # Rubbing starts at 10 N unless the operator explicitly overrides it.
    force_target_n: float = 10.0
    radius_long_mm: float = 3.0
    radius_short_mm: float = 2.0
    segments_per_circle: int = 16
    circles_per_point: int = 1
    circle_duration_s: float = 2.5
    motion_speed_percent: float = 3.0
    motion_step_mm: float = 5.0
    transit_speed_percent: float = 3.0
    transit_orientation_step_deg: float = 2.0
    transit_joint_step_deg: float = 5.0
    transit_clearance_mm: float = 20.0
    transit_max_distance_mm: float = 130.0
    transit_max_orientation_deg: float = 50.0
    tangent_warn_n: float = 8.0
    tangent_release_n: float = 12.0

    def validate(self) -> None:
        if not 1.0 <= self.force_target_n <= 80.0:
            raise ValueError("揉法基准力度必须在 1–80 N")
        if not 0.5 <= self.radius_long_mm <= 6.0:
            raise ValueError("揉法长轴半径必须在 0.5–6 mm")
        if not 0.5 <= self.radius_short_mm <= self.radius_long_mm:
            raise ValueError("揉法短轴半径必须在 0.5 mm 至长轴半径之间")
        if not 8 <= self.segments_per_circle <= 32:
            raise ValueError("揉法椭圆预检采样数必须在 8–32")
        if not 1 <= self.circles_per_point <= 3:
            raise ValueError("揉法每点圈数必须在 1–3")
        if not 1.5 <= self.circle_duration_s <= 10.0:
            raise ValueError("揉法单圈时长必须在 1.5–10 秒")
        if not 1.0 <= self.motion_speed_percent <= 5.0:
            raise ValueError("揉法运动速度必须在 1–5%")
        if not 1.0 <= self.motion_step_mm <= 8.0:
            raise ValueError("揉法单段位移必须在 1–8 mm")
        if not 1.0 <= self.transit_speed_percent <= 3.0:
            raise ValueError("揉法高位转场速度必须在 1–3%")
        if not 1.0 <= self.transit_orientation_step_deg <= 3.0:
            raise ValueError("揉法高位转场每段姿态变化必须在 1–3°")
        if not 1.0 <= self.transit_joint_step_deg <= 10.0:
            raise ValueError("揉法高位转场每段关节变化必须在 1–10°")
        if not 15.0 <= self.transit_clearance_mm <= 30.0:
            raise ValueError("揉法点间额外悬空距离必须在 15–30 mm")
        if not 70.0 <= self.transit_max_distance_mm <= 150.0:
            raise ValueError("揉法高位转场距离上限必须在 70–150 mm")
        if not 5.0 <= self.transit_max_orientation_deg <= 60.0:
            raise ValueError("揉法高位转场姿态上限必须在 5–60°")
        if not 0.0 <= self.tangent_warn_n <= 40.0:
            raise ValueError("揉法切向力预警阈值必须在 0–40 N")
        if not self.tangent_warn_n <= self.tangent_release_n <= 40.0:
            raise ValueError("揉法切向力停止阈值必须在预警阈值至 40 N 之间")


def config_from_environment() -> RouFaConfig:
    """Load the deliberately narrow physical-motion envelope for rubbing.

    Keeping these values here makes the robot-side action validate its complete
    tangential envelope before the robot is initialized.  Invalid environment
    values are a hard failure instead of silently falling back to a wider path.
    """

    def _number(name: str, default: float) -> float:
        raw = os.environ.get(name, str(default)).strip()
        try:
            return float(raw)
        except ValueError as exc:
            raise ValueError(f"{name} 必须是数字") from exc

    def _integer(name: str, default: int) -> int:
        raw = os.environ.get(name, str(default)).strip()
        try:
            return int(raw)
        except ValueError as exc:
            raise ValueError(f"{name} 必须是整数") from exc

    config = RouFaConfig(
        force_target_n=_number("FT_ROU_FA_FORCE_N", 10.0),
        radius_long_mm=_number("FT_ROU_FA_RADIUS_LONG_MM", 3.0),
        radius_short_mm=_number("FT_ROU_FA_RADIUS_SHORT_MM", 2.0),
        segments_per_circle=_integer("FT_ROU_FA_SEGMENTS_PER_CIRCLE", 16),
        circles_per_point=_integer("FT_ROU_FA_CIRCLES_PER_POINT", 1),
        circle_duration_s=_number("FT_ROU_FA_CIRCLE_DURATION_S", 2.5),
        motion_speed_percent=_number("FT_ROU_FA_MOTION_SPEED_PERCENT", 3.0),
        motion_step_mm=_number("FT_ROU_FA_MOTION_STEP_MM", 5.0),
        transit_speed_percent=_number("FT_ROU_FA_TRANSIT_SPEED_PERCENT", 3.0),
        transit_orientation_step_deg=_number("FT_ROU_FA_TRANSIT_ORIENTATION_STEP_DEG", 2.0),
        transit_joint_step_deg=_number("FT_ROU_FA_TRANSIT_JOINT_STEP_DEG", 5.0),
        transit_clearance_mm=_number("FT_ROU_FA_TRANSIT_CLEARANCE_MM", 20.0),
        transit_max_distance_mm=_number("FT_ROU_FA_TRANSIT_MAX_DISTANCE_MM", 130.0),
        transit_max_orientation_deg=_number("FT_ROU_FA_TRANSIT_MAX_ORIENTATION_DEG", 50.0),
        tangent_warn_n=_number("FT_ROU_FA_TANGENTIAL_WARN_N", 8.0),
        tangent_release_n=_number("FT_ROU_FA_TANGENTIAL_RELEASE_N", 12.0),
    )
    config.validate()
    return config


def require_enabled() -> None:
    if not _enabled():
        raise RuntimeError("揉法默认未启用：请先完成离线、空载和假体验证，再由现场操作者显式设置 FT_ROU_FA_ENABLED=1")
