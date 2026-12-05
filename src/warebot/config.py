import tomllib
from dataclasses import dataclass, is_dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, get_type_hints

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "default.toml"


class LocalizationBackend(StrEnum):
    GROUND_TRUTH = "ground_truth"
    ODOMETRY = "odometry"
    SLAM = "slam"
    EKF = "ekf"


class ExplorationStrategy(StrEnum):
    LIDAR_FRONTIER = "lidar_frontier"
    CAMERA_AWARE = "camera_aware"


@dataclass(frozen=True, slots=True)
class RobotConfig:
    wheel_radius: float
    axle_length: float
    lidar_offset: float
    max_linear_speed: float
    max_angular_speed: float


@dataclass(frozen=True, slots=True)
class CameraConfig:
    horizontal_fov: float
    frame_interval: float
    detection_distances: list[float]
    detection_rates: list[float]


@dataclass(frozen=True, slots=True)
class MapConfig:
    size: float
    resolution: float
    occupied_threshold: float
    free_threshold: float
    hit_probability: float
    miss_probability: float
    min_probability: float
    max_probability: float


@dataclass(frozen=True, slots=True)
class LocalizationConfig:
    backend: LocalizationBackend
    wheel_radius: float
    axle_length: float


@dataclass(frozen=True, slots=True)
class PlanningConfig:
    replan_interval: float
    robot_radius: float
    safety_margin: float
    goal_tolerance: float


@dataclass(frozen=True, slots=True)
class ExplorationConfig:
    strategy: ExplorationStrategy
    inspected_threshold: float
    min_frontier_length: float
    frontier_wall_clearance: float
    min_goal_distance: float
    goal_separation: float
    goal_attempts: int
    idle_steps: int


@dataclass(frozen=True, slots=True)
class MissionConfig:
    pickup_distance: float
    dropoff_radius: float


@dataclass(frozen=True, slots=True)
class Config:
    seed: int
    robot: RobotConfig
    camera: CameraConfig
    map: MapConfig
    localization: LocalizationConfig
    planning: PlanningConfig
    exploration: ExplorationConfig
    mission: MissionConfig


def _is_enum(annotation: Any) -> bool:
    return isinstance(annotation, type) and issubclass(annotation, StrEnum)


def _section(cls: type, values: dict[str, Any]) -> Any:
    hints = get_type_hints(cls)
    return cls(
        **{
            name: hints[name](value) if _is_enum(hints.get(name)) else value
            for name, value in values.items()
        }
    )


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> Config:
    with path.open("rb") as file:
        raw = tomllib.load(file)
    hints = get_type_hints(Config)
    return Config(
        **{
            name: _section(hints[name], value) if is_dataclass(hints.get(name)) else value
            for name, value in raw.items()
        }
    )
