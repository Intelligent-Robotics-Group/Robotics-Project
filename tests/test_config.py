from pathlib import Path

import pytest

from warebot.config import (
    DEFAULT_CONFIG_PATH,
    ExplorationStrategy,
    LocalizationBackend,
    load_config,
)


def _edited_config(tmp_path: Path, old: str, new: str) -> Path:
    text = DEFAULT_CONFIG_PATH.read_text()
    assert old in text
    path = tmp_path / "config.toml"
    path.write_text(text.replace(old, new))
    return path


def test_default_config_loads():
    config = load_config()

    assert config.localization.backend is LocalizationBackend.SLAM
    assert config.exploration.strategy is ExplorationStrategy.LIDAR_FRONTIER
    assert config.map.resolution > 0


def test_strategy_can_be_switched(tmp_path):
    path = _edited_config(tmp_path, '"lidar_frontier"', '"camera_aware"')

    assert load_config(path).exploration.strategy is ExplorationStrategy.CAMERA_AWARE


def test_localization_can_be_switched(tmp_path):
    path = _edited_config(tmp_path, 'backend = "slam"', 'backend = "ground_truth"')

    assert load_config(path).localization.backend is LocalizationBackend.GROUND_TRUTH


def test_unknown_strategy_is_rejected(tmp_path):
    path = _edited_config(tmp_path, '"lidar_frontier"', '"random_walk"')

    with pytest.raises(ValueError):
        load_config(path)


def test_unknown_key_is_rejected(tmp_path):
    path = _edited_config(tmp_path, "[mission]", "[mission]\ntypo = 1")

    with pytest.raises(TypeError):
        load_config(path)
