"""Tests for configuration loading and management."""

import pytest
from omegaconf import DictConfig, OmegaConf

from src.utils.config import config_to_dict, load_config, save_config


class TestLoadConfig:
    def test_load_valid_yaml(self, tmp_path):
        """Test loading a valid YAML config file."""
        config_file = tmp_path / "test.yaml"
        config_file.write_text("project:\n  name: test\n  seed: 42\n")

        cfg = load_config(config_file)
        assert isinstance(cfg, DictConfig)
        assert cfg.project.name == "test"
        assert cfg.project.seed == 42

    def test_load_nonexistent_file(self):
        """Test that loading a nonexistent file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/path.yaml")

    def test_load_with_overrides(self, tmp_path):
        """Test loading config with overrides."""
        config_file = tmp_path / "test.yaml"
        config_file.write_text("project:\n  name: original\n  seed: 42\n")

        cfg = load_config(config_file, overrides={"project": {"name": "overridden"}})
        assert cfg.project.name == "overridden"
        assert cfg.project.seed == 42

    def test_load_with_defaults(self, tmp_path):
        """Test loading config with defaults (parent config merging)."""
        base_file = tmp_path / "base.yaml"
        base_file.write_text("project:\n  name: base\n  seed: 42\ndevice:\n  type: cpu\n")

        child_file = tmp_path / "child.yaml"
        child_file.write_text("defaults:\n  - base\n  - _self_\nproject:\n  name: child\n")

        cfg = load_config(child_file)
        assert cfg.project.name == "child"
        assert cfg.project.seed == 42
        assert cfg.device.type == "cpu"


class TestSaveConfig:
    def test_save_and_reload(self, tmp_path):
        """Test saving and reloading a config."""
        cfg = OmegaConf.create({"project": {"name": "test", "seed": 42}})
        save_path = tmp_path / "saved.yaml"
        save_config(cfg, save_path)

        loaded = load_config(save_path)
        assert loaded.project.name == "test"
        assert loaded.project.seed == 42


class TestConfigToDict:
    def test_converts_to_dict(self):
        """Test conversion from DictConfig to plain dict."""
        cfg = OmegaConf.create({"a": 1, "b": {"c": 2}})
        result = config_to_dict(cfg)
        assert isinstance(result, dict)
        assert result == {"a": 1, "b": {"c": 2}}
