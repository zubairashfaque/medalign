"""Tests for model loading and factory (mocked, no GPU required)."""

from unittest.mock import MagicMock, patch

import pytest
from omegaconf import OmegaConf

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("transformers")
pytest.importorskip("bitsandbytes")


@pytest.fixture
def model_config():
    """Model config for testing."""
    return OmegaConf.create(
        {
            "project": {"name": "test", "seed": 42},
            "model": {
                "base_model": "mistralai/Mistral-7B-v0.1",
                "lora": {
                    "r": 16,
                    "lora_alpha": 32,
                    "target_modules": ["q_proj", "v_proj"],
                    "lora_dropout": 0.05,
                    "bias": "none",
                    "task_type": "CAUSAL_LM",
                },
                "quantization": {
                    "load_in_4bit": True,
                    "bnb_4bit_quant_type": "nf4",
                    "bnb_4bit_compute_dtype": "bfloat16",
                    "bnb_4bit_use_double_quant": True,
                },
            },
        }
    )


class TestModelFactory:
    def test_build_model_invalid_mode(self, model_config):
        """Test that invalid mode raises ValueError."""
        from src.models.model_factory import build_model

        with pytest.raises(ValueError, match="Unknown mode"):
            build_model(model_config, mode="invalid")

    @patch("src.models.backbones.language.load_base_model")
    def test_build_model_train_mode(self, mock_load, model_config):
        """Test that train mode calls load_base_model."""
        mock_model = MagicMock()
        mock_tokenizer = MagicMock()
        mock_load.return_value = (mock_model, mock_tokenizer)

        from src.models.model_factory import build_model

        model, tokenizer = build_model(model_config, mode="train")
        mock_load.assert_called_once_with(model_config)
        assert model is mock_model
        assert tokenizer is mock_tokenizer


class TestLoRAConfig:
    def test_lora_config_creation(self, model_config):
        """Test LoRA config is created correctly from YAML."""
        from src.models.backbones.language import get_lora_config

        lora_config = get_lora_config(model_config)
        assert lora_config.r == 16
        assert lora_config.lora_alpha == 32
        assert "q_proj" in lora_config.target_modules
        assert lora_config.task_type == "CAUSAL_LM"


class TestBnBConfig:
    def test_bnb_config_creation(self, model_config):
        """Test BitsAndBytes config is created correctly."""
        from src.models.backbones.language import get_bnb_config

        bnb_config = get_bnb_config(model_config)
        assert bnb_config.load_in_4bit is True
        assert bnb_config.bnb_4bit_quant_type == "nf4"
