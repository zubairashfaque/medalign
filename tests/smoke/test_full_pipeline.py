"""Smoke tests for the full MedAlign pipeline."""

from src.data.preprocessing import preprocess_pipeline
from src.data.tokenizers import format_chatml, format_chatml_inference
from src.evaluation.metrics import accuracy
from src.utils.config import load_config


class TestFullPipelineSmoke:
    def test_config_loads(self):
        """Test that base config loads without errors."""
        config = load_config("configs/base.yaml")
        assert config.project.name == "medalign"
        assert config.project.seed == 42

    def test_preprocessing_pipeline(self, dummy_sft_dataset):
        """Test full preprocessing pipeline runs on dummy data."""
        result = preprocess_pipeline(dummy_sft_dataset, min_length=10)
        assert len(result) > 0

    def test_chatml_roundtrip(self):
        """Test ChatML formatting works end-to-end."""
        formatted = format_chatml("What is X?", "X is Y.")
        assert "<|im_start|>" in formatted
        assert "<|im_end|>" in formatted

        inference = format_chatml_inference("What is X?")
        assert inference.endswith("<|im_start|>assistant\n")

    def test_metrics_computation(self):
        """Test metrics compute correctly."""
        preds = ["yes", "no", "maybe"]
        refs = ["yes", "no", "maybe"]
        assert accuracy(preds, refs) == 1.0

    def test_serving_schemas(self):
        """Test Pydantic schemas validate correctly."""
        from src.serving.schemas import PredictRequest, PredictResponse

        req = PredictRequest(question="What is diabetes?")
        assert req.use_rag is True
        assert req.max_tokens == 512

        resp = PredictResponse(answer="Diabetes is...", confidence=0.85)
        assert resp.model == "medalign"
