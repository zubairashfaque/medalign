"""Tests for data loaders (mocked, no actual downloads)."""

from unittest.mock import patch

from datasets import Dataset

from src.data.loaders import load_sft_dataset


class TestLoadSFTDataset:
    @patch("src.data.loaders.load_dataset")
    def test_loads_and_combines_datasets(self, mock_load, datasets_config):
        """Test that datasets are loaded, sampled, and combined."""
        mock_ds = Dataset.from_dict(
            {
                "instruction": [f"Q{i}" for i in range(20)],
                "output": [f"A{i}" for i in range(20)],
            }
        )
        mock_load.return_value = mock_ds

        result = load_sft_dataset(datasets_config)
        assert isinstance(result, Dataset)
        assert "instruction" in result.column_names
        assert "output" in result.column_names
        assert len(result) == 10  # sample_size=10

    @patch("src.data.loaders.load_dataset")
    def test_standardizes_columns(self, mock_load, datasets_config):
        """Test that columns are renamed to standard names."""
        mock_ds = Dataset.from_dict({"instruction": ["Q1", "Q2"], "output": ["A1", "A2"]})
        mock_load.return_value = mock_ds

        result = load_sft_dataset(datasets_config)
        assert "instruction" in result.column_names
        assert "output" in result.column_names
