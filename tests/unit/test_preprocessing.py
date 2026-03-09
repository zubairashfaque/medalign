"""Tests for data preprocessing functions."""

from datasets import Dataset

from src.data.preprocessing import (
    clean_text,
    deduplicate_minhash,
    filter_by_length,
    preprocess_pipeline,
)


class TestCleanText:
    def test_removes_html_tags(self):
        assert clean_text("Hello <b>world</b>") == "Hello world"

    def test_removes_urls(self):
        assert clean_text("Visit https://example.com for info") == "Visit for info"

    def test_normalizes_whitespace(self):
        assert clean_text("Hello   world\n\ttest") == "Hello world test"

    def test_handles_empty_string(self):
        assert clean_text("") == ""

    def test_preserves_medical_text(self):
        text = "Patient presents with BP 130/80 mmHg and HR 72 bpm."
        assert clean_text(text) == text


class TestFilterByLength:
    def test_filters_short_texts(self):
        ds = Dataset.from_dict(
            {
                "instruction": ["Hi", "What is the treatment for pneumonia in elderly patients?"],
                "output": [
                    "ok",
                    "Treatment includes antibiotics and supportive care for elderly patients.",
                ],
            }
        )
        filtered = filter_by_length(ds, min_length=50)
        assert len(filtered) == 1

    def test_filters_long_texts(self):
        ds = Dataset.from_dict({"instruction": ["x" * 5000], "output": ["y" * 5000]})
        filtered = filter_by_length(ds, max_length=4096)
        assert len(filtered) == 0


class TestDeduplication:
    def test_removes_exact_duplicates(self):
        ds = Dataset.from_dict(
            {
                "instruction": ["What is X?", "What is X?", "What is Y?"],
                "output": ["X is A.", "X is A.", "Y is B."],
            }
        )
        deduped = deduplicate_minhash(ds)
        assert len(deduped) == 2


class TestPreprocessPipeline:
    def test_full_pipeline(self, dummy_sft_dataset):
        result = preprocess_pipeline(dummy_sft_dataset)
        assert len(result) > 0
        assert "instruction" in result.column_names
        assert "output" in result.column_names
