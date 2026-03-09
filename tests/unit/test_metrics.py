"""Tests for evaluation metrics with known inputs."""

import pytest

from src.evaluation.metrics import accuracy, macro_f1, rouge_scores


class TestAccuracy:
    def test_perfect_accuracy(self):
        preds = ["yes", "no", "maybe"]
        refs = ["yes", "no", "maybe"]
        assert accuracy(preds, refs) == 1.0

    def test_zero_accuracy(self):
        preds = ["yes", "yes", "yes"]
        refs = ["no", "no", "no"]
        assert accuracy(preds, refs) == 0.0

    def test_partial_accuracy(self):
        preds = ["yes", "no", "maybe"]
        refs = ["yes", "yes", "maybe"]
        assert accuracy(preds, refs) == pytest.approx(2 / 3)

    def test_case_insensitive(self):
        preds = ["YES", "No"]
        refs = ["yes", "no"]
        assert accuracy(preds, refs) == 1.0

    def test_empty_list(self):
        assert accuracy([], []) == 0.0


class TestMacroF1:
    def test_perfect_f1(self):
        preds = ["yes", "no", "maybe"]
        refs = ["yes", "no", "maybe"]
        result = macro_f1(preds, refs, ["yes", "no", "maybe"])
        assert result == 1.0

    def test_zero_f1(self):
        preds = ["yes", "yes", "yes"]
        refs = ["no", "no", "no"]
        result = macro_f1(preds, refs, ["yes", "no", "maybe"])
        assert result == 0.0


rouge_score = pytest.importorskip("rouge_score")


class TestRougeScores:
    def test_identical_texts(self):
        texts = ["The patient has diabetes mellitus."]
        scores = rouge_scores(texts, texts)
        assert scores["rouge1"] == pytest.approx(1.0)
        assert scores["rouge2"] == pytest.approx(1.0)
        assert scores["rougeL"] == pytest.approx(1.0)

    def test_different_texts(self):
        preds = ["The cat sat on the mat."]
        refs = ["Completely different text here."]
        scores = rouge_scores(preds, refs)
        assert scores["rouge1"] < 1.0
