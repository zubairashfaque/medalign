"""Tests for data validation schemas."""

import pytest
from pydantic import ValidationError

from src.data.validators import DPOSample, EvalSample, SFTSample


class TestSFTSample:
    def test_valid_sample(self):
        sample = SFTSample(instruction="What is X?", output="X is Y.")
        assert sample.instruction == "What is X?"

    def test_empty_instruction_rejected(self):
        with pytest.raises(ValidationError):
            SFTSample(instruction="", output="Answer")

    def test_whitespace_only_rejected(self):
        with pytest.raises(ValidationError):
            SFTSample(instruction="   ", output="Answer")


class TestDPOSample:
    def test_valid_sample(self):
        sample = DPOSample(prompt="Q?", chosen="Good A.", rejected="Bad A.")
        assert sample.chosen == "Good A."

    def test_missing_field(self):
        with pytest.raises(ValidationError):
            DPOSample(prompt="Q?", chosen="A.")


class TestEvalSample:
    def test_valid_sample(self):
        sample = EvalSample(question="What is X?", answer="yes")
        assert sample.answer == "yes"
