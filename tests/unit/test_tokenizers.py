"""Tests for ChatML formatting and tokenizer utilities."""

from src.data.tokenizers import (
    format_chatml,
    format_chatml_inference,
)


class TestFormatChatML:
    def test_basic_formatting(self):
        result = format_chatml("What is X?", "X is a thing.")
        assert "<|im_start|>system" in result
        assert "<|im_start|>user" in result
        assert "<|im_start|>assistant" in result
        assert "What is X?" in result
        assert "X is a thing." in result
        assert "<|im_end|>" in result

    def test_custom_system_message(self):
        result = format_chatml("Q?", "A.", system_message="Custom system")
        assert "Custom system" in result

    def test_default_system_message(self):
        result = format_chatml("Q?", "A.")
        assert "MedAlign" in result

    def test_structure_order(self):
        result = format_chatml("Q?", "A.")
        sys_pos = result.index("<|im_start|>system")
        user_pos = result.index("<|im_start|>user")
        asst_pos = result.index("<|im_start|>assistant")
        assert sys_pos < user_pos < asst_pos


class TestFormatChatMLInference:
    def test_no_output_section(self):
        result = format_chatml_inference("What is X?")
        assert result.endswith("<|im_start|>assistant\n")
        assert "<|im_end|>" in result
        # Should have system and user im_end, but assistant should be open
        parts = result.split("<|im_end|>")
        assert len(parts) == 3  # system_end, user_end, trailing

    def test_contains_instruction(self):
        result = format_chatml_inference("My question")
        assert "My question" in result
