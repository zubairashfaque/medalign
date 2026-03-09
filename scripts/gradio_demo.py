#!/usr/bin/env python3
"""Gradio demo for MedAlign chat interface.

Usage:
    python scripts/gradio_demo.py --config configs/inference/serving.yaml
"""

import argparse
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from loguru import logger  # noqa: E402

from src.utils.logging import setup_logging  # noqa: E402

_MEDICAL_DISCLAIMER = (
    "**Disclaimer:** This is an AI assistant for educational purposes only. "
    "It should NOT replace professional medical advice. "
    "Always consult a healthcare provider for medical decisions."
)


def create_demo():
    """Create Gradio chat demo interface."""
    import gradio as gr

    def respond(message: str, history: list, use_rag: bool, temperature: float):
        """Generate response for chat message."""
        # Placeholder - actual model loading happens when deployed
        return (
            f"[MedAlign Response]\n\n"
            f"Your question: {message}\n\n"
            f"RAG: {'enabled' if use_rag else 'disabled'}\n\n"
            f"Note: This is a demo placeholder. "
            f"Deploy with a trained model for actual responses.\n\n"
            f"{_MEDICAL_DISCLAIMER}"
        )

    demo = gr.ChatInterface(
        fn=respond,
        title="MedAlign - Medical QA Assistant",
        description=(
            "Ask medical questions and receive evidence-based answers. "
            "MedAlign uses a fine-tuned LLM with RAG for accurate responses."
        ),
        additional_inputs=[
            gr.Checkbox(value=True, label="Use RAG"),
            gr.Slider(0.0, 1.5, value=0.7, step=0.1, label="Temperature"),
        ],
        examples=[
            "What are the symptoms of type 2 diabetes?",
            "How does metformin work?",
            "What is the treatment for community-acquired pneumonia?",
        ],
    )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="MedAlign Gradio Demo")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    setup_logging(level="INFO")
    logger.info(f"Launching Gradio demo on port {args.port}")

    demo = create_demo()
    demo.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
