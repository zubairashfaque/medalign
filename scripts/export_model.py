#!/usr/bin/env python3
"""Export model to GGUF format.

Usage:
    python scripts/export_model.py --format gguf --levels Q4_K_M Q5_K_M Q8_0
"""

import argparse
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from loguru import logger  # noqa: E402

from src.quantization.gguf_exporter import export_to_gguf  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.logging import setup_logging  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Export MedAlign model")
    parser.add_argument("--format", choices=["gguf"], default="gguf", help="Export format")
    parser.add_argument(
        "--levels",
        nargs="+",
        default=["Q4_K_M", "Q5_K_M", "Q8_0"],
        help="Quantization levels",
    )
    parser.add_argument("--model-path", default="models/final/dpo", help="Path to merged model")
    parser.add_argument(
        "--output-dir",
        default="models/exported/gguf",
        help="Output directory",
    )
    parser.add_argument("--config", default="configs/inference/quantization.yaml")
    args = parser.parse_args()

    setup_logging(level="INFO")

    if args.format == "gguf":
        config = load_config(args.config)
        exported = export_to_gguf(
            model_path=args.model_path,
            output_dir=args.output_dir,
            quantization_levels=args.levels,
            config=config,
        )
        logger.info(f"Exported {len(exported)} GGUF models: {list(exported.keys())}")


if __name__ == "__main__":
    main()
