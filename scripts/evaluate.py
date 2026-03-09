#!/usr/bin/env python3
"""Evaluation entry point for MedAlign.

Usage:
    python scripts/evaluate.py --config configs/experiment/baseline.yaml
"""

import argparse
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from loguru import logger  # noqa: E402

from src.utils.config import load_config  # noqa: E402
from src.utils.logging import setup_logging  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="MedAlign evaluation")
    parser.add_argument("--config", required=True, help="Path to experiment config")
    args = parser.parse_args()

    config = load_config(args.config)
    setup_logging(level="INFO")
    set_seed(config.get("project", {}).get("seed", 42))

    from src.evaluation.evaluator import run_all_benchmarks
    from src.models.model_factory import build_model

    model_name = config.experiment.get("name", "unknown")
    output_file = config.evaluation.get("output_file", "reports/benchmark_results.csv")

    logger.info(f"Running evaluation: {model_name}")
    model, tokenizer = build_model(config, mode="inference")
    results = run_all_benchmarks(model, tokenizer, config, model_name, output_file)

    logger.info(f"Evaluation complete. Results: {results}")


if __name__ == "__main__":
    main()
