#!/usr/bin/env python3
"""Run benchmarks across all model checkpoints.

Usage:
    python scripts/run_benchmark.py --all-checkpoints
"""

import argparse
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from loguru import logger  # noqa: E402

from src.evaluation.comparison import generate_comparison_table  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.logging import setup_logging  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full benchmark suite")
    parser.add_argument("--all-checkpoints", action="store_true")
    parser.add_argument("--config", default="configs/experiment/full_pipeline.yaml")
    args = parser.parse_args()

    setup_logging(level="INFO")
    set_seed(42)

    config = load_config(args.config)
    output_file = config.evaluation.get("output_file", "reports/benchmark_results.csv")

    if args.all_checkpoints:
        logger.info("Running benchmarks across all pipeline stages...")
        for stage in config.get("stages", []):
            stage_name = stage.get("name", "unknown")
            logger.info(f"Evaluating stage: {stage_name}")
            # Each stage would load its model and run benchmarks
            # Actual implementation depends on trained models being available

    # Generate comparison table
    table = generate_comparison_table(output_file)
    logger.info(f"\n{table}")


if __name__ == "__main__":
    main()
