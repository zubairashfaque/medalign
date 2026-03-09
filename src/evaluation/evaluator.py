"""Evaluation orchestrator for running all benchmarks."""

import csv
from pathlib import Path

from loguru import logger
from omegaconf import DictConfig

from src.utils.io import ensure_dir


def run_all_benchmarks(
    model,
    tokenizer,
    config: DictConfig,
    model_name: str = "unknown",
    output_file: str | None = None,
) -> dict[str, float]:
    """Run all configured benchmarks and aggregate results.

    Args:
        model: Language model.
        tokenizer: Tokenizer.
        config: Evaluation config with benchmark list.
        model_name: Name for this model variant (e.g., 'base', 'sft', 'dpo').
        output_file: Optional path to save results CSV.

    Returns:
        Dict of all metric results.
    """
    benchmarks = config.evaluation.get("benchmarks", ["pubmedqa", "medqa", "medmcqa"])
    max_new_tokens = config.evaluation.get("max_new_tokens", 256)
    all_results = {"model": model_name}

    for benchmark_name in benchmarks:
        logger.info(f"Running benchmark: {benchmark_name}")
        try:
            results = _run_single_benchmark(benchmark_name, model, tokenizer, max_new_tokens)
            all_results.update(results)
        except Exception as e:
            logger.error(f"Benchmark {benchmark_name} failed: {e}")
            all_results[f"{benchmark_name}_error"] = str(e)

    # Save results
    if output_file:
        _save_results(all_results, output_file)

    # Log to W&B if available
    try:
        import wandb

        if wandb.run is not None:
            wandb.log(
                {f"eval/{k}": v for k, v in all_results.items() if isinstance(v, (int, float))}
            )
    except (ImportError, Exception):
        pass

    logger.info(f"Benchmark results for {model_name}: {all_results}")
    return all_results


def _run_single_benchmark(name: str, model, tokenizer, max_new_tokens: int) -> dict[str, float]:
    """Run a single benchmark by name."""
    from datasets import load_from_disk

    dataset_path = f"data/external/eval/{name}"
    dataset = load_from_disk(dataset_path)

    if name == "pubmedqa":
        from src.evaluation.benchmarks.pubmedqa import evaluate_pubmedqa

        return evaluate_pubmedqa(model, tokenizer, dataset, max_new_tokens)
    elif name == "medqa":
        from src.evaluation.benchmarks.medqa import evaluate_medqa

        return evaluate_medqa(model, tokenizer, dataset, max_new_tokens)
    elif name == "medmcqa":
        from src.evaluation.benchmarks.medmcqa import evaluate_medmcqa

        return evaluate_medmcqa(model, tokenizer, dataset, max_new_tokens)
    else:
        raise ValueError(f"Unknown benchmark: {name}")


def _save_results(results: dict, output_file: str) -> None:
    """Save benchmark results to CSV, appending to existing results."""
    output_path = Path(output_file)
    ensure_dir(output_path.parent)

    file_exists = output_path.exists()
    with open(output_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(results)

    logger.info(f"Results saved to {output_path}")
