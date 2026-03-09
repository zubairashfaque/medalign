"""Benchmark quantized GGUF models for accuracy, size, and latency."""

import time
from pathlib import Path

from loguru import logger


def benchmark_gguf_model(
    gguf_path: str,
    test_prompts: list[str],
    max_tokens: int = 128,
) -> dict:
    """Benchmark a single GGUF model for latency and throughput.

    Args:
        gguf_path: Path to GGUF model file.
        test_prompts: List of test prompts.
        max_tokens: Max tokens to generate per prompt.

    Returns:
        Dict with benchmark metrics.
    """
    try:
        from llama_cpp import Llama
    except ImportError:
        logger.error("llama-cpp-python not installed")
        return {}

    model_path = Path(gguf_path)
    file_size_mb = model_path.stat().st_size / (1024 * 1024)

    logger.info(f"Benchmarking {model_path.name} ({file_size_mb:.1f} MB)")
    llm = Llama(model_path=str(model_path), n_ctx=2048, n_gpu_layers=-1, verbose=False)

    latencies = []
    for prompt in test_prompts:
        start = time.perf_counter()
        llm(prompt, max_tokens=max_tokens, echo=False)
        elapsed = time.perf_counter() - start
        latencies.append(elapsed)

    return {
        "model": model_path.name,
        "file_size_mb": round(file_size_mb, 1),
        "mean_latency_s": round(sum(latencies) / len(latencies), 3),
        "p95_latency_s": round(sorted(latencies)[int(len(latencies) * 0.95)], 3),
        "num_prompts": len(test_prompts),
    }


def benchmark_all_levels(
    gguf_dir: str,
    test_prompts: list[str],
    output_file: str = "reports/quantization_results.csv",
) -> list[dict]:
    """Benchmark all GGUF models in a directory.

    Args:
        gguf_dir: Directory containing GGUF files.
        test_prompts: Test prompts for benchmarking.
        output_file: Path to save results CSV.

    Returns:
        List of benchmark result dicts.
    """
    import csv

    gguf_path = Path(gguf_dir)
    gguf_files = sorted(gguf_path.glob("*.gguf"))

    if not gguf_files:
        logger.warning(f"No GGUF files found in {gguf_dir}")
        return []

    results = []
    for gguf_file in gguf_files:
        if "f16" in gguf_file.name:
            continue  # Skip F16 base
        result = benchmark_gguf_model(str(gguf_file), test_prompts)
        if result:
            results.append(result)

    # Save results
    if results:
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        logger.info(f"Quantization benchmark saved to {output_path}")

    return results
