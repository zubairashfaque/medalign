"""GGUF model export via llama.cpp for efficient inference."""

import subprocess
from pathlib import Path

from loguru import logger
from omegaconf import DictConfig


def export_to_gguf(
    model_path: str,
    output_dir: str,
    quantization_levels: list[str],
    config: DictConfig = None,
) -> dict[str, str]:
    """Export a model to GGUF format at multiple quantization levels.

    Args:
        model_path: Path to the merged HuggingFace model.
        output_dir: Directory to save GGUF files.
        quantization_levels: List of quantization levels (e.g., Q4_K_M, Q5_K_M, Q8_0).
        config: Optional config with calibration settings.

    Returns:
        Dict mapping quantization level to output file path.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    # Step 1: Convert HF model to GGUF F16
    f16_path = output_path / "medalign-f16.gguf"
    logger.info(f"Converting {model_path} to GGUF F16...")

    try:
        subprocess.run(
            [
                "python",
                "-m",
                "llama_cpp.convert",
                "--outfile",
                str(f16_path),
                "--outtype",
                "f16",
                str(model_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        logger.warning(f"llama_cpp.convert failed: {e}. Trying alternative method...")
        # Fallback: use convert_hf_to_gguf.py if available
        try:
            subprocess.run(
                [
                    "python",
                    "convert_hf_to_gguf.py",
                    "--outfile",
                    str(f16_path),
                    "--outtype",
                    "f16",
                    str(model_path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        except (subprocess.CalledProcessError, FileNotFoundError):
            logger.error("GGUF conversion failed. Ensure llama.cpp is installed.")
            return {}

    # Step 2: Quantize to each level
    exported = {}
    for level in quantization_levels:
        quant_path = output_path / f"medalign-{level}.gguf"
        logger.info(f"Quantizing to {level}...")

        try:
            subprocess.run(
                ["llama-quantize", str(f16_path), str(quant_path), level],
                check=True,
                capture_output=True,
                text=True,
            )
            size_mb = quant_path.stat().st_size / (1024 * 1024)
            logger.info(f"  {level}: {size_mb:.1f} MB -> {quant_path}")
            exported[level] = str(quant_path)
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            logger.error(f"Quantization failed for {level}: {e}")

    return exported
