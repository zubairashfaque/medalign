"""Model loading utilities for the serving layer."""

from pathlib import Path

from loguru import logger


def load_gguf_model(
    gguf_path: str,
    n_ctx: int = 2048,
    n_gpu_layers: int = -1,
    n_batch: int = 512,
):
    """Load a GGUF model via llama-cpp-python.

    Args:
        gguf_path: Path to the GGUF model file.
        n_ctx: Context length.
        n_gpu_layers: Number of layers to offload to GPU (-1 for all).
        n_batch: Batch size for prompt processing.

    Returns:
        Loaded Llama model.
    """
    from llama_cpp import Llama

    model_path = Path(gguf_path)
    if not model_path.exists():
        raise FileNotFoundError(f"GGUF model not found: {gguf_path}")

    logger.info(f"Loading GGUF model: {gguf_path}")
    model = Llama(
        model_path=str(model_path),
        n_ctx=n_ctx,
        n_gpu_layers=n_gpu_layers,
        n_batch=n_batch,
        verbose=False,
    )
    logger.info("GGUF model loaded successfully")
    return model


def load_serving_model(config):
    """Load model and optionally RAG pipeline for serving.

    Args:
        config: Serving config with model and RAG settings.

    Returns:
        Tuple of (model, tokenizer, rag_pipeline or None).
    """
    model_cfg = config.get("model", {})
    rag_cfg = config.get("rag", {})

    # Load GGUF model
    gguf_path = model_cfg.get("gguf_path", "models/exported/gguf/medalign-Q5_K_M.gguf")
    model = load_gguf_model(
        gguf_path=gguf_path,
        n_ctx=model_cfg.get("n_ctx", 2048),
        n_gpu_layers=model_cfg.get("n_gpu_layers", -1),
    )

    rag_pipeline = None
    if rag_cfg.get("enabled", False):

        # Note: For GGUF serving, the RAG pipeline needs adapter
        logger.info("RAG pipeline initialization deferred - requires HF model for generation")

    return model, None, rag_pipeline
