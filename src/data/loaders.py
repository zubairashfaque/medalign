"""Data loaders for medical QA datasets from HuggingFace Hub."""

from datasets import Dataset, concatenate_datasets, load_dataset
from loguru import logger
from omegaconf import DictConfig


def load_sft_dataset(config: DictConfig) -> Dataset:
    """Load and combine SFT training datasets from HuggingFace Hub.

    Loads datasets specified in config, standardizes columns to
    'instruction' and 'output', and combines them.

    Args:
        config: Config containing sft.datasets list with source, split, sample_size, columns.

    Returns:
        Combined HuggingFace Dataset with 'instruction' and 'output' columns.
    """
    datasets_config = config.sft.datasets
    all_datasets = []

    for ds_cfg in datasets_config:
        logger.info(f"Loading dataset: {ds_cfg.name} from {ds_cfg.source}")
        try:
            ds = load_dataset(ds_cfg.source, split=ds_cfg.split)
        except Exception as e:
            logger.warning(f"Failed to load {ds_cfg.source}: {e}")
            continue

        # Sample if needed
        if ds_cfg.get("sample_size") and len(ds) > ds_cfg.sample_size:
            ds = ds.shuffle(seed=42).select(range(ds_cfg.sample_size))
            logger.info(f"  Sampled {ds_cfg.sample_size} from {ds_cfg.name}")

        # Standardize columns
        input_col = ds_cfg.columns.input
        output_col = ds_cfg.columns.output
        ds = ds.rename_columns({input_col: "instruction", output_col: "output"})

        # Keep only standard columns
        keep_cols = {"instruction", "output"}
        remove_cols = [c for c in ds.column_names if c not in keep_cols]
        if remove_cols:
            ds = ds.remove_columns(remove_cols)

        all_datasets.append(ds)
        logger.info(f"  Loaded {len(ds)} samples from {ds_cfg.name}")

    if not all_datasets:
        raise ValueError("No datasets loaded successfully")

    combined = concatenate_datasets(all_datasets)
    logger.info(f"Combined SFT dataset: {len(combined)} total samples")
    return combined


def load_eval_dataset(benchmark_name: str, config: DictConfig) -> Dataset:
    """Load an evaluation benchmark dataset.

    Args:
        benchmark_name: Name of the benchmark (pubmedqa, medqa, medmcqa).
        config: Config containing eval.benchmarks list.

    Returns:
        HuggingFace Dataset for the specified benchmark.
    """
    benchmarks = {b.name: b for b in config.eval.benchmarks}
    if benchmark_name not in benchmarks:
        available = list(benchmarks.keys())
        raise ValueError(f"Unknown benchmark '{benchmark_name}'. Available: {available}")

    b_cfg = benchmarks[benchmark_name]
    logger.info(f"Loading eval dataset: {benchmark_name} from {b_cfg.source}")

    kwargs = {"split": b_cfg.split}
    if hasattr(b_cfg, "subset") and b_cfg.subset:
        kwargs["name"] = b_cfg.subset

    ds = load_dataset(b_cfg.source, **kwargs)

    if b_cfg.get("num_samples") and len(ds) > b_cfg.num_samples:
        ds = ds.shuffle(seed=42).select(range(b_cfg.num_samples))

    logger.info(f"Loaded {len(ds)} eval samples for {benchmark_name}")
    return ds


def load_rag_corpus(config: DictConfig) -> Dataset:
    """Load RAG corpus dataset for index building.

    Args:
        config: Config containing rag.corpus list.

    Returns:
        HuggingFace Dataset for the RAG corpus.
    """
    corpus_config = config.rag.corpus[0]
    logger.info(f"Loading RAG corpus: {corpus_config.name} from {corpus_config.source}")

    kwargs = {"split": corpus_config.split}
    if hasattr(corpus_config, "subset") and corpus_config.subset:
        kwargs["name"] = corpus_config.subset

    ds = load_dataset(corpus_config.source, **kwargs)
    logger.info(f"Loaded {len(ds)} documents for RAG corpus")
    return ds
