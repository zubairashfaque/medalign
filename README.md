# MedAlign -- Domain-Adaptive Medical LLM

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.108+-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)
[![CI](https://img.shields.io/github/actions/workflow/status/zubairashfaque/medalign/ci.yml?style=for-the-badge&label=CI)](https://github.com/zubairashfaque/medalign/actions/workflows/ci.yml)
[![W&B](https://img.shields.io/badge/Weights_&_Biases-Dashboard-FFBE00?style=for-the-badge&logo=weightsandbiases&logoColor=black)](https://wandb.ai)

---

## Overview

**MedAlign** transforms [Mistral-7B](https://huggingface.co/mistralai/Mistral-7B-v0.1) into a production-grade medical question-answering system through a complete post-training pipeline:

> **QLoRA SFT** &rarr; **DPO Alignment** &rarr; **Hybrid RAG** &rarr; **GGUF Quantization** &rarr; **FastAPI / Gradio Deployment**

The project demonstrates an end-to-end ML engineering workflow -- from data ingestion and model training to evaluation, quantization, and containerized serving -- designed to run on a single **RTX 3090/4090 (24 GB VRAM)**.

### What Makes This Project Different

| Aspect | Detail |
|--------|--------|
| **Full post-training pipeline** | SFT + DPO + RAG in a single, reproducible codebase |
| **Medical domain adaptation** | 60K curated medical QA pairs from 3 clinical datasets |
| **Hybrid retrieval** | FAISS dense + BM25 sparse search with cross-encoder reranking |
| **Production-ready serving** | FastAPI REST API + Gradio chat UI + Docker compose |
| **Quantized deployment** | 5 GGUF quantization levels from Q8_0 (best quality) to Q4_K_S (smallest) |
| **Rigorous evaluation** | 3 medical benchmarks: PubMedQA, MedQA USMLE, MedMCQA |
| **Reproducible by design** | DVC data versioning, W&B experiment tracking, seed-controlled runs |

---

## Key Results

| Model Variant | PubMedQA (Acc) | MedQA USMLE (Acc) | MedMCQA (Acc) | Latency (p95) |
|:--------------|:--------------:|:------------------:|:-------------:|:-------------:|
| Base Mistral-7B | ~38% | ~32% | ~30% | 45 ms |
| + QLoRA SFT | ~52% | ~45% | ~42% | 48 ms |
| + DPO Alignment | ~55% | ~48% | ~45% | 48 ms |
| + Hybrid RAG | ~62% | ~52% | ~48% | 120 ms |

> *Target metrics. Actual results will be logged to the [W&B Dashboard](https://wandb.ai) and populated in `reports/benchmark_results.csv` after training.*

---

## Architecture

```mermaid
graph TB
    subgraph "Data Pipeline"
        A["HuggingFace Datasets<br/>(60K medical QA)"] --> B[Data Ingestion]
        B --> C["Preprocessing<br/>MinHash Dedup + Cleaning"]
        C --> D["Train / Val / Test<br/>(80/10/10 split)"]
    end

    subgraph "Training Pipeline"
        D --> E["QLoRA SFT<br/>LoRA r=16, alpha=32<br/>NF4 4-bit"]
        E --> F["DPO Alignment<br/>beta=0.1, GPT-4 scored pairs"]
        F --> G["GGUF Quantization<br/>Q4_K_S to Q8_0"]
    end

    subgraph "RAG Pipeline"
        H["PubMed Corpus<br/>(211K abstracts)"] --> I["BGE-large-en-v1.5<br/>Embeddings + FAISS IVF"]
        I --> J["Hybrid Retriever<br/>Dense 0.7 + BM25 0.3"]
        J --> K["Cross-Encoder Reranker<br/>ms-marco-MiniLM"]
    end

    subgraph "Serving Layer"
        G --> L[GGUF Model via llama.cpp]
        K --> M["RAG Generator<br/>+ Safety Disclaimers"]
        L --> M
        M --> N["FastAPI :8000<br/>Gradio :7860"]
    end

    subgraph "Evaluation Suite"
        E --> O["PubMedQA<br/>MedQA USMLE<br/>MedMCQA"]
        F --> O
        M --> O
        O --> P["W&B Dashboard<br/>+ CSV Reports"]
    end

    style A fill:#e3f2fd
    style E fill:#fff3e0
    style F fill:#fff3e0
    style G fill:#fff3e0
    style I fill:#e8f5e9
    style N fill:#fce4ec
    style P fill:#f3e5f5
```

### Pipeline Stage Details

<table>
<tr>
<th>Stage</th>
<th>Method</th>
<th>Key Hyperparameters</th>
<th>Compute</th>
</tr>
<tr>
<td><strong>SFT</strong></td>
<td>QLoRA with TRL SFTTrainer</td>
<td>

- LoRA: r=16, alpha=32, all projection layers
- 4-bit NF4 + double quantization
- LR: 2e-4, cosine schedule, 3% warmup
- Effective batch: 32 (4 x 8 grad accum)
- BF16 mixed precision, 2048 max seq len

</td>
<td>~4-6 hrs on RTX 3090</td>
</tr>
<tr>
<td><strong>DPO</strong></td>
<td>Direct Preference Optimization via TRL DPOTrainer</td>
<td>

- Beta: 0.1 (KL penalty)
- 5-10K preference pairs (GPT-4 scored)
- LR: 5e-5, cosine schedule, 10% warmup
- Effective batch: 32 (2 x 16 grad accum)
- Frozen SFT reference model

</td>
<td>~2-3 hrs on RTX 3090</td>
</tr>
<tr>
<td><strong>RAG</strong></td>
<td>Hybrid dense + sparse retrieval with cross-encoder reranking</td>
<td>

- Dense: FAISS IVF-PQ, BGE-large-en-v1.5 (1024-dim)
- Sparse: BM25 via rank-bm25
- Fusion: Reciprocal Rank Fusion (dense=0.7, sparse=0.3)
- Reranker: ms-marco-MiniLM-L-12-v2 (top-50 &rarr; top-5)

</td>
<td>~30-60 min index build</td>
</tr>
<tr>
<td><strong>Quantization</strong></td>
<td>GGUF export via llama.cpp</td>
<td>

- Q8_0: Best quality (~7.5 GB)
- Q6_K: Good quality (~5.5 GB)
- Q5_K_M: Balanced (~4.5 GB)
- Q4_K_M: Medium quality (~4.0 GB)
- Q4_K_S: Smallest size (~3.5 GB)
- 256-sample importance-matrix calibration

</td>
<td>~10-15 min per level</td>
</tr>
</table>

---

## Quick Start

### Prerequisites

| Requirement | Minimum | How to Check |
|-------------|---------|--------------|
| Python | 3.10+ | `python3 --version` |
| Git | Any recent | `git --version` |
| NVIDIA GPU | 24 GB VRAM (RTX 3090/4090) | `nvidia-smi` |
| NVIDIA Drivers | 525+ | `nvidia-smi` (top row) |
| CUDA Toolkit | 12.1+ | `nvcc --version` |

> **CPU-only mode:** Training requires a GPU, but inference is supported on CPU using GGUF-quantized models (see Step 6 in the pipeline).

### Step 1: Clone the Repository

```bash
git clone https://github.com/zubairashfaque/medalign.git
cd medalign
```

### Step 2: Create a Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate    # Linux / macOS
# .venv\Scripts\activate     # Windows (PowerShell)

pip install --upgrade pip
```

### Step 3: Install Dependencies

**Option A — Using Make (recommended):**

```bash
make install
# Runs: pip install -r requirements.txt -r requirements-dev.txt && pre-commit install
```

**Option B — Manual:**

```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt
pre-commit install
```

### Step 4: Set Up Environment Variables

```bash
cp .env.example .env
```

Edit `.env` and fill in your actual API keys:

| Variable | Where to Get It | Required For |
|----------|----------------|--------------|
| `OPENAI_API_KEY` | https://platform.openai.com/api-keys | DPO pair generation |
| `WANDB_API_KEY` | https://wandb.ai/authorize | Experiment tracking |
| `HF_TOKEN` | https://huggingface.co/settings/tokens | Downloading gated models (Mistral-7B) |
| `WANDB_PROJECT` | Your choice (default: `medalign`) | W&B project name |
| `WANDB_ENTITY` | Your W&B username | W&B entity |

Load the variables into your shell:

```bash
export $(grep -v '^#' .env | xargs)
```

### Step 5: Verify Installation

```bash
# Check PyTorch and CUDA
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA available: {torch.cuda.is_available()}')"

# Check key libraries
python -c "from trl import DPOTrainer; print('TRL ready')"
python -c "from transformers import AutoTokenizer; print('Transformers ready')"

# Run unit tests
make test
```

All unit tests should pass. If CUDA shows `False`, see [Troubleshooting](#troubleshooting-setup) below.

### Step 6: Log In to Hugging Face

```bash
huggingface-cli login --token $HF_TOKEN
```

Required to download Mistral-7B, which is a gated model on Hugging Face.

### Step 7: Log In to Weights & Biases

```bash
wandb login $WANDB_API_KEY
```

### Full Pipeline (Train &rarr; Evaluate &rarr; Serve)

```bash
# 1. Download and preprocess datasets
make ingest

# 2. Train with QLoRA SFT (~4-6 hours on RTX 3090)
make train-sft

# 3. Generate DPO preference pairs (requires OpenAI API key)
python scripts/generate_dpo_pairs.py --config configs/train/dpo.yaml

# 4. Run DPO alignment (~2-3 hours)
make train-dpo

# 5. Build FAISS index for RAG (~30-60 min)
make build-index

# 6. Export to GGUF quantized formats
make export-gguf

# 7. Run evaluation benchmarks
make evaluate

# 8. Launch the API
make serve            # FastAPI at localhost:8000
# OR
python scripts/gradio_demo.py   # Gradio at localhost:7860
```

### Docker Deployment

```bash
# Build and launch both API and Gradio services
make serve-docker

# Services:
#   API:    http://localhost:8000
#   Gradio: http://localhost:7860
#   Health: http://localhost:8000/health
```

### Troubleshooting Setup

<details>
<summary><strong>CUDA not detected (<code>torch.cuda.is_available()</code> returns False)</strong></summary>

1. Verify your NVIDIA driver is installed: `nvidia-smi`
2. Ensure CUDA toolkit is installed: `nvcc --version`
3. Reinstall PyTorch with CUDA support:
   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cu121
   ```
4. Check that the CUDA version matches your driver (see the [PyTorch compatibility matrix](https://pytorch.org/get-started/locally/))

</details>

<details>
<summary><strong><code>make install</code> fails with permission errors</strong></summary>

Ensure you are inside the virtual environment:
```bash
source .venv/bin/activate
which pip   # Should point to .venv/bin/pip
```

</details>

<details>
<summary><strong>Hugging Face download fails (403 / gated model)</strong></summary>

1. Visit the model page on Hugging Face and accept the license agreement
2. Verify your token: `huggingface-cli whoami`
3. Re-login: `huggingface-cli login --token $HF_TOKEN`

</details>

<details>
<summary><strong>Out of memory (OOM) during training</strong></summary>

- Reduce `per_device_train_batch_size` in `configs/train/sft.yaml` or `dpo.yaml`
- Ensure no other processes are using the GPU: `nvidia-smi`
- The default config targets 24 GB VRAM; GPUs with less memory need smaller batch sizes

</details>

---

## API Reference

### `POST /predict` -- Generate a Medical QA Response

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What are the first-line treatments for type 2 diabetes?",
    "use_rag": true,
    "max_tokens": 512,
    "temperature": 0.7
  }'
```

**Response:**
```json
{
  "answer": "First-line treatment for type 2 diabetes includes metformin... [Source 1] [Source 2]",
  "sources": [
    {"index": 1, "text": "Metformin is recommended as initial...", "score": 0.89},
    {"index": 2, "text": "Guidelines suggest lifestyle modifications...", "score": 0.82}
  ],
  "confidence": 0.85,
  "model": "medalign",
  "use_rag": true
}
```

### `GET /health` -- Health Check

```bash
curl http://localhost:8000/health
```
```json
{"status": "healthy", "model_loaded": true, "index_loaded": true, "version": "0.1.0"}
```

### `POST /explain` -- Retrieval Source Explanation

```bash
curl -X POST http://localhost:8000/explain \
  -H "Content-Type: application/json" \
  -d '{"question": "How does metformin work?", "top_k": 5}'
```

### `GET /metrics` -- Service Metrics

```bash
curl http://localhost:8000/metrics
```

---

## Training Data

MedAlign is trained on **60,000 curated medical QA pairs** from three clinical datasets:

| Dataset | Source | Samples | Content |
|---------|--------|--------:|---------|
| Medical Flashcards | `medalpaca/medical_meadow_medical_flashcards` | 30,000 | Medical knowledge flashcards |
| WikiDoc | `medalpaca/medical_meadow_wikidoc` | 10,000 | Medical encyclopedia entries |
| ChatDoctor | `lavita/ChatDoctor-HealthCareMagic-100k` | 20,000 | Patient-doctor conversations |

### Preprocessing Pipeline

1. **Text Cleaning** -- Unicode normalization, HTML/URL removal, whitespace normalization
2. **MinHash Deduplication** -- Remove near-duplicates (Jaccard threshold 0.85)
3. **Length Filtering** -- Remove entries <50 or >4,096 characters
4. **Schema Validation** -- Pydantic-enforced field presence and type checking
5. **Stratified Splitting** -- 80% train / 10% validation / 10% test

### Evaluation Benchmarks

| Benchmark | Source | Samples | Task | Metric |
|-----------|--------|--------:|------|--------|
| **PubMedQA** | `qiaojin/PubMedQA` (pqa_labeled) | 500 | Yes/No/Maybe classification | Accuracy + Macro-F1 |
| **MedQA USMLE** | `GBaker/MedQA-USMLE-4-options` | 1,273 | 4-option MCQ | Accuracy |
| **MedMCQA** | `openlifescienceai/medmcqa` | 4,183 | 4-option MCQ | Accuracy |

### RAG Corpus

| Corpus | Source | Purpose |
|--------|--------|---------|
| PubMedQA Abstracts | `qiaojin/PubMedQA` | FAISS index for evidence retrieval |

---

## Configuration System

All hyperparameters are externalized into YAML files -- **nothing is hardcoded in source code**. Configs support variable interpolation and hierarchical merging via [OmegaConf](https://omegaconf.readthedocs.io/).

```
configs/
├── base.yaml                    # Shared defaults (seed, device, logging, paths)
├── train/
│   ├── sft.yaml                 # QLoRA SFT hyperparameters
│   └── dpo.yaml                 # DPO alignment hyperparameters
├── model/
│   └── backbone.yaml            # Base model ID, architecture params, alternatives
├── data/
│   ├── datasets.yaml            # HF dataset IDs, splits, sample sizes
│   └── preprocessing.yaml       # Tokenizer, ChatML template, dedup/filter settings
├── inference/
│   ├── quantization.yaml        # GGUF levels (Q8_0 to Q4_K_S), calibration
│   └── serving.yaml             # API config, model path, RAG settings, rate limits
└── experiment/
    ├── baseline.yaml            # Evaluate base Mistral-7B (no fine-tuning)
    └── full_pipeline.yaml       # Evaluate all stages: base -> SFT -> DPO -> RAG
```

**Example -- overriding config at runtime:**
```bash
# Train with different learning rate
python scripts/train.py --config configs/train/sft.yaml
# Config values can be composed and overridden programmatically via OmegaConf
```

---

## Project Structure

```
medalign/
│
├── .github/workflows/
│   ├── ci.yml                        # PR: lint (ruff, black, mypy) + unit tests
│   └── model-eval.yml                # On tag v*: run full benchmark suite
│
├── configs/                          # ALL hyperparameters (never hardcoded)
│   ├── base.yaml                     # Shared: seed=42, bf16, W&B project
│   ├── train/sft.yaml                # QLoRA SFT: lr=2e-4, LoRA r=16
│   ├── train/dpo.yaml                # DPO: beta=0.1, lr=5e-5
│   ├── model/backbone.yaml           # Mistral-7B / Llama 3.1 8B
│   ├── data/datasets.yaml            # HF dataset IDs and sample sizes
│   ├── data/preprocessing.yaml       # ChatML template, dedup, filtering
│   ├── inference/quantization.yaml   # GGUF levels Q8_0 to Q4_K_S
│   ├── inference/serving.yaml        # API config, RAG toggle, rate limits
│   └── experiment/*.yaml             # Baseline and full pipeline eval configs
│
├── data/                             # DVC-tracked (not in Git)
│   ├── raw/                          # Untouched source data
│   ├── processed/{train,val,test}/   # Cleaned, split, tokenized
│   ├── features/                     # FAISS index, embeddings
│   ├── external/                     # RAG corpus, eval benchmarks
│   └── interim/                      # Temporary processing artifacts
│
├── src/                              # Importable Python package
│   ├── data/                         # loaders, preprocessing, tokenizers, validators, splitters
│   ├── models/
│   │   ├── backbones/language.py     # QLoRA model loading (BnB 4-bit + PEFT LoRA)
│   │   ├── model_factory.py          # build_model(config, mode="train"|"inference")
│   │   └── losses.py                 # DPO loss function
│   ├── training/
│   │   ├── sft_trainer.py            # TRL SFTTrainer wrapper + ChatML formatting
│   │   ├── dpo_trainer.py            # TRL DPOTrainer with frozen reference model
│   │   ├── callbacks.py              # MemoryMonitorCallback (VRAM), LoggingCallback
│   │   ├── optimizers.py             # AdamW + cosine scheduler
│   │   └── metrics.py               # Token-level accuracy, perplexity
│   ├── evaluation/
│   │   ├── benchmarks/               # pubmedqa.py, medqa.py, medmcqa.py
│   │   ├── evaluator.py             # Orchestrates all benchmarks, logs to W&B
│   │   ├── metrics.py               # accuracy, macro-F1, ROUGE-1/2/L
│   │   └── comparison.py            # Model-vs-model comparison table generator
│   ├── rag/
│   │   ├── indexer.py               # FAISS IVF index from PubMed + BGE embeddings
│   │   ├── retriever.py             # HybridRetriever: FAISS + BM25 + RRF
│   │   ├── reranker.py              # CrossEncoderReranker: ms-marco-MiniLM
│   │   ├── generator.py             # RAG prompt builder + citation + safety disclaimer
│   │   └── pipeline.py              # MedAlignRAGPipeline: retrieve->rerank->generate
│   ├── quantization/
│   │   ├── gguf_exporter.py         # HF-to-GGUF conversion + multi-level quantization
│   │   └── benchmark.py             # Latency, size, accuracy benchmarking per level
│   ├── serving/
│   │   ├── app.py                   # FastAPI factory + ModelState container
│   │   ├── routes/{predict,health,explain}.py
│   │   ├── schemas.py               # Pydantic v2 request/response models
│   │   └── model_loader.py          # GGUF loading via llama-cpp-python
│   ├── monitoring/
│   │   └── drift_detector.py        # Input/output distribution monitoring
│   └── utils/
│       ├── config.py                # OmegaConf loader with defaults merging
│       ├── seed.py                  # set_seed(42) across torch/numpy/random
│       ├── device.py                # GPU detection, VRAM monitoring
│       ├── logging.py               # Loguru + optional W&B init
│       ├── io.py                    # JSON/YAML/pickle save/load helpers
│       └── registry.py              # Class registry pattern (models, trainers, benchmarks)
│
├── scripts/                         # CLI entry points
│   ├── train.py                     # SFT / DPO training dispatcher
│   ├── evaluate.py                  # Run benchmarks for a single model
│   ├── run_benchmark.py             # Compare all pipeline stages
│   ├── ingest_data.py               # Download & preprocess SFT, RAG, eval data
│   ├── build_index.py               # Build FAISS index from RAG corpus
│   ├── export_model.py              # Export to GGUF at specified quantization levels
│   ├── generate_dpo_pairs.py        # Generate preference pairs with GPT-4 scoring
│   └── gradio_demo.py              # Gradio chat UI with RAG toggle
│
├── tests/                           # 34 tests, all passing
│   ├── conftest.py                  # Fixtures: tiny_config, dummy_sft_dataset (10 samples)
│   ├── unit/                        # 29 tests -- config, loaders, preprocessing, tokenizers, schemas, metrics, models
│   ├── integration/                 # FastAPI TestClient tests (health, predict, explain)
│   └── smoke/                       # End-to-end pipeline smoke tests
│
├── infrastructure/
│   ├── docker/
│   │   ├── Dockerfile.serve         # python:3.10-slim (lightweight serving)
│   │   └── Dockerfile.train         # nvidia/cuda:12.1.0 (GPU training)
│   └── docker-compose.yml           # api (:8000) + gradio (:7860)
│
├── models/                          # DVC-tracked (not in Git)
│   ├── checkpoints/                 # Training checkpoints (SFT, DPO)
│   ├── final/                       # Merged best models (SFT, DPO)
│   └── exported/                    # GGUF quantized models
│
├── reports/
│   ├── figures/                     # Generated plots (committed to Git)
│   └── benchmark_results.csv        # Model comparison table
│
├── docs/
│   ├── architecture.md              # System design + Mermaid diagram
│   └── data_dictionary.md           # Column definitions for all datasets
│
├── notebooks/                       # Jupyter notebooks (numbered, import from src/)
├── Makefile                         # 15 targets: install, lint, test, train, evaluate, serve...
├── pyproject.toml                   # Tooling config (black, ruff, mypy, pytest, coverage)
├── requirements.txt                 # 26 production dependencies
├── requirements-dev.txt             # Dev dependencies (pytest, black, ruff, mypy, jupyter)
├── dvc.yaml                         # 4 DVC pipeline stages
├── .pre-commit-config.yaml          # black, ruff, isort, mypy hooks
├── .env.example                     # API key template
└── .gitignore                       # data/, models/, mlruns/, wandb/, .env
```

---

## Technology Stack

| Category | Technology | Version | Purpose |
|----------|-----------|---------|---------|
| **Base Model** | Mistral-7B | v0.1 | Foundation language model |
| **Alternative** | Llama 3.1 8B | -- | Drop-in replacement backbone |
| **Fine-tuning** | PEFT (QLoRA) | >=0.7.0 | Parameter-efficient LoRA adapters |
| **Quantization (train)** | bitsandbytes | >=0.41.0 | NF4 4-bit training quantization |
| **Training Framework** | TRL | >=0.7.0 | SFTTrainer + DPOTrainer |
| **Alignment** | DPO | -- | Direct Preference Optimization |
| **Dense Retrieval** | FAISS | >=1.7.4 | Approximate nearest neighbor search |
| **Sparse Retrieval** | rank-bm25 | >=0.2.2 | BM25 term-frequency search |
| **Embeddings** | BGE-large-en-v1.5 | -- | 1024-dim sentence embeddings |
| **Reranking** | Cross-Encoder | ms-marco-MiniLM | Query-document relevance scoring |
| **Quantization (deploy)** | llama.cpp / GGUF | -- | Efficient CPU/GPU inference |
| **API** | FastAPI | >=0.108.0 | REST API (predict, health, explain) |
| **Chat UI** | Gradio | >=4.0.0 | Interactive chat interface |
| **Validation** | Pydantic v2 | >=2.5.0 | Request/response schema enforcement |
| **Config** | OmegaConf | >=2.3.0 | YAML config with interpolation |
| **Experiment Tracking** | Weights & Biases | >=0.16.0 | Training metrics, hyperparams, artifacts |
| **Data Versioning** | DVC | >=3.30.0 | Reproducible datasets and models |
| **Logging** | Loguru | >=0.7.0 | Structured logging with colors |
| **Metrics** | rouge-score, RAGAS | -- | ROUGE-1/2/L, faithfulness, relevancy |
| **Linting** | Ruff + Black + isort | -- | Code quality (line-length=100) |
| **Type Checking** | mypy | >=1.8.0 | Static type analysis |
| **Testing** | pytest + pytest-cov | -- | Unit, integration, smoke tests |
| **CI/CD** | GitHub Actions | -- | Lint + test on PR, benchmark on tag |
| **Containerization** | Docker + Compose | -- | Reproducible deployment |

---

## Makefile Commands

The `Makefile` is the universal interface -- every workflow is a single command:

| Command | Description |
|---------|-------------|
| `make install` | Install all dependencies + pre-commit hooks |
| `make lint` | Run ruff, black (check), and mypy |
| `make format` | Auto-format with black, isort, ruff --fix |
| `make test` | Run unit tests with coverage |
| `make test-all` | Run unit + integration tests |
| `make test-smoke` | Run smoke tests (end-to-end pipeline) |
| `make ingest` | Download and preprocess all datasets (SFT + RAG + eval) |
| `make train-sft` | QLoRA SFT training |
| `make train-dpo` | DPO alignment training |
| `make build-index` | Build FAISS index from RAG corpus |
| `make evaluate` | Run evaluation benchmarks |
| `make benchmark` | Compare all model checkpoints |
| `make export-gguf` | Export to GGUF (Q4_K_M, Q5_K_M, Q8_0) |
| `make serve` | Launch FastAPI at localhost:8000 (hot reload) |
| `make serve-docker` | Launch full stack via Docker Compose |
| `make clean` | Remove .pyc, __pycache__, build artifacts |

---

## Testing

The test suite is structured into three tiers:

```
tests/
├── conftest.py              # Shared fixtures (tiny_config, dummy dataset)
├── unit/                    # 29 tests -- fast, CPU-only, mocked externals
│   ├── test_config.py       # Config loading, merging, interpolation, saving
│   ├── test_data_loaders.py # Dataset loading with mocked HF downloads
│   ├── test_preprocessing.py# Text cleaning, dedup, filtering, pipeline
│   ├── test_tokenizers.py   # ChatML formatting, structure order
│   ├── test_schemas.py      # Pydantic validation (SFT, DPO, Eval samples)
│   ├── test_metrics.py      # Accuracy, macro-F1, ROUGE with known values
│   └── test_models.py       # Model factory, LoRA config, BnB config (mocked)
├── integration/             # FastAPI TestClient tests
│   └── test_serving_api.py  # Health, predict, explain endpoints
└── smoke/                   # End-to-end pipeline verification
    └── test_full_pipeline.py# Config -> preprocessing -> formatting -> metrics -> schemas
```

```bash
# Run unit tests (fast, <1s)
make test

# Run everything
make test-all

# Run with verbose output
pytest tests/ -v --tb=short
```

**Test design principles:**
- All unit tests are **CPU-only** -- no GPU required, no network calls
- External dependencies (HuggingFace, W&B) are **mocked** with `unittest.mock.patch`
- GPU-dependent tests use `pytest.importorskip` to gracefully skip
- Tests run in **< 0.5 seconds** for fast CI iteration
- Fixtures provide a **10-sample dummy medical QA dataset** for pipeline testing

---

## VRAM Management

MedAlign is designed for **24 GB GPUs** (RTX 3090/4090). Key memory optimizations:

| Technique | VRAM Savings | Implementation |
|-----------|:------------:|----------------|
| **QLoRA 4-bit NF4** | ~75% model weight reduction | `bitsandbytes` NF4 quantization (~4 GB for 7B params) |
| **LoRA adapters** | Train only ~0.5% of parameters | `peft` LoRA r=16 on all projection layers |
| **Gradient accumulation** | Reduced batch memory | Effective batch=32 via 4 x 8 (SFT) or 2 x 16 (DPO) |
| **BF16 mixed precision** | 50% activation memory | `torch.bfloat16` compute dtype |
| **Double quantization** | Additional ~0.3 GB savings | `bnb_4bit_use_double_quant: true` |
| **VRAM monitoring** | Proactive OOM prevention | `MemoryMonitorCallback` alerts at 22 GB threshold |

**Expected peak VRAM usage:** ~16-18 GB during SFT training

---

## Experiment Tracking

All training runs are logged to **Weights & Biases**:

```yaml
# configs/base.yaml
logging:
  wandb:
    enabled: true
    project: medalign
    entity: zubairashfaque
```

**Tracked artifacts:**
- Training loss curves (SFT + DPO)
- Evaluation metrics per benchmark (PubMedQA, MedQA, MedMCQA)
- VRAM usage over time
- Hyperparameter configs (auto-logged)
- Model checkpoints (via DVC)
- Quantization Pareto curves (accuracy vs. size)

---

## DVC Pipeline

Data and model artifacts are versioned with [DVC](https://dvc.org/):

```yaml
# dvc.yaml
stages:
  ingest_sft_data:      # Download + preprocess SFT training data
  ingest_rag_corpus:    # Download PubMed corpus for RAG
  ingest_eval_data:     # Download benchmark datasets
  build_index:          # Build FAISS index from RAG corpus
```

```bash
# Reproduce the data pipeline
dvc repro

# Check pipeline status
dvc status

# Pull cached data (after initial setup)
dvc pull
```

---

## Monitoring & Drift Detection

The `DriftDetector` class tracks production request distributions:

```python
from src.monitoring.drift_detector import DriftDetector

detector = DriftDetector(window_size=1000)
detector.set_baseline()  # Capture initial distribution

# After serving requests...
drift_report = detector.check_drift(threshold=0.3)
# {"drift_detected": true, "alerts": ["avg_input_length: 45.2% change"]}
```

**Monitored signals:**
- Input text length distribution
- Output text length distribution
- Average confidence scores
- Threshold-based alerting (configurable, default 30% relative change)

---

## Docker Deployment

### Serving Image (lightweight)

```dockerfile
# infrastructure/docker/Dockerfile.serve
FROM python:3.10-slim
# Includes health check: curl -f http://localhost:8000/health
```

### Training Image (GPU)

```dockerfile
# infrastructure/docker/Dockerfile.train
FROM nvidia/cuda:12.1.0-devel-ubuntu22.04
# Full training environment with CUDA support
```

### Docker Compose

```bash
# Launch API + Gradio
docker-compose -f infrastructure/docker-compose.yml up --build

# Services:
#   api:    http://localhost:8000  (FastAPI REST)
#   gradio: http://localhost:7860  (Chat interface)
```

---

## CI/CD Pipelines

### On Every Pull Request (`ci.yml`)
1. Lint with **ruff** (import sorting, style, typing)
2. Format check with **black** (line-length=100)
3. Type check with **mypy**
4. Run **unit tests** with coverage (timeout: 60s)

### On Git Tag `v*` (`model-eval.yml`)
1. Run **full benchmark suite** across all checkpoints
2. Upload results to GitHub Artifacts
3. Log metrics to W&B

### Pre-commit Hooks (`.pre-commit-config.yaml`)
- **black** -- auto-format on commit
- **ruff** -- lint + auto-fix on commit
- **isort** -- import sorting on commit
- **mypy** -- type checking on commit

---

## Reproducibility

Every run is fully reproducible:

| Component | Mechanism |
|-----------|-----------|
| **Random seeds** | `set_seed(42)` controls torch, numpy, random, CUDA, Python hash |
| **Config versioning** | All hyperparameters in Git-tracked YAML files |
| **Data versioning** | DVC tracks exact dataset versions with content hashes |
| **Dependency pinning** | `requirements.txt` with minimum version constraints |
| **Deterministic training** | `torch.backends.cudnn.deterministic = True` |
| **Tagged releases** | Git tags (`v0.1-scaffold`, `v0.2-sft`, `v1.0-release`) |

---

## Safety & Disclaimers

MedAlign includes built-in safety mechanisms:

- **System prompt** instructs the model to provide evidence-based answers and recommend consulting healthcare professionals
- **Safety disclaimer** is automatically appended to all generated responses
- **RAG citations** require `[Source N]` notation for traceable evidence
- **Confidence scores** indicate retrieval quality (0.0 to 1.0)

> **This system is for educational and research purposes only. It is NOT a substitute for professional medical advice, diagnosis, or treatment.**

---

## Roadmap

- [x] Phase 1: Project scaffolding, config system, data pipeline, CI/CD, tests
- [x] Phase 2: Model loading, SFT/DPO trainers, evaluation suite, quantization
- [x] Phase 3: RAG pipeline, FastAPI/Gradio serving, Docker, monitoring
- [ ] Train SFT model and log baseline benchmarks
- [ ] Generate DPO preference pairs and run alignment
- [ ] Build FAISS index and evaluate RAG improvements
- [ ] Export GGUF models and create quantization Pareto analysis
- [ ] Create Jupyter notebooks (00-06)
- [ ] Deploy to HuggingFace Spaces
- [ ] Publish trained model to HuggingFace Hub

---

## References

- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) (Dettmers et al., 2023)
- [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) (Rafailov et al., 2023)
- [Mistral 7B](https://arxiv.org/abs/2310.06825) (Jiang et al., 2023)
- [BGE Embeddings](https://arxiv.org/abs/2309.07597) (Xiao et al., 2023)
- [RAGAS: Automated Evaluation of RAG](https://arxiv.org/abs/2309.15217) (Es et al., 2023)
- [PubMedQA](https://arxiv.org/abs/1909.06146) (Jin et al., 2019)
- [MedQA](https://arxiv.org/abs/2009.13081) (Jin et al., 2020)

---

## License

This project is licensed under the **MIT License**. See [LICENSE](LICENSE) for details.

---

## Author

**Zubair Ashfaque** ([@zubairashfaque](https://github.com/zubairashfaque))
