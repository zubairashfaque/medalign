# MedAlign Architecture

## System Overview

MedAlign is a domain-adaptive medical LLM built through a complete post-training pipeline.

## Architecture Diagram

```mermaid
graph TB
    subgraph "Data Pipeline"
        A[HuggingFace Datasets] --> B[Data Ingestion]
        B --> C[Preprocessing & Dedup]
        C --> D[Train/Val/Test Split]
    end

    subgraph "Training Pipeline"
        D --> E[QLoRA SFT]
        E --> F[DPO Alignment]
        F --> G[GGUF Quantization]
    end

    subgraph "RAG Pipeline"
        H[PubMed Corpus] --> I[Embedding + FAISS Index]
        I --> J[Hybrid Retriever]
        J --> K[Cross-Encoder Reranker]
    end

    subgraph "Serving"
        G --> L[GGUF Model Loading]
        K --> M[RAG Generator]
        L --> M
        M --> N[FastAPI / Gradio]
    end

    subgraph "Evaluation"
        E --> O[PubMedQA / MedQA / MedMCQA]
        F --> O
        M --> O
        O --> P[W&B Dashboard]
    end
```

## Module Descriptions

| Module | Purpose |
|--------|---------|
| `src/data/` | Data loading, preprocessing, tokenization, validation, splitting |
| `src/models/` | Model architecture, LoRA config, model factory |
| `src/training/` | SFT and DPO training loops with callbacks |
| `src/evaluation/` | Benchmark runners (PubMedQA, MedQA, MedMCQA) and metrics |
| `src/rag/` | Hybrid retrieval (FAISS + BM25), cross-encoder reranking, generation |
| `src/quantization/` | GGUF export and quantization benchmarking |
| `src/serving/` | FastAPI application with predict/health/explain routes |
| `src/monitoring/` | Drift detection for production monitoring |
| `src/utils/` | Config, logging, seeding, device management, I/O |

## Training Pipeline

1. **QLoRA SFT** - Fine-tune Mistral-7B with 4-bit NF4 quantization and LoRA adapters on 60K medical QA pairs
2. **DPO Alignment** - Align model preferences using 5-10K GPT-4-scored preference pairs
3. **GGUF Quantization** - Export to multiple quantization levels (Q4_K_M through Q8_0) for efficient inference

## RAG Pipeline

1. **Indexing** - Embed PubMed abstracts with BGE-large-en-v1.5, store in FAISS IVF-PQ index
2. **Retrieval** - Hybrid dense (FAISS, weight=0.7) + sparse (BM25, weight=0.3) with reciprocal rank fusion
3. **Reranking** - Cross-encoder (ms-marco-MiniLM-L-12-v2) re-ranks top-50 to top-10
4. **Generation** - Context-augmented prompting with citation requirements and safety disclaimers
