# MedAlign Data Dictionary

## SFT Training Data

| Column | Type | Description |
|--------|------|-------------|
| `instruction` | string | Medical question or instruction from the user |
| `output` | string | Expected model response with medical information |

## DPO Preference Pairs

| Column | Type | Description |
|--------|------|-------------|
| `prompt` | string | Medical question |
| `chosen` | string | Preferred (higher quality) response |
| `rejected` | string | Non-preferred (lower quality) response |

## Evaluation Benchmarks

### PubMedQA
| Column | Type | Description |
|--------|------|-------------|
| `question` | string | Biomedical research question |
| `context` | string | PubMed abstract context |
| `final_decision` | string | Answer: yes/no/maybe |

### MedQA USMLE
| Column | Type | Description |
|--------|------|-------------|
| `question` | string | USMLE-style medical question |
| `options` | dict | Answer options (A, B, C, D) |
| `answer_idx` | string | Correct answer key |

### MedMCQA
| Column | Type | Description |
|--------|------|-------------|
| `question` | string | Medical MCQ question |
| `opa/opb/opc/opd` | string | Answer options |
| `cop` | int | Correct option (0-3) |

## Data Locations

| Dataset | Path | Tracked By |
|---------|------|-----------|
| Raw downloads | `data/raw/` | DVC |
| Processed SFT (train) | `data/processed/train/` | DVC |
| Processed SFT (val) | `data/processed/validation/` | DVC |
| Processed SFT (test) | `data/processed/test/` | DVC |
| RAG corpus | `data/external/rag_corpus/` | DVC |
| Eval benchmarks | `data/external/eval/` | DVC |
| FAISS index | `data/features/faiss_index/` | DVC |
