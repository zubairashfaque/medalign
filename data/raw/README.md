# MedAlign Data Sources

## SFT Training Data
Downloaded automatically via `make ingest`. Sources:
- **Medical Flashcards** (`medalpaca/medical_meadow_medical_flashcards`) - 30K samples
- **WikiDoc** (`medalpaca/medical_meadow_wikidoc`) - 10K samples
- **ChatDoctor** (`lavita/ChatDoctor-HealthCareMagic-100k`) - 20K samples

## Evaluation Benchmarks
- **PubMedQA** (`qiaojin/PubMedQA`, pqa_labeled) - 500 test samples
- **MedQA USMLE** (`GBaker/MedQA-USMLE-4-options`) - 1,273 MCQs
- **MedMCQA** (`openlifescienceai/medmcqa`) - 6,100 MCQs

## RAG Corpus
- **PubMedQA abstracts** - Used for building the retrieval index

## Usage
```bash
make ingest  # Downloads all datasets
```

All data is tracked by DVC, not Git. Run `dvc pull` to restore cached data.
