.PHONY: install lint test test-smoke ingest train-sft train-dpo build-index evaluate benchmark export-gguf serve serve-docker clean

install:
	pip install -r requirements.txt -r requirements-dev.txt
	pre-commit install

lint:
	ruff check src/ tests/ scripts/
	black --check src/ tests/ scripts/
	mypy src/

format:
	black src/ tests/ scripts/
	isort src/ tests/ scripts/
	ruff check --fix src/ tests/ scripts/

test:
	pytest tests/unit/ -v --cov=src --cov-report=term-missing

test-all:
	pytest tests/unit/ tests/integration/ -v --cov=src --cov-report=term-missing

test-smoke:
	pytest tests/smoke/ -v

ingest:
	python scripts/ingest_data.py --type sft
	python scripts/ingest_data.py --type rag
	python scripts/ingest_data.py --type eval

train-sft:
	python scripts/train.py --config configs/train/sft.yaml

train-dpo:
	python scripts/train.py --config configs/train/dpo.yaml

build-index:
	python scripts/build_index.py --config configs/base.yaml

evaluate:
	python scripts/evaluate.py --config configs/experiment/baseline.yaml

benchmark:
	python scripts/run_benchmark.py --all-checkpoints

export-gguf:
	python scripts/export_model.py --format gguf --levels Q4_K_M Q5_K_M Q8_0

serve:
	uvicorn src.serving.app:app --host 0.0.0.0 --port 8000 --reload

serve-docker:
	docker-compose -f infrastructure/docker-compose.yml up --build

clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	rm -rf .pytest_cache .mypy_cache dist build
