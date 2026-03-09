"""Shared test fixtures for MedAlign test suite."""

import pytest
from datasets import Dataset
from omegaconf import OmegaConf


@pytest.fixture
def tiny_config():
    """Minimal config for testing."""
    return OmegaConf.create(
        {
            "project": {"name": "medalign-test", "version": "0.1.0", "seed": 42},
            "device": {"accelerator": "cpu", "precision": "32", "num_workers": 0},
            "logging": {
                "level": "DEBUG",
                "wandb": {"enabled": False, "project": "test", "entity": "test"},
            },
            "paths": {
                "data_dir": "data/",
                "output_dir": "models/",
                "reports_dir": "reports/",
            },
        }
    )


@pytest.fixture
def dummy_sft_dataset():
    """Create a tiny SFT dataset for testing (10 samples)."""
    return Dataset.from_dict(
        {
            "instruction": [
                "What is hypertension?",
                "Explain diabetes mellitus type 2.",
                "What are the symptoms of COVID-19?",
                "How does aspirin work?",
                "What is the treatment for pneumonia?",
                "Describe the function of the liver.",
                "What causes anemia?",
                "How is asthma diagnosed?",
                "What is a stroke?",
                "Explain the role of insulin.",
            ],
            "output": [
                "Hypertension is a condition where blood pressure is consistently elevated above 130/80 mmHg.",
                "Type 2 diabetes is a metabolic disorder characterized by insulin resistance and high blood sugar.",
                "Common symptoms include fever, cough, fatigue, and loss of taste or smell.",
                "Aspirin works by inhibiting cyclooxygenase enzymes, reducing prostaglandin synthesis.",
                "Treatment typically includes antibiotics, rest, fluids, and in severe cases hospitalization.",
                "The liver detoxifies chemicals, metabolizes drugs, and produces bile for digestion.",
                "Anemia is caused by insufficient red blood cells or hemoglobin, often due to iron deficiency.",
                "Asthma is diagnosed through spirometry, peak flow tests, and symptom assessment.",
                "A stroke occurs when blood flow to the brain is interrupted, causing cell death.",
                "Insulin regulates blood glucose by facilitating cellular uptake of glucose from the bloodstream.",
            ],
        }
    )


@pytest.fixture
def datasets_config():
    """Config for dataset loading tests."""
    return OmegaConf.create(
        {
            "sft": {
                "datasets": [
                    {
                        "name": "test_dataset",
                        "source": "test/source",
                        "split": "train",
                        "sample_size": 10,
                        "columns": {"input": "instruction", "output": "output"},
                    }
                ]
            },
            "rag": {
                "corpus": [
                    {
                        "name": "test_corpus",
                        "source": "test/corpus",
                        "subset": None,
                        "split": "train",
                    }
                ]
            },
            "eval": {
                "benchmarks": [
                    {
                        "name": "test_bench",
                        "source": "test/bench",
                        "subset": None,
                        "split": "test",
                        "num_samples": 10,
                        "task": "classification",
                        "labels": ["yes", "no"],
                    }
                ]
            },
        }
    )
