# Bestseller discovery

A local research pipeline testing whether title-embedding proximity to known Amazon bestsellers adds information beyond category membership and lexical overlap. It supports frozen MiniLM/EmbeddingGemma retrieval and classifiers, plus **text-only EmbeddingGemma 2 LoRA+BCE**, evaluated with a supervised head and independently through adapted-embedding retrieval.

The target is the observed `isBestSeller` badge. An unbadged product is not proven unsuccessful; similarity is not a calibrated sales probability. Snapshot evaluation does not demonstrate future sales or transfer to supplier catalogs.

## Setup

Use a Python **3.12** venv or Conda environment. Install the PyTorch platform build first, then the project. On an NVIDIA machine with a compatible CUDA 13.0 driver:

```text
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -e ".[dev]"
python -m bestseller doctor
```

See [SETUP.md](docs/SETUP.md) for Windows/Linux environment creation, CPU testing, GPU verification and troubleshooting. RTX 4060 execution was not tested on the original Intel Arc/CPU machine; [GPU_UPGRADE_STATUS.md](docs/GPU_UPGRADE_STATUS.md) records actual evidence.

Place **`archive.zip` beside `pyproject.toml` and `run.py`**. Its expected member is `amz_uk_processed_data.csv`; no extraction is needed. Transfer it separately because it is ignored by Git. Custom ZIP/CSV paths are supported through `--data` or `BESTSELLER_DATA`. See [DATA.md](docs/DATA.md) for the checksum, schema and split reuse.

## Run

```text
python -m pytest -q
python -m bestseller run --preset smoke
python -m bestseller train --preset 2h --method lora_bce
python -m bestseller train --preset 5h --method lora_bce
python -m bestseller train --preset 24h --method lora_bce
```

Smoke uses synthetic data and actual model loading/training for technical validation; its metrics have no business meaning. Longer presets require CUDA by default. Budgets include re-embedding/evaluation with calibration and a reserve; they are targets, not guarantees.

Each unique directory under `runs` contains config/cohort identity, best/latest checkpoints, training history, validation lock, final metrics and `REPORT.md`. Valid existing data splits are reused. Test data never drives training or selection.

```text
python -m bestseller train --resume runs/<run_id>
python -m bestseller evaluate --run-dir runs/<run_id>
python -m bestseller predict --run-dir runs/<run_id> --input examples/supplier_products.csv --top-k 500 --scoring head
```

Prediction also supports `adapted_knn`, `adapted_positive` and `frozen_knn` where available. Candidate CSVs need `product_id` and `title`, without labels. Adapted query/reference vectors are regenerated from the same selected adapter.

## Documentation

- [Agent handoff](docs/AGENT_HANDOFF.md): complete workflow and repository map.
- [Training](docs/TRAINING.md): losses, presets, memory controls and resume.
- [Evaluation](docs/EVALUATION.md): matched baselines, selection and interpretation.
- [Execution status](docs/GPU_UPGRADE_STATUS.md): actual checks and remaining GPU work.
- [Current task](docs/GPU_UPGRADE_TASK.md) and [scientific requirements](docs/ADDITIONAL_REQUIREMENTS.md).

The original `run.py prepare|embed|evaluate|rank` interface remains available. Root [REPORT.md](REPORT.md) and [AGENT_HANDOFF.md](AGENT_HANDOFF.md) preserve historical audit/handoff information. No commit or push is performed automatically.
