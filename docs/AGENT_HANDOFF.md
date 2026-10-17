# GPU fine-tuning handoff for developers and coding agents

Read repository `AGENTS.md`, [GPU_UPGRADE_STATUS.md](GPU_UPGRADE_STATUS.md), [DATA.md](DATA.md), [TRAINING.md](TRAINING.md), and [EVALUATION.md](EVALUATION.md). [GPU_UPGRADE_TASK.md](GPU_UPGRADE_TASK.md) is the complete current request. Local LoRA work is authorized by this upgrade; the old execution stop is historical.

The project tests whether bestseller-neighbor similarity adds information beyond category membership and lexical overlap. Frozen/adapted retrieval and supervised-head prediction answer different questions and must be reported separately.

## Repository map

| Path | Responsibility |
|---|---|
| `src/bestseller/` | `python -m bestseller` CLI |
| `src/bestseller_discovery/data.py` | Existing cleanup, families and frozen manifests |
| `embeddings.py` | Pinned frozen/adapted loading and aligned caches |
| `training.py` | Differentiable LoRA/BCE, head and checkpoints |
| `workflow.py` | Presets, run orchestration, budgets and reports |
| `doctor.py` | CUDA/environment/data preflight |
| `retrieval.py`, `modeling.py`, `evaluation.py`, `metrics.py` | Shared train-only retrieval and validation-locked metrics |
| `configs/default.json`, `configs/presets/` | Existing scientific defaults and duration presets |
| `examples/supplier_products.csv`, `tests/` | Small label-free example and correctness tests |
| `artifacts/`, `runs/` | Ignored preparation/caches and unique experiment outputs |
| `results/` | Selected small historical audit/probe evidence |

## Dataset and environment

Obtain the owner's **`archive.zip` separately** and place it in the root beside `pyproject.toml`. It contains `amz_uk_processed_data.csv`; do not extract or modify it. Validate its checksum against [DATA.md](DATA.md). ZIP/CSV paths can be supplied with `--data` / `BESTSELLER_DATA`.

Use Python 3.12 in a fresh venv or Conda environment; exact Windows/Linux creation commands are in [SETUP.md](SETUP.md). On a compatible NVIDIA driver:

```text
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -e ".[dev]"
python -m pip check
python -m bestseller doctor --preset 2h
```

Doctor must show CUDA available and the correct GPU/VRAM/BF16 information. A visible OS GPU alone is insufficient. Public pinned weights download automatically and are cached locally; no remote inference service or token is required for this checkpoint. The original PC has Intel Arc graphics and CPU-only PyTorch, so its tests cannot validate RTX 4060 driver/memory behavior.

## Technical smoke

```text
python -m pytest -q
python -m bestseller run --preset smoke --run-dir runs/smoke-check
```

Choose a fresh directory. Smoke uses synthetic data and actual pretrained loading, LoRA updates, checkpoint save/reload, frozen/adapted embeddings, FAISS, selection and metric/report plumbing. CPU is allowed. Its metrics are not a scientific badge/sales result. Inspect device, update count, selected checkpoint, adapter digest and completed stages in the run report.

Exercise saved-checkpoint evaluation and every available prediction mode:

```text
python -m bestseller evaluate --run-dir runs/smoke-check
python -m bestseller predict --run-dir runs/smoke-check --input examples/supplier_products.csv --top-k 500 --scoring head
python -m bestseller predict --run-dir runs/smoke-check --input examples/supplier_products.csv --top-k 500 --scoring adapted_knn
python -m bestseller predict --run-dir runs/smoke-check --input examples/supplier_products.csv --top-k 500 --scoring adapted_positive
python -m bestseller predict --run-dir runs/smoke-check --input examples/supplier_products.csv --top-k 500 --scoring frozen_knn
```

Matching completed evaluation artifacts should be reused, not retuned. Candidate labels are unnecessary and must not affect results. Unknown categories use documented global fallbacks.

## Real GPU experiment and longer presets

```text
python -m bestseller prepare --data archive.zip
python -m bestseller train --preset 2h --method lora_bce --run-dir runs/4060-2h
```

Alternatively, a shared one-command wrapper performs the complete workflow:

```text
python -m bestseller run --preset 2h
```

Choose one initial experiment, not duplicate runs from both examples. Preparation is CPU/disk work and can consume substantial time. Reuse existing valid manifests exactly. None existed at upgrade start, but the recipient may already have produced them. Do not regenerate splits just to add LoRA.

```text
python -m bestseller train --preset 5h --method lora_bce
python -m bestseller train --preset 24h --method lora_bce
python -m bestseller train --preset 2h --method linear_probe
```

Long presets require CUDA by default. They calibrate throughput, reserve evaluation time, increase coverage/step opportunity, and stop on validation/deadline conditions. They do not guarantee specific example or epoch counts. Keep controlled validation comparisons and do not tune across runs using previous test outcomes.

## Resume, evaluate and retain outputs

```text
python -m bestseller train --resume runs/<run_id>
python -m bestseller evaluate --run-dir runs/<run_id>
```

Resume restores latest optimizer/scheduler/RNG/sampler state using the saved effective configuration. Final evaluation/inference reloads best. Preserve base revision, cohort/splits, prompt, precision, dimensions and objective. Changing adapter content requires a distinct embedding identity. If training resumes after inspecting test results, disclose repeated-test exposure.

Each run retains config/source/cohort identity, history, `models/<encoder>/checkpoints/best` and `latest`, embedding/evaluation artifacts under `evaluation`, a selection lock and `REPORT.md`. Do not overwrite historical reports. Keep raw data, environments, models, arrays, indexes, checkpoints, logs and candidate outputs out of Git; never commit tokens. Do not automatically delete source or historical outputs.

## Scientific and operational checks

1. Verify family/normalized-title separation, source identity, grouping caps and residual near-duplicate risk.
2. Preserve natural held-out prevalence and adequate positive counts. Training-only weighting does not authorize balanced validation/test data.
3. Confirm actual q/v adapters, frozen base parameters, finite losses/gradients and optimizer updates. `encode` is not a differentiable training forward path.
4. Confirm adapter-only save/reload and exact latest-state resume. Both adapted references and queries use the same selected checkpoint.
5. Select checkpoints/scorers on validation, lock before test access, and compare all methods on identical held-out products.
6. Inspect AP, P@500, Lift@500, NDCG@500, calibration separately, category diagnostics and family-bootstrap differences vs category/lexical baselines.
7. Distinguish improved head prediction from improved retrieval geometry and report costs/uncertainty/overfitting.
8. Verify real GPU use through doctor, a CUDA device in logs and measured VRAM. CPU or import-only checks do not establish a GPU experiment.

## Limitations

GPU/RTX 4060 execution must be tested on that machine. Native Windows CPU operation was tested; Linux/WSL CUDA instructions are not evidence that those platforms ran here. Full-catalog grouping and re-embedding may dominate runtime. Training-query approximate-search recall can be optimistic. Deterministic grouping does not prove complete entity resolution or absence of encoder pretraining overlap.

Unbadged products are not proven sales failures. The snapshot cannot establish calibrated future sales, causality or marketplace transfer. Purchases stay outside fitting/selection. Images, pairwise/contrastive objectives, quantized optimizers and additional loss sweeps are separate future work unless explicitly authorized.
