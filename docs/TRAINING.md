# Frozen-head and LoRA training

Read [SETUP.md](SETUP.md) and run doctor first. Training is an extension of the original preparation/embedding/retrieval system; the legacy `run.py` commands remain available.

## Commands

```text
python -m bestseller train --preset smoke
python -m bestseller train --preset 2h --method lora_bce
python -m bestseller train --preset 5h --method lora_bce
python -m bestseller train --preset 24h --method lora_bce
python -m bestseller train --preset 2h --method linear_probe
```

`run` adds preflight and invokes the same preparation/training/evaluation functions:

```text
python -m bestseller run --preset smoke
python -m bestseller run --preset 2h
```

`smoke` is synthetic technical validation with a tiny workload and CPU support. The longer presets target a CUDA machine and refuse an accidental CPU run. The original PC has no CUDA GPU, so long GPU execution and RTX 4060 throughput/VRAM remain unverified there. See [GPU_UPGRADE_STATUS.md](GPU_UPGRADE_STATUS.md) for actual execution evidence.

## Methods and loss

`linear_probe` trains a small linear head on cached, normalized frozen embeddings. The established evaluation also retains regularized logistic regression, with validation-selected regularization and unweighted/weighted objectives, as a frozen supervised baseline.

`lora_bce` loads the same pinned text-only EmbeddingGemma base, freezes its weights and attaches query/value LoRA adapters. A linear head maps normalized embeddings to a single logit. Training uses `BCEWithLogitsLoss` in float32. BF16 is used for the CUDA encoder only when supported; FP16 is prohibited. Optimizer groups use separate adapter/head learning rates.

The initial objective predicts the observed badge. Unbadged products are not proven commercially unsuccessful. No arbitrary same-badge contrastive pairing or pairwise sales objective is introduced.

Positive weighting defaults to `min(20, sqrt(N_negative / N_positive))`, calculated from training rows only, and can be set to `1` for the unweighted reference. It is a starting heuristic, not a proven optimum. Compare configurations using validation AP. Do not choose loss weights from test results. The default sampler preserves training prevalence; optional enriched sampling must be explicitly implemented/corrected before combining it with loss weighting. Do not assume a balanced-batch option exists solely because it was proposed in the task.

Optional representation preservation compares adapted vectors against aligned cached frozen teacher vectors and is disabled initially. It adds cost and requires a controlled validation ablation before claiming benefit.

## Presets and runtime

Version-controlled JSON files live under `configs/presets`. They extend the existing base experiment config rather than replacing its split or scoring conventions.

| Preset | Target budget | Purpose |
|---|---:|---|
| `smoke` | Short technical run | Actual attach/update/save/reload/embedding/retrieval plumbing |
| `2h` | 7,200 seconds | One resource-bounded proof of concept |
| `5h` | 18,000 seconds | More coverage and optimizer/validation opportunity |
| `24h` | 86,400 seconds | Larger coverage with validation-based stopping |

Budgets are **targets**, not runtime guarantees. They cover model load, preparation/reuse, training, checkpoint selection, frozen/adapted re-embedding, retrieval evaluation and reporting on a prepared environment. Initial dependency and weight downloads are setup costs and must still be disclosed. Preparation can dominate an unprepared run.

The workflow calibrates actual throughput and estimates final-evaluation cost, reserves time and a safety margin, and stops training before that reserve is consumed. A stage that overruns its estimate or cannot finish within the budget must be recorded as partial, never filled with guessed metrics. A longer preset raises data/step limits; it does not require blindly completing more epochs when validation stops improving. The scheduler and early-stopping state are preserved on resume.

Calibration uses training titles only. It measures encoder inference and a temporary BCE optimizer update, then restores trainable weights and random state. The bounded FAISS timing index tiles those embeddings to at most 4,096 references and uses warmed, repeated search timings; this measures computational cost, not retrieval quality. Full-corpus costs are extrapolations with a safety margin. Saved checkpoints retain cumulative training duration and separate session timings across resume.

## Configuration reference

Inspect the selected preset and saved `run_config.json`; the saved effective configuration is authoritative. Important training fields include:

| Field | Meaning / starting choice |
|---|---|
| `method` | `lora_bce` or `linear_probe` |
| `lora_rank`, `lora_alpha`, `lora_dropout` | LoRA capacity/scaling/dropout; initially 8 / 16 / 0.05 |
| target modules | Verified attention `q_proj` and `v_proj`; no silent fallback to a different architecture |
| `max_seq_length` | Initial 96 tokens, including the task prompt |
| `micro_batch_size` | Initially 4 or smaller |
| `gradient_accumulation_steps` | Initially 8; effective update size approximately microbatch × accumulation |
| `adapter_learning_rate`, `head_learning_rate` | Initially 1e-4 / 3e-4 |
| `warmup_fraction` | Initial 0.05 |
| `weight_decay`, `gradient_clip_norm` | AdamW regularization and clipping; clip norm initially 1 |
| `max_steps`, `max_epochs` | Upper bounds; deadline/early stopping can end sooner |
| `validation_interval_steps` | Checkpoint selection frequency |
| `early_stopping_patience` | Validation checks without sufficient AP improvement |
| `positive_weight`, `positive_weight_cap` | Numeric weight or `sqrt`, capped initially at 20 |
| `representation_preservation_lambda` | Frozen-teacher penalty, initially 0 |
| `gradient_checkpointing` | Reduce activation memory where supported; preserve gradient flow through frozen inputs |
| `checkpoint_interval_steps` | Latest resumable state saved at optimizer boundaries |

Run fields control `max_runtime_seconds`, `evaluation_reserve_seconds` and `allow_cpu`. Preset-level `requires_cuda` guards long runs. Cohort fields `max_train_rows`, `max_validation_rows` and `max_test_rows` cap a label-independent family ordering approximately; complete families are retained, so row caps are not exact. The per-run cohort is frozen and reused by all compared methods. Model configuration preserves base revision, symmetric prompt, 256/768-dimensional support and truncation-before-renormalization.

The CLI exposes `--max-runtime-seconds`, `--max-steps`, `--train-examples`, `--eval-examples`, `--micro-batch-size`, `--gradient-accumulation-steps`, learning-rate controls, `--lora-rank`, `--dimension`, `--validation-interval-steps`, `--seed` and `--selection-metric`. The implemented checkpoint metric is `validation_ap`; retrieval-checkpoint selection is not claimed as implemented. `--seed` controls training randomness while preserving the existing preparation/split seed. Consult CLI help for supported values. Use a new run for changed scientific configuration rather than mutating a completed experiment.

## Checkpoint selection and resume

Validation labels are used only for validation metrics/selection; they are not training examples. Test labels are not used to select checkpoints. The default selection criterion is classification-head validation AP. Final retrieval is evaluated separately, so improved head AP must not be described as better embedding geometry without retrieval evidence. Lightweight retrieval checks, where enabled, use fixed training-only references and validation queries, with same-family references excluded.

Each unique run retains `models/<encoder>/checkpoints/best` and `latest`. Best contains adapter-only weights and the classification head selected on validation; latest additionally retains optimizer, scheduler, RNG and sampler progress. Do not substitute a best inference checkpoint for a latest resumable checkpoint.

```text
python -m bestseller train --resume runs/<run_id>
python -m bestseller evaluate --run-dir runs/<run_id>
```

Replace `<run_id>` with an existing run directory. Resume must use unchanged base revision, cohort/splits, prompt/dimension, objective and effective training configuration. It restores optimizer/scheduler state and sampling cursor rather than restarting an epoch or learning-rate schedule. Completed test results are preserved; repeating evaluation must reuse matching artifacts or reject incompatible changes. If training is resumed after a test has been inspected, do not claim a new result uses an untouched test set.

Checkpoint reload reconstructs the pinned base encoder and loads only the saved adapter, then reloads the head. It does not rely on objects remaining in memory. Base weights are not duplicated in each checkpoint. Never load arbitrary untrusted pickle checkpoints; run-owned tensor/state files use safe loading.

## An 8 GB GPU or a larger GPU

Start with the defaults and inspect measured peak allocated/reserved VRAM. On OOM, stop and choose a smaller microbatch or shorter maximum title length, or enable checkpointing. Compensate with accumulation where appropriate; do not silently alter precision, model, population or objective mid-run. BF16 LoRA is the initial strategy; QLoRA and 8-bit optimizers are not default dependencies.

On a larger GPU, increase microbatch size and then benchmark. Avoid arbitrary VRAM-based restrictions when the actual workload fits. Effective batch size and throughput are recorded; bigger batches are not automatically scientifically better.

## Future objectives

Category-comparable pairwise ranking and meaningful semantic triplets remain separate experiments. Same bestseller label does not imply semantic similarity, and badge-negative examples are not verified sales failures. Any future adapted geometry must be compared against frozen retrieval and linear classification on the same frozen evaluation population.
