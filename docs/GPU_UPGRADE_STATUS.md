# GPU upgrade execution status

Date: 2026-10-17. This document distinguishes actual local checks from target-hardware work.

## Hardware and starting state

- Windows 11, 16 logical CPU cores, approximately 31.5 GiB RAM, Intel Arc 140T graphics.
- PyTorch 2.14.1 CPU build; CUDA runtime unavailable and `torch.cuda.is_available()` false. Windows hardware information also reports Intel Arc, not an accessible RTX 4060.
- Original archive is available. At upgrade start there are no completed real-data manifests or frozen-baseline evaluation results to reuse.
- PEFT 0.21.2 and Accelerate 1.15.0 were installed into the project-local environment without changing system drivers.

## Actual real-model probe

The pinned text-only EmbeddingGemma model loaded on CPU. Rank-8, alpha-16 LoRA attached to 48 query/value attention projections. The base has 271,002,624 parameters, with 524,288 added trainable adapter parameters. A real forward/backward pass verified frozen base weights, finite outputs/gradients and nonzero adapter/head gradients. This is API/gradient evidence, not predictive performance.

Local evidence: `results/training_model_probe.json` and `results/gpu_preflight_2026-10-17.json`.

## Verification record

The automated suite passed all 23 tests. Editable installation, `pip check` and source compilation passed in the existing project-local Python environment.

Actual local execution:

- Real Gemma forward/backward: frozen base, finite gradients and trainable query/value adapters verified.
- Direct training API: two optimizer updates, adapter/head save and fresh-base reload passed. Adapted vectors differed from frozen vectors (maximum absolute difference about 0.000272) and remained normalized.
- `python -m bestseller run --preset smoke --run-dir runs/smoke-ready`: completed in approximately 55 seconds using cached model/embedding artifacts. It performed two real LoRA updates, selected step 2, reloaded the selected checkpoint and completed matched frozen/adapted evaluation. Synthetic fixture: 248 training rows (64 positives), 46 validation rows (12 positives), 26 test rows (4 positives), with disjoint product families. All 28 validation-selected method comparisons produced held-out artifacts and a per-run report. Cache reuse makes this duration unsuitable as a fresh-machine throughput estimate.
- `python -m bestseller train --preset smoke --method linear_probe --run-dir runs/smoke-linear`: frozen-head training and evaluation completed.
- Saved-checkpoint evaluation and all four prediction modes (`head`, `adapted_knn`, `adapted_positive`, `frozen_knn`) completed on the three-row unseen example CSV. Prediction labels were not required.
- `python -m bestseller train --resume runs/smoke-ready` restored the real model's latest checkpoint at step 2 and reused matching completed evaluation artifacts. The automated interrupted-training test also exercised continuation from step 1 to step 2; the completed real-model CLI resume did not perform extra optimizer updates.
- Final frozen-code rerun: `python -m bestseller run --preset smoke --run-dir runs/smoke-release` exited successfully in 90.641 seconds after the calibration, resume-accounting and preparation-guard fixes. It completed two optimizer updates and held-out evaluation. The final full automated suite again passed all 23 tests; compilation and Git whitespace checks passed. Its latest checkpoint stores cumulative elapsed time and the update cursor. Timing varies with cache reuse and concurrent local checks.
- Long-preset CUDA guards were exercised for `2h`, `5h` and `24h`: they refused this CPU-only environment before full dataset preparation, as intended.

An initial smoke exposed a prepared-data path error; it was repaired before the successful run. Adding calibration exposed a missing argument at integration, also repaired and covered by tests. These failed runs remain separate from successful outputs.

The smoke metrics validate plumbing only: the synthetic category/label construction is artificial, and a 26-row test cannot establish useful Precision@500 or commercial relevance. No real-data fine-tuning result, GPU smoke, VRAM measurement or 2-hour experiment is claimed. CUDA installation commands were checked against official wheel availability; Windows/Linux GPU execution and fresh-machine environment creation remain recipient checks.

Local generated evidence lives in `runs/smoke-release/REPORT.md`, `runs/smoke-ready/REPORT.md`, `runs/smoke-linear/REPORT.md`, `results/training_model_probe.json` and `results/training_api_smoke.json`. Generated runs/checkpoints are intentionally ignored by Git; reproduce them after cloning.

## Target hardware remaining

On the RTX 4060, follow [SETUP.md](SETUP.md), run doctor and synthetic smoke, then the 2-hour preset. Reproduce frozen baselines on the same held-out cohort and preserve the validation/test boundary. Save actual metrics, hardware/software identity, elapsed time, positive/reference/test counts and incomplete stages in the per-run report. Package-index and CPU checks do not establish CUDA execution.
