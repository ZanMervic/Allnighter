# Repository agent instructions

Read `AGENT_HANDOFF.md`, `README.md`, `docs/ADDITIONAL_REQUIREMENTS.md`, and `REPORT.md` before running experiments. The full original task is `docs/ORIGINAL_TASK.md`; the subsequent scope change stopped execution on the original CPU machine and requested this handoff.

- Keep raw `archive.zip` unchanged. Obtain it separately from the owner; it is intentionally ignored by Git. Validate its SHA-256 before preparation.
- Run from the repository root using an isolated Python 3.12 environment. Install a GPU-compatible PyTorch/torchvision pair from official PyTorch instructions before other requirements. Verify CUDA through PyTorch; a visible GPU in the OS is insufficient.
- Preserve family rules and split assignments. Never use ordinary row splits. Do not change grouping, cohort size, hyperparameters or model choices in response to test outcomes.
- Only title text enters the main embeddings and classifiers. Category is permitted in explicitly named baselines/adjustments. Reviews, stars, price, purchases, ranking and badges must not enter encoder input or model features.
- References contain training products only. Positive-only references contain training positives only. Validation/test query labels are never inputs to scoring or training.
- Use validation AP for selection, persist the selection lock, and evaluate test once. Do not compare models evaluated on different populations without a matched-cohort analysis.
- Use Gemma float32 or CUDA bfloat16 where supported; **never float16**. Use symmetric SentenceSimilarity prompts and normalize after truncation. Preserve immutable checkpoint revisions and cache alignment checks.
- Run focused unit tests and a tiny smoke workflow before the large GPU experiment. Record real failures and repair them before scaling. A CPU benchmark or unit-test pass is not evidence of real-data end-to-end correctness.
- Treat badge-negative products as unbadged, not commercially unsuccessful. Treat similarity as a ranking score, not calibrated sales probability. Do not claim temporal prediction or validated transfer to Alibaba/AliExpress.
- Keep purchase analysis separate and post-selection. Preserve unknown/ambiguous observations. No purchase-driven model selection.
- Keep environments, raw data, checkpoints, arrays and generated artifacts out of Git. Do not commit, push, scrape, publish, run remote jobs, install system drivers, or run LoRA/multimodal experiments without appropriate user authorization.
- Update `REPORT.md` from saved artifacts after execution; distinguish measured results, estimates, unexecuted functionality, limitations and optional work.
