# Updated scope and interpretation

**2026-10-17 update:** `GPU_UPGRADE_TASK.md` now authorizes local LoRA+BCE training, CPU-compatible technical checks and, where compatible CUDA hardware is actually available, GPU smoke plus an initial 2-hour experiment. The prior instruction to stop execution is historical. Preserve the scientific requirements below and existing results; use new run directories. See `AGENT_HANDOFF.md` and `GPU_UPGRADE_STATUS.md` in this directory for the current workflow/status.

The owner stopped experiment execution on 2026-10-16 and requested a runnable repository and complete GPU-machine handoff. Dataset auditing and a 512-title CPU benchmark completed; full preparation was interrupted and no held-out results exist. The recipient should execute the experiments when instructed, then replace the pending sections of `REPORT.md` using actual artifacts. Do not fabricate results or assume the pipeline has passed a real-data end-to-end run.

The original specification is in `ORIGINAL_TASK.md`. These additions take precedence where interpretation differs:

- `isBestSeller=True` denotes demonstrated strong sales/badge status. `False` denotes no badge, not proven poor sales. The supervised task predicts the observed badge. Similarity scores are not calibrated sales probabilities.
- Mandatory positive-only FAISS retrieval uses **training positives only**, K=1,5,20,50 where feasible, with maximum similarity, mean similarity, and similarity-weighted mean similarity. Compare against all-product kNN, TF-IDF, and category prevalence.
- Test category effects explicitly: include category-restricted positive retrieval and train-only category standardization, with documented fallbacks. Assess within-category performance and whether one or two categories drive aggregate gains.
- Binary cross-entropy/logistic loss remains the supervised default. Pairwise or contrastive objectives are future experimental extensions, not established sales-prediction improvements.
- `boughtInLastMonth` is strictly excluded from embeddings, fitting, feature engineering, hyperparameter tuning and main-model selection. A separate post-lock analysis may compare top-500 reported purchases against random and category-matched controls and calculate score/purchase correlation. Missing values and ambiguous zeros must not be treated as proven zero sales. The observed positive values are discretized, snapshot counts with unverified reliability.
- Preserve product-family train/validation/test separation and natural prevalence; select with validation AP and freeze before held-out test evaluation. Report AP, Precision@500, Lift@500, NDCG@500, category-aware comparisons, and family-bootstrap uncertainty.
- The central question is whether proximity to known bestsellers adds information beyond category membership and lexical similarity. The snapshot cannot establish future sales prediction or supplier-domain transfer.
- No image downloads, scraping, LoRA training, external inference services, commits or pushes are required for the initial handoff. The owner will commit and push.
