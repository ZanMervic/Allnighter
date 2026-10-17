# GPU reproduction and agent handoff

> Historical frozen-model handoff from 2026-10-16. Current LoRA commands are in [docs/AGENT_HANDOFF.md](docs/AGENT_HANDOFF.md), with execution evidence in [docs/GPU_UPGRADE_STATUS.md](docs/GPU_UPGRADE_STATUS.md). The 2026-10-17 task supersedes the earlier execution stop; this document is retained for provenance.

## Current state

The owner asked to stop local experiment execution and hand this project to someone with a GPU. Do not mistake repository preparation for a completed scientific evaluation.

Completed on 2026-10-16: isolated Conda environment, full raw-data audit, immutable checkpoint downloads, 512-title CPU encoder benchmarks, implementation and focused checks documented in `REPORT.md`. Full product-family preparation was interrupted after ingestion; **there are no frozen manifests, completed embedding arrays, validation locks, or held-out results**. The temporary preparation database was removed. Start preparation from the beginning.

Final focused checks passed locally: 12 unit tests, syntax compilation, CLI help and installed-package consistency. Tests include tiny synthetic preparation and mocked supplier ranking. The real-encoder synthetic smoke and full-catalog workflow remain unexecuted.

Read `docs/ORIGINAL_TASK.md` and `docs/ADDITIONAL_REQUIREMENTS.md` for the requirements. `AGENTS.md` contains the scientific invariants. The main question is whether bestseller-neighbor similarity helps beyond category membership and lexical overlap.

## What must be transferred or downloaded

1. Clone the repository supplied by the owner. No repository URL has been created by this handoff.
2. Obtain **the owner's existing `archive.zip` separately** and place it at the repository root. Do not download a replacement with a similar name: product/category distributions may differ. It contains `amz_uk_processed_data.csv` (651,062,977 uncompressed bytes).
3. Expected archive size: **137,476,266 bytes**. Expected SHA-256:

   ```text
   5c39630d5cea357e77b619094cd3afad977815abe4f0f2a42fb32cf28a39837f
   ```

4. Python packages are installed into your own environment. Do not transfer `.conda-env` or `.venv` between machines.
5. The first encoder run downloads the pinned public Hugging Face checkpoints automatically. Internet is needed for packages and initial weights; inference runs locally. The source audit and model inference do not upload product data. No API key is needed for these public checkpoints. For offline use, run once online with the same configured `HF_HOME`, transfer that cache separately, then set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.

Pinned models:

| Encoder | Revision | Output | Input configuration |
|---|---|---:|---|
| `sentence-transformers/all-MiniLM-L6-v2` | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | 384 | Clean title, no added prompt |
| `google/embeddinggemma-2` | `914f7f89142e33e77833254d9c9b90c3cef7303b` | 256 | SentenceSimilarity; vision/audio disabled |

The downloaded cache occupied about 1.50 GiB locally. Allow at least **20–40 GB free disk** for dependencies, preparation databases, manifests, caches, and results. A machine with 32 GB RAM is a reasonable starting point. These are planning recommendations, not measured peak-resource guarantees. FAISS is CPU-based even when encoder inference uses CUDA. Start with batch size 32 and measure GPU memory before increasing it; no minimum VRAM guarantee has been established.

## Create an environment

Use Python **3.12**. Run commands from the repository root. Choose one approach.

### Linux venv

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### Windows PowerShell venv

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

Activation is optional. If PowerShell activation is blocked, use `.\.venv\Scripts\python.exe` in place of `python` throughout; do not change execution policies just to activate a venv.

### Conda alternative

```text
conda create --prefix ./.conda-env python=3.12 pip -y
conda activate ./.conda-env
python -m pip install --upgrade pip
```

On the original Windows PC, Conda is at `C:\Users\zanme\miniconda3\Scripts\conda.exe`, and the environment already exists at `.conda-env`. This path is informational; it is not hardcoded into the application. Use your machine's Conda executable.

### Install PyTorch for the GPU first

Use the [official PyTorch install selector](https://pytorch.org/get-started/locally/) for your OS, pip, Python and supported CUDA/driver combination. Install **torch and torchvision as a compatible pair** using the command it generates. Do not copy the original CPU wheel lock into a GPU environment blindly. Torchvision is required by EmbeddingGemma's processor even for this text-only configuration. Do not install system drivers or CUDA toolkits without the machine owner's approval.

Then install the repository requirements and verify the environment:

```text
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch,faiss; print('torch',torch.__version__,'CUDA',torch.cuda.is_available(),'FAISS',faiss.__version__); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

If CUDA is false on an NVIDIA machine, resolve the PyTorch wheel/driver/environment mismatch before a large run. The default config uses `device: auto`, so it otherwise falls back to CPU silently. Set `models.device` to `cuda` in a new run config if you want a hard failure when CUDA is unavailable.

`results/environment-lock.txt` records the original Windows CPU environment for provenance. It is not a universal GPU requirements lock. Record your actual GPU environment separately with `python -m pip freeze --all > results/environment-gpu-lock.txt`.

## Verify the input

Cross-platform hash check:

```text
python -c "import hashlib,pathlib; p=pathlib.Path('archive.zip'); print(p.stat().st_size); print(hashlib.file_digest(p.open('rb'),'sha256').hexdigest())"
python -c "import zipfile; z=zipfile.ZipFile('archive.zip'); print([(i.filename,i.file_size) for i in z.infolist()])"
```

Expected columns: `asin,title,imgUrl,productURL,stars,reviews,price,isBestSeller,boughtInLastMonth,categoryName`. Category names are mapped to deterministic internal IDs by preparation; this particular archive does not contain `category_id` or a separate mapping file. Do not substitute supplier category IDs without an explicit mapping; unknown categories fall back globally.

## Run checks and a synthetic integration smoke test

```text
python -m pytest -q
python scripts/create_smoke_fixture.py
python run.py prepare --config configs/smoke.json
python run.py embed --config configs/smoke.json
python run.py evaluate --config configs/smoke.json
python run.py rank --config configs/smoke.json --input examples/supplier_products.csv --output artifacts/smoke/supplier_ranked.csv --top-k 500 --neighbors 3
```

The smoke fixture has 320 **synthetic** listings. Its metrics validate plumbing only and must not enter the scientific results table. The smoke embedding commands download real model weights. These integration commands are supplied for the recipient; do not assume they have been executed merely because they appear here.

Check that the smoke produces finite normalized embeddings, a selection lock written before test-label access, metric files, neighbor evidence, and a supplier CSV with ranks and bestseller examples. Investigate failures before scaling.

## Main GPU experiment: same products for both encoders

Default config: seed 42, full-catalog family grouping, approximately 70/15/15 family splits, and a **10% label-independent family sample**. Sampling occurs after grouping the full catalog. Expected scale is about 220,000 listings, but exact size and label counts depend on family grouping. Do not promise 70/15/15 exact row proportions or category stratification: the implemented split is deterministic family hashing, without label/category balancing.

```text
python scripts/audit_source.py
python run.py prepare --config configs/default.json
python run.py embed --config configs/default.json
python run.py evaluate --config configs/default.json --business
python run.py rank --config configs/default.json --input examples/supplier_products.csv --output artifacts/supplier_ranked.csv --top-k 500 --neighbors 3
```

Preparation is CPU/disk work and is not resumable; interruption requires restarting it. Frozen inference is resumable at batch checkpoints: rerun the identical `embed` command. Do not alter model dimensions, prompts, precision/device, data order or preprocessing while resuming an existing cache. Do not manually change completed-batch counters. A changed compatible fingerprint should create a separate cache; metadata incompatibility must fail rather than silently reuse arrays.

Do **not** rerun preparation into a root containing a completed evaluation. Preserve existing artifacts, and use a new output root/config for a new scientific run. Embedding batch size can be reduced after an out-of-memory failure, but metadata compatibility may require a new cache/config; do this before test evaluation. Decrease batch size before attempting precision changes. Gemma must remain float32 or supported CUDA bfloat16, never float16.

The evaluation selects one configuration per model/method family plus the overall validation winner using AP. It writes `selection_lock.json` before accessing test labels. Inspect the validation sweep, then treat the test as final. The source/config fingerprints prevent accidental reuse of a lock after scoring changes. They cannot prevent a human from repeatedly optimizing against test results: preserve the scientific boundary.

For the strongest final result, use both encoders on this identical default cohort. If expanding toward the full catalog, choose the new cohort size based on resources **before** looking at its test results, use a fresh output root, and do not claim statistical independence from an earlier nested test cohort.

## Optional CPU-budget configuration

`configs/minilm.json` runs only MiniLM on the same 10% sample. `configs/common.json` runs both encoders on a nested 2% sample for limited hardware. To derive it without regrouping:

```text
python scripts/create_run_configs.py
python run.py prepare --config configs/minilm.json
python scripts/derive_common_cohort.py
python run.py embed --config configs/minilm.json
python run.py evaluate --config configs/minilm.json --business
python run.py embed --config configs/common.json
python run.py evaluate --config configs/common.json --business
```

Run either this plan or the main plan in a clean artifact layout. Default and MiniLM configurations share `artifacts`; do not switch between them after a selection lock exists. The common run uses `artifacts/common`. Compare encoders **within the common cohort**; do not directly compare its AP/Precision@500 with the larger cohort. Its expected test-positive count is small, making intervals wide. A GPU recipient should usually prefer the main matched 10% experiment.

## Artifacts to inspect and preserve

Under each configured output root:

| Artifact | Purpose / checks |
|---|---|
| `prepare_audit.json`, `group_rules.json` | Exclusions, family rules, full/sample prevalence, categories, grouping caps |
| `full_manifest.parquet`, `subset.parquet` | Frozen IDs, labels, families, splits, selection flags; no family/title split overlap |
| `near_duplicate_capped_blocks.csv` | Blocks skipped to bound work; residual near-duplicate risk must be disclosed |
| `purchase_subset.parquet` | Separate business-analysis field, never a model feature |
| Model cache `embeddings/*.npy` + `.json` | Aligned normalized vectors, exact revisions, config, completion state, throughput |
| `validation_candidates.json`, `validation_scores*` | Hyperparameter sweep and validation-only selection evidence |
| `selection_lock.json` | Frozen candidate set, overall winner, config/source fingerprints |
| `test_metrics.json`, `test_category_metrics.json` | Final overall and category metrics; account for tiny/degenerate categories |
| `test_scores.parquet` + column mapping | Scores for locked candidates, aligned with held-out IDs |
| `paired_family_bootstrap.json` | Paired family-resampled metric differences vs category and lexical baselines |
| `evaluation_summary.json` | Split sizes, winner, timings, index/recall configuration |
| `top500_demo.csv`, `neighbor_evidence.csv` | Held-out products as simulated supplier candidates; positives and unbadged recommendations |
| `leave_top_two_categories_out.json`, `leave_top_positive_categories_out.json` | Descriptive concentration diagnostics |
| PNG plots | Performance, precision/lift, score and category distributions |
| `business_analysis.json` | Optional, separate post-lock purchase analysis; zeros ambiguous |
| `selection/train_references/` | Saved training metadata/vectors used by supplier ranking |

The nested-cohort derivation reuses the original full manifest; it does not create a separate full-catalog manifest in `artifacts/common`. Supplier ranking rebuilds the reference search/scoring objects from saved training artifacts; it currently also refits the small train-only linear candidates. Treat startup cost separately from query throughput. This is reproducible inference plumbing, not an optimized million-query serving service.

The supplier output contains all scored rows with rank and a `recommended_top_k` flag; `--top-k 500` flags at most 500. `--neighbors 3` controls supporting bestseller evidence. Input needs unique `product_id` and nonempty `title`; `categoryName`, mapped `category_id`, image and price columns are optional, with images/price not used by the initial text scorer. Do not interpret attached neighbors as causal sales explanations.

## Scientific gates and report completion

Before claiming results:

1. Verify no family or normalized title appears in multiple partitions. Review capped near-duplicate blocks and several nearest-neighbor pairs manually. Deterministic rules minimize leakage; they do not prove all real-world product families are identified.
2. Inspect prevalence and positive counts in each split and category. Do not rebalance validation/test. Increase sample size based on inadequate counts before evaluation, not disappointing performance.
3. Verify FAISS references are training-only; positive references are badge-positive training rows only. Verify approximate recall against the saved exact-search comparison. Current HNSW recall uses sampled training vectors, which can overstate recall for unseen queries; add a validation-query recall diagnostic before interpreting an approximate-search comparison if needed.
4. Compare positive-only maximum, mean and softmax-weighted similarity for K=1,5,20,50 where feasible, plus category-restricted and standardized variants. Record actual reference counts/fallback rates; large-K restricted variants may fall back globally in many categories.
5. Compare AP, P@500, Lift@500 and NDCG@500 against global prevalence, training category prevalence, TF-IDF and all-product kNN. Consider tie fractions and family-bootstrap uncertainty. A badge-negative recommendation is an unbadged product, not a proven business failure.
6. Assess category concentration and within-category performance. A high global lift alone cannot establish useful semantic information beyond categories.
7. Keep purchases out of selection. Report coverage alongside positive-observation purchase sums/medians and correlation; do not extrapolate unknowns to zero or claim future-sales prediction.
8. Update `REPORT.md` with measured configurations, timings, actual test tables, intervals, examples, limitations and answers to the original scientific questions. Never fill missing results with estimates.

Optional multimodal and 768-dimensional ablations and LoRA remain future work. Images require a controlled image-available cohort shared with text-only evaluation; no image downloader or executed multimodal experiment is included. LoRA should start with a supervised BCE head and verified module names; arbitrary same-badge contrastive pairing is not justified. The pretrained corpus may itself overlap the 2023 catalog; family splitting does not prove the encoders never saw these listings during pretraining.

For a future LoRA experiment, a reasonable initial proposal is rank 8 or 16, alpha 16 or 32, dropout 0.05, frozen non-adapter weights, a small learning rate, and validation-based early stopping. Inspect the actual text attention module names before choosing target projections. Compare frozen kNN, adapted kNN, frozen linear classification and adapted-head classification separately; category-aware pairwise loss is an experimental extension. Consult the [official fine-tuning guide](https://ai.google.dev/gemma/docs/embeddinggemma/fine-tuning-embeddinggemma-with-sentence-transformers) when that separate task is authorized.

## Owner's Git handoff

No commit, push, remote or deployment was created by this work. If this directory is not yet a Git repository, the owner can initialize and publish it manually. Before staging, inspect `.gitignore` and confirm that the archive, environments, model weights and generated arrays are excluded. The small raw-audit/benchmark provenance files under `results` are intentionally whitelisted.

```text
git init
git status --short
git add .
git diff --cached --stat
git commit -m "Add bestseller discovery experiment and GPU handoff"
git branch -M main
git remote add origin <YOUR_REPOSITORY_URL>
git push -u origin main
```

These are instructions for the owner, not actions already taken. Omit `git init` if a repository already exists; preserve its branch and remote conventions rather than blindly replacing them. Share `archive.zip` separately with the recipient, along with any access/license terms for the dataset. Model caches and the local environment are not required in the Git repository.

## Suggested message for the next agent

> Read AGENTS.md, AGENT_HANDOFF.md, README.md, REPORT.md and docs/ADDITIONAL_REQUIREMENTS.md. Set up a fresh Python 3.12 environment with GPU-compatible PyTorch/torchvision and the repository requirements. Verify the separately supplied archive checksum. Run the focused tests and the synthetic smoke workflow, repair evidenced bugs, then run the default matched 10% MiniLM/EmbeddingGemma experiment locally on this machine. Preserve grouping and split rules, select only on validation AP, lock before test evaluation, and never tune using test results. Save real artifacts and complete REPORT.md with category-aware and lexical comparisons, positive-only retrieval, family-bootstrap uncertainty and limitations. Do not commit, push, scrape, publish, run LoRA or use external inference services without my authorization.
