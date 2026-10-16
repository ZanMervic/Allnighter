# Bestseller discovery

This project builds a local, reproducible catalog-ranking experiment from the Amazon UK product snapshot in `archive.zip`. It compares title-only retrieval and classification methods against the observed `isBestSeller` label, then applies the validation-locked winner to an unlabeled supplier catalog. The input archive is preserved; intermediate datasets, embeddings, evaluation results, and supplier rankings are local artifacts.

**Execution stopped at the owner's request on 2026-10-16. No held-out model results are available.** Read the [GPU handoff](AGENT_HANDOFF.md), [agent instructions](AGENTS.md), [implementation and audit report](REPORT.md), and [additional requirements](docs/ADDITIONAL_REQUIREMENTS.md) before running the remaining experiments.

## Setup

Use Python 3.12. Create an environment with Conda or `venv`, then install the PyTorch build that matches the machine before installing the remaining dependencies. Choose the CPU or CUDA package for the actual operating system and hardware using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/); install its matching `torch` and `torchvision` packages in the environment. The `embeddinggemma-2` loader uses bfloat16 only when CUDA supports it, otherwise it uses float32. It does not use fp16.

Windows PowerShell with Conda:

```powershell
conda create --prefix .conda-env python=3.12 -y
conda activate .\.conda-env
python -m pip install --upgrade pip
# First install the torch/torchvision command selected for this machine at pytorch.org.
python -m pip install -r requirements.txt
```

Windows PowerShell with `venv`:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# First install the torch/torchvision command selected for this machine at pytorch.org.
python -m pip install -r requirements.txt
```

Linux with Conda:

```bash
conda create --prefix .conda-env python=3.12 -y
conda activate ./.conda-env
python -m pip install --upgrade pip
# First install the torch/torchvision command selected for this machine at pytorch.org.
python -m pip install -r requirements.txt
```

Linux with `venv`:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# First install the torch/torchvision command selected for this machine at pytorch.org.
python -m pip install -r requirements.txt
```

Place the supplied `archive.zip` in the project root. It must contain `amz_uk_processed_data.csv`. The pinned public model revisions are fetched automatically on the first `embed` run and cached under `artifacts/models`; no model files should be copied into or committed with the source repository. To check the local setup and code without running a catalog experiment, run:

```text
python -m pytest -q
python run.py --help
```

## Reproduction workflow

The primary GPU workflow runs both pinned encoders on the same 10% label-independent family sample using `configs/default.json`. It groups the full catalog before sampling and performs the optional descriptive purchase analysis only after validation selection is locked.

```text
# Audit the source, then prepare, embed, and evaluate the matched cohort.
python scripts/audit_source.py
python run.py prepare --config configs/default.json
python run.py embed --config configs/default.json
python run.py evaluate --config configs/default.json --business
```

Smaller CPU-budget configurations are available in `configs/minilm.json` and `configs/common.json`. Follow the nested-cohort instructions in [AGENT_HANDOFF.md](AGENT_HANDOFF.md) if using them; compare the two encoders within the common cohort rather than comparing its metrics directly with the larger cohort.

The repository's run configs use automatic device selection. Set `models.device` to `cpu` to force CPU execution or `cuda` to require CUDA. Use a separate `output.root` for a materially different sample, model set, or experiment. The evaluator refuses to reuse a selection lock if the prepared subset, model caches, evaluation settings, or scoring implementation changed.

The primary command is `python run.py prepare|embed|evaluate|rank --config ...`. `prepare` streams the CSV member from the archive into a temporary SQLite database, parses only explicit binary labels, excludes invalid IDs/titles/labels and conflicting duplicate-ASIN labels, and groups product families over the full eligible catalog before sampling. Family hashes assign 70/15/15 train/validation/test splits and the sample independently of category or label. Splits are not stratified; the audit records realized prevalence and category counts. No normalized title or family may cross a split. `categoryName` is converted to a stable `category_id`. Purchase counts are stored separately and never enter model fitting or candidate selection.

`embed` writes resumable float32 memmap caches fingerprinted by product IDs, cleaned titles, pinned model revision, prompt, and dimension. Embeddings are truncated before L2 normalization; checkpoints validate finite, unit-length vectors. `evaluate` fits indexes and classifiers on training rows, scores all candidates on validation, writes `selection_lock.json`, then generates test predictions and only then loads test labels. It compares global/category priors, exact TF-IDF cosine, MiniLM and Gemma neighbor/retrieval candidates, and frozen-embedding logistic regression. Product and family ties use a stable product-ID hash. Large reference sets use FAISS HNSW and report sampled recall against exact search.

Evaluation outputs include the complete validation candidate table, frozen selection lock, selected test metrics and category metrics, paired family-bootstrap differences, category-robustness diagnostics, model-comparison and ranking plots, a top-500 test demonstration with nearest positive examples, and runtime/index details. The optional `--business` analysis compares the locked winner's test top-500 with uniform-random and category-matched test rows. A recorded zero is counted separately as ambiguous; only nonzero reported purchase values are summarized as observed volume. None of these fields are used for fitting or ranking.

## Ranking a supplier catalog

The supplier file needs `product_id` and `title`; `category_id`, `categoryName`, and `price` are optional. Any supplier label-like columns are ignored. Known category names are mapped with the preparation audit; unseen categories use the model's documented global-prior or global-neighbor fallback.

```text
python run.py rank --config configs/default.json --input examples/supplier_products.csv --output artifacts/supplier_ranked.csv
python run.py rank --config configs/default.json --input examples/supplier_products.csv --output artifacts/supplier_ranked.csv --top-k 1000 --neighbors 5
```

The output is sorted by score and includes rank, the top-500 recommendation flag by default, the locked score/method, a reliability note, and nearest training bestseller IDs, titles, and similarities. `--top-k` changes the number of supplier rows flagged as recommendations; `--neighbors` changes the number of evidence products attached to each row.

## Interpretation limits and extensions

The label is a snapshot badge, not a durable demand or causal outcome. A missing badge is treated as an observed negative only after strict parsing, and badge text removal is explicit and auditable. Validation selection over many candidates can be optimistic; the untouched test split is used for final estimates. Category-aware score corrections and neighbor methods are training-only heuristics, and their fallback and tie rates should be reported with ranking metrics. HNSW recall measured against a sample of training queries may be optimistic for future supplier catalogs.

The current pipeline uses frozen encoders and logistic regression; LoRA fine-tuning is a future extension, not part of this run. If added, use ranks 8 or 16 with binary cross-entropy as the default objective. Category-aware pairwise training remains experimental and must be evaluated with the same family split and validation-lock protocol.
