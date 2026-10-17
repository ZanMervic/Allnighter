# Dataset, partitions and candidate catalogs

The source is the [Amazon UK Products Dataset 2023](https://www.kaggle.com/datasets/asaniczka/amazon-uk-products-dataset-2023). Obtain the owner's existing copy separately; datasets are excluded from Git. Follow the source's access/license conditions if obtaining a replacement, and record its identity because similarly named exports may differ.

## Default placement

```text
repository/
  archive.zip
  pyproject.toml
  run.py
  configs/
```

The existing ZIP contains `amz_uk_processed_data.csv`. It is read directly; extraction is unnecessary. Expected compressed size is **137,476,266 bytes**, uncompressed size **651,062,977 bytes**, and archive SHA-256:

```text
5c39630d5cea357e77b619094cd3afad977815abe4f0f2a42fb32cf28a39837f
```

The full audit in `results/source_audit.json` found 2,222,742 raw rows, 6,018 positives (0.2707467%) and 296 categories. These are raw-source statistics, not final eligible-family counts. There are no previously completed real-data split manifests or model results on the original PC.

## Other paths and raw CSV

```text
python -m bestseller prepare --data archive.zip
python -m bestseller prepare --data data/raw/amazon_uk_products.csv
```

ZIP and CSV inputs are supported. Relative paths resolve from the project/configuration root as documented by the CLI. `BESTSELLER_DATA` supplies a default data path when an explicit `--data` is absent; set it using your shell's normal environment-variable syntax. Existing `configs/default.json` also defines `source.archive` and the ZIP member name. Keep one consistent source and prepared-data root per experiment.

For the original archive, required columns are `asin`, `title`, and `isBestSeller`. `categoryName` supports explicit category baselines/diagnostics and is mapped to internal category IDs. Optional source columns include `imgUrl`, `productURL`, `stars`, `reviews`, `price`, and `boughtInLastMonth`. Map alternative column names in the source configuration rather than editing Python code.

Only cleaned **title text** enters encoder training and inference. Neither badge labels nor category/popularity metadata are appended to encoder input. Stars, reviews, purchase counts, rankings and price are not model features. Category is allowed only in explicitly named baselines, scoring variants and diagnostics.

## Cleaning and family grouping

The existing preparation pipeline preserves raw data and:

1. Parses explicit binary labels and valid ASINs; excludes invalid IDs/labels/titles and conflicting duplicate-ASIN labels.
2. Applies NFKC/HTML/title cleanup and removes documented explicit target-revealing badge phrases. Standalone legitimate text is not broadly stripped as a substitute for inspection.
3. Unions exact normalized-title matches, conservative size/color/quantity variants, and blocked high-confidence near duplicates.
4. Records oversized near-duplicate blocks skipped to bound computation. These are a residual-leakage limitation, not proof that no other duplicates exist.
5. Assigns deterministic seed-42 family hashes to approximately 70/15/15 train/validation/test partitions, then samples families independently of labels.

The split is family hashing, not guaranteed exact row proportions or label/category stratification. Inspect realized counts and category coverage. No family or normalized title may occur across partitions. Check nearest-neighbor examples for genuine product distinctness. Fine-tuning cannot correct invalid entity grouping.

## Manifest reuse

The default prepared root remains `artifacts` to preserve the existing architecture. Full manifest, selected subset, preparation audit and grouping rules are stored there. Training runs select any additional resource-bounded cohort **from those frozen assignments**; they do not create ordinary random row splits. A sampled cohort is fixed before metrics and shared by frozen/adapted comparisons.

The new `prepare` command validates identity and existing manifest integrity and reuses valid artifacts. It must reject incompatible source/configuration reuse instead of overwriting it. Do not regenerate splits simply to add LoRA. If no manifests exist, full preparation is necessary and can take substantial CPU/disk time. Each experiment saves its cohort/split identity and records coverage; no test-positive enrichment is permitted.

Preserve evaluation populations at natural prevalence. Training-only class weighting or optional positive-enriched sampling does not authorize balancing validation/test. With this dataset's imbalance, very small real-data cohorts may contain too few positives for meaningful AP or top-500 estimates. Synthetic smoke data is explicitly separate and carries no scientific conclusion.

## Purchases and label interpretation

`True` denotes the observed bestseller badge. `False` denotes no badge, not verified poor sales. The supervised objective predicts this snapshot label. Similarity scores are not calibrated future-sales probabilities, and cross-sectional held-out performance does not establish temporal prediction or supplier-domain transfer.

`boughtInLastMonth` is kept separate from all features, fitting, validation selection and checkpoint decisions. The raw field is heavily zero-filled and discretized. Missing and ambiguous zero values are not proven zero sales. Optional business analysis occurs only after selection and reports coverage alongside observed positive counts.

## New supplier candidates

Input CSV requires unique `product_id` and nonempty `title`. Optional `categoryName` or explicitly mapped `category_id` enables known-category scoring; unknown categories fall back globally. Price/image columns can be retained for reporting but are not used by the text-only model. Candidate labels are unnecessary and ignored.

Use `examples/supplier_products.csv` as a small format example. The prediction command accepts a completed run directory and a scoring mode; see [TRAINING.md](TRAINING.md) and [EVALUATION.md](EVALUATION.md).

## Artifact retention

Keep the source ZIP/CSV and valid manifests. Model caches may be redownloaded, and embeddings/indexes may be regenerated only from the same saved configuration/checkpoint. Deleting a checkpoint's optimizer/scheduler/RNG state prevents faithful training resume. Keep best/latest checkpoints, selection lock, cohort identity and reports together. Never delete source data or historical experiment outputs as an automatic cleanup step. Generated raw/processed data, weights, arrays, indexes, checkpoints and logs are ignored by Git.
