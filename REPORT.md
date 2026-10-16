# Bestseller discovery: implementation and handoff status

**Status: execution stopped at the owner's request on 2026-10-16. No held-out model results are available.** This report records completed raw-data auditing and encoder benchmarks, and explicitly identifies the remaining GPU experiment. Follow `AGENT_HANDOFF.md` to reproduce it.

## Dataset actually inspected

Source: `archive.zip`, containing `amz_uk_processed_data.csv`; 137,476,266 compressed bytes and 651,062,977 uncompressed bytes. SHA-256:

```text
5c39630d5cea357e77b619094cd3afad977815abe4f0f2a42fb32cf28a39837f
```

The original archive remains unchanged. The full streaming raw audit is saved in `results/source_audit.json`, with identity metadata in `results/source_identity.json`.

| Raw dataset measure | Observed value |
|---|---:|
| Rows | 2,222,742 |
| Bestseller badge positives | 6,018 |
| Badge prevalence | 0.2707467% |
| Categories | 296 |
| Categories with no badge positives | 57 |
| Missing ASIN/title/image/label/category | 0 in each column |
| Malformed image URL scheme | 8 |
| Median title characters | 122 |
| Title character 25th / 75th / 99th percentiles | 78 / 160 / 199 |
| Shortest / longest title | 1 / 1,146 characters |

Observed schema:

| Columns | Inferred pandas type |
|---|---|
| `asin`, `title`, `imgUrl`, `productURL`, `categoryName` | string |
| `stars`, `price` | float64 |
| `reviews`, `boughtInLastMonth` | int64 |
| `isBestSeller` | bool |

This archive contains category names rather than the proposed `category_id`. Preparation creates a deterministic category mapping. Popularity fields are excluded from all main model features; the initial encoders and classifier use cleaned title text only. Category is used in explicitly named baselines and adjustments.

Raw ingestion logged 2,222,742 staged ASINs for 2,222,742 rows. Final eligible-product exclusions, exact/variant/near-duplicate counts, family counts and split prevalences have **not** been produced: preparation was interrupted after ingestion and its temporary database removed. Do not substitute raw row counts for final eligible unique-product counts or frozen family counts.

### Category effects

| Category | Rows | Positives | Badge rate |
|---|---:|---:|---:|
| Health & Personal Care | 8,235 | 485 | 5.8895% |
| Grocery | 6,277 | 313 | 4.9865% |
| Sports & Outdoors | 826,076 | 303 | 0.03668% |
| Pet Supplies | 9,430 | 284 | 3.0117% |
| Power & Hand Tools | 6,455 | 243 | 3.7645% |

The complete category distribution and positive/unbadged product examples are in `results/source_audit.json`. Category rates vary sharply, and one category accounts for a large share of rows. Global ranking lift could therefore arise from category recognition. A valid semantic conclusion requires comparisons against category prevalence, lexical overlap, within-category diagnostics and uncertainty.

### Purchase field: separate descriptive evidence

`boughtInLastMonth` is positive in 161,315 rows (7.2575%) and zero in 2,061,427 rows (92.7425%); the raw audit found no missing observations. All positive values are coarse reporting levels: 50, 100, multiples of 100/1,000, and so on, up to 50,000. Its median and 90th percentile are zero, the 95th percentile is 50, and the 99th percentile is 400.

These zeros have ambiguous meaning and must not automatically represent no sales. Positive values may be rounded or censored. Coverage/reliability differs from a complete transaction ledger. The implemented optional post-lock analysis uses positive reported observations, records unknown/zero coverage, and compares top-500 products with random and category-matched controls. **That analysis has not run.** Purchases are excluded from training, features, tuning and main-model selection.

## Implemented experiment

The repository implements full-catalog deterministic family grouping before sampling, seed-42 family-hash train/validation/test assignments (approximately 70/15/15), persistent manifests, train-only reference retrieval, category baselines, TF-IDF kNN, frozen-embedding logistic/BCE classifiers, validation selection and a held-out evaluation path.

Scoring includes all-product unweighted/weighted prevalence, global/category prior smoothing, positive-minus-negative proximity, and mandatory positive-only maximum/mean/softmax-weighted similarity at K=1,5,20,50 where feasible. Positive-only variants include category-restricted retrieval with global fallback and training leave-family-out category standardization. Frozen classifier candidates compare unweighted logistic loss against capped square-root positive weighting.

Grouping uses exact normalized titles, conservative variant canonicalization and blocked high-confidence character/token similarity. Oversized blocks are skipped and recorded. Such rules can miss real-world families and can overmerge generic variants; zero recorded group overlap is not proof of complete entity resolution. Split hashing does not enforce label or category stratification. Inspect split counts before a real evaluation.

Default GPU plan: both encoders on a 10% label-independent family sample, approximately 220,000 listings before grouping-dependent variation. The smaller common-cohort option is 2%; it must not be compared directly with larger-population metrics. No cohort has been finalized on disk.

| Encoder | Pinned revision | Dimension | Precision / prompt |
|---|---|---:|---|
| all-MiniLM-L6-v2 | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | 384 | CPU float32 benchmark; no added prompt |
| EmbeddingGemma 2 | `914f7f89142e33e77833254d9c9b90c3cef7303b` | 256 | CPU float32 benchmark; symmetric SentenceSimilarity |

The Gemma text-only loader disables vision/audio encoders. Its processor still required torchvision, which was installed. Embeddings are normalized after truncation, checked for invalid values, and stored with product/title/config fingerprints and resumable batch checkpoints. GPU inference uses bfloat16 only when CUDA support is confirmed; otherwise float32. Float16 is prohibited for Gemma.

The evaluator locks validation-selected candidates before loading test labels, computes ranking and category metrics, and provides paired family-bootstrap comparisons against category/lexical baselines. The supplier CLI accepts unseen, label-free products and adds ranked scores and supporting bestseller examples. This implementation still needs the recipient's synthetic and real-data integration validation; code availability is not evidence of completed evaluation.

## Actual local benchmark

Hardware observed: 16 logical CPUs, approximately 31.50 GiB RAM (15.47 GiB available at preflight), Intel Arc 140T graphics, CUDA unavailable, approximately 419 GiB free on the project drive. A project-local Conda Python 3.12 environment was created; its package provenance is `results/environment-lock.txt`.

Both benchmarks encoded the same first 512 raw titles using eight CPU threads, batch size 32, pinned pretrained weights, float32, and normalized output. An eight-title warm-up preceded timing. The benchmark checked finite values and unit norms. This small ordered sample is **not** a representative whole-catalog throughput measurement and is **not** a predictive evaluation.

| Encoder | Encode seconds | Products / second |
|---|---:|---:|
| MiniLM | 3.0318 | 168.87 |
| EmbeddingGemma 2, 256 dimensions | 49.4431 | 10.36 |

Exact records: `results/encoder_benchmark.json`. The full raw audit took about 29.33 seconds. The model cache occupies approximately 1.50 GiB locally. No FAISS build/query throughput or full-run peak-memory measurement has been collected.

Raw vector storage estimates, excluding indexes, metadata, model weights and intermediate copies:

| Products | 256D float32 | 384D float32 | 768D float32 |
|---|---:|---:|---:|
| 2,222,742 | 2.28 GB | 3.41 GB | 6.83 GB |
| 2,000,000 supplier products | 2.05 GB | 3.07 GB | 6.14 GB |

Extrapolating the small CPU benchmark gives approximately 3.3 hours for two million MiniLM titles and 53.6 hours for two million Gemma titles, **excluding retrieval and all overhead**. These are rough planning extrapolations, not measured scalability results. GPU throughput must be measured on the recipient's machine.

## Held-out results and conclusions

**Not run. No AP, Precision@500, Lift@500, NDCG@500, classifier calibration or confidence intervals are reported.** A result table must be populated only from an actual frozen-cohort evaluation.

The audit demonstrates severe class imbalance and strong category effects. It does not establish that semantic similarity predicts badges, improves on category prevalence or TF-IDF, that Gemma improves on MiniLM, or that a supervised head improves on retrieval. These remain the questions for the GPU experiment. No recommendation to deploy or abandon the approach can be based on current evidence.

Even a successful held-out result would measure cross-sectional badge prediction for unseen inferred product families. It would not demonstrate calibrated sales probabilities, future sales prediction or transfer to AliExpress/Alibaba/HS Plus products. Pretrained encoders may themselves have seen overlapping product text; family splits do not establish absence of pretraining contamination.

## Verification and remaining work

Final local checks: `python -m pytest tests -q` completed with **12 passed in 4.64 seconds**. `python -m compileall -q run.py src scripts tests` passed. CLI help, including supplier ranking arguments, was checked. The installed environment passed `python -m pip check`. Unit coverage includes a tiny synthetic ZIP preparation workflow, family/title split integrity, strict label handling, vector validity and truncation, cache identity/order changes, FAISS synthetic neighbors, all-negative neighborhoods, exact ranking metrics, missing metadata, and label-blind unseen-product ranking with mocked encoder plumbing.

No synthetic **real-encoder integration** or real-data model evaluation should be assumed from these unit-test passes. The full smoke commands in the handoff remain unexecuted.

- Complete full family preparation and inspect exclusions, exact/near duplicates and split overlap.
- Run the synthetic integration workflow and then the GPU experiment using the runbook.
- Inspect validation candidates, freeze selections and evaluate the held-out test without iterative test tuning.
- Populate metric/ablation tables, family intervals, plots, examples and category robustness from artifacts.
- Run the separate optional purchase analysis and report its coverage caveats.
- Multimodal, 768D comparisons and LoRA are documented future work; no image experiment/downloader or LoRA training has been executed.

Official loading references: [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [EmbeddingGemma 2 model card](https://huggingface.co/google/embeddinggemma-2), [Google Sentence Transformers guide](https://ai.google.dev/gemma/docs/embeddinggemma/multimodal-embeddinggemma-with-sentence-transformers).
