# Task: Implement and Evaluate a Product Bestseller Discovery System

## 1. Objective and research hypothesis

We are participating in an e-commerce hackathon for HS Plus. The business challenge is to identify approximately 500 high-potential products from a catalog containing potentially millions of candidates.

We want to test the following hypothesis:

**Products that are semantically or visually similar to existing bestsellers are more likely to be bestsellers themselves.**

We have downloaded the **Amazon UK Products Dataset 2023 (approximately 2.2 million products)**. The dataset is already available somewhere inside your current working directory.

Your task is to:

1. Inspect the local dataset and implement a reproducible data preparation pipeline.
2. Generate embeddings of product titles using pretrained models.
3. Implement a nearest-neighbor-based bestseller scoring system.
4. Evaluate whether bestseller labels can be predicted for genuinely held-out product families.
5. Compare the approach against meaningful baselines.
6. Address extreme class imbalance and potential leakage.
7. Optionally evaluate whether product images improve performance.
8. Implement a reusable pipeline that could subsequently rank AliExpress or Alibaba products.
9. Implement lightweight supervised training as a comparison and establish a sensible design for future LoRA fine-tuning.
10. **Execute the experiments, save actual results, and provide a scientific assessment of whether this approach works.**

Prioritize producing correct, interpretable experimental results over implementing unnecessarily sophisticated models.

Do not stop after writing the code. Run the implemented experiments and evaluate the results.

## 2. Dataset inspection

Locate the existing Amazon UK dataset in the current working directory. Search for CSV, Parquet, or compressed files. Do not download another copy unless the expected dataset is genuinely missing.

Expected columns include:

- `asin`: Product identifier.
- `title`: Product title.
- `imgUrl`: Product image URL.
- `isBestSeller`: Binary target label.
- `category_id`: Product category.
- `price`: Product price.
- Other columns may include `stars`, `reviews`, `boughtInLastMonth`, etc.

Do not assume the exact schema without inspecting it.

First, produce a dataset audit reporting:

- Total number of rows and unique products.
- Available columns and their types.
- Number and percentage of positive `isBestSeller` labels.
- Positive rate by category.
- Missing or invalid titles, labels, images, and identifiers.
- Duplicate ASINs, identical titles and approximate duplicate product listings.
- Title length distribution.
- Whether the category mapping exists.
- Distribution of positive labels across categories.
- Estimated memory, disk and computational requirements.

Inspect examples of both positive and negative products.

**Important:** `isBestSeller` is not a direct measurement of virality or future sales. It represents observed bestseller status at the snapshot date. Do not describe it as actual historical virality.

Do not use `stars`, `reviews`, `boughtInLastMonth`, ranking positions, or any popularity-related fields as model features. They may encode information directly related to the target.

Use only product titles and, optionally, product images as inputs to the main embedding models.

Category metadata may be used for stratification, diagnostics, category-aware baselines and explicitly marked scoring variants.

## 3. Data cleaning and leakage prevention

This is critical. A good result is useless if it comes from leakage.

### 3.1 Product-family grouping

Amazon may contain multiple listings corresponding to nearly identical products, such as variations in size, color, packaging and quantity.

Do not use ordinary random row splitting without controlling for these groups.

Implement deterministic, scalable product-family grouping based on:

- ASIN identity where applicable.
- Normalized title matches.
- High-confidence near-duplicate titles, using token or character similarity.
- Additional product information only where it helps establish product identity without leaking the target.

Use efficient blocking, hashing or approximate similarity methods rather than comparing every product with every other product.

Avoid overly aggressive grouping that merges unrelated products simply because they share a category.

Establish the grouping rules before evaluating model performance. Record the rules and thresholds.

### 3.2 Splits

Create persistent, reproducible train/validation/test partitions, approximately:

- Training: 70%.
- Validation: 15%.
- Testing: 15%.

Split by product family, not individual rows.

Use group-aware stratification where feasible to preserve class prevalence and category representation.

Ensure:

- No product family appears in multiple partitions.
- No exact normalized-title duplicates occur across partitions.
- High-confidence near-duplicate contamination is minimized.
- Class prevalences are recorded separately for each split.
- Any categories without sufficient positive examples are identified.

Use a fixed seed, for example `42`, and persist the exact split assignments.

The dataset is a single historical snapshot without a reliable per-product timestamp. Therefore, **do not claim this is a temporal or future-sales evaluation**.

We are measuring cross-sectional generalization to unseen product families.

### 3.3 Label leakage

Inspect product titles for phrases that explicitly reveal bestseller status, such as:

- "Amazon Best Seller"
- "#1 Bestseller"
- Other obvious ranking badges or scraped metadata accidentally appended to titles.

Apply a documented, deterministic removal policy for explicit target-revealing phrases without unnecessarily removing legitimate product attributes.

Never construct embeddings from a string containing the label or other target-derived information.

Pretrained embeddings may be computed for all partitions independently, but retrieval indexes used to score validation/test products must contain only allowed training references and their labels.

Validation/test labels must never enter the reference index, score computation, feature engineering or model fitting.

## 4. Models

Implement a model-agnostic embedding interface with configuration-driven model selection.

### Model A: Fast baseline

Use:

`sentence-transformers/all-MiniLM-L6-v2`

This is a relatively lightweight 384-dimensional text embedding model.

Its purpose is to establish whether the hypothesis works using a simple, computationally inexpensive encoder.

### Model B: Primary model

Use:

`google/embeddinggemma-2`

Official reference:

https://huggingface.co/google/embeddinggemma-2

Use its pretrained text encoder with frozen weights.

EmbeddingGemma 2 supports text and images in a shared embedding space.

For text-only inference, follow the official recommendations:

- Load through Sentence Transformers.
- Disable unused vision and audio encoders when possible, using `config_kwargs`.
- Use the same symmetric similarity task prompt for reference and query products; prefer the official `STS` or SentenceSimilarity prompt.
- Use bfloat16 on compatible GPUs and float32 otherwise.
- **Do not run the EmbeddingGemma 2 forward pass in float16**, because this model can produce invalid embeddings in that precision.
- Normalize embeddings to unit length.
- Start with 256-dimensional Matryoshka embeddings if memory and retrieval efficiency matter.
- Include a 768-dimensional comparison on a manageable subset if resources permit.
- Always normalize again after dimensional truncation.

Use the official model documentation rather than guessing the exact model-loading or pooling API.

### Model C: Optional multimodal experiment

Use EmbeddingGemma 2 with both text and vision enabled.

Official documentation:

https://ai.google.dev/gemma/docs/embeddinggemma/multimodal-embeddinggemma-with-sentence-transformers

For each product with an accessible image, produce a joint representation using the title and image.

Use the model's supported multimodal input format rather than manually concatenating incompatible embeddings.

Do not download millions of images initially.

Start with a representative subset, retaining the same train/validation/test grouping and natural class prevalence.

Cache downloaded images, use bounded concurrency, validate image content, implement retries and record failures.

**Compare text-only and text+image embeddings on exactly the same image-available products.** Otherwise, differences may come from dataset composition instead of modality.

If image access or runtime is a major obstacle, document it and prioritize finishing the text-only experiments.

## 5. Embedding pipeline

Implement efficient, resumable embedding generation.

Requirements:

- Configurable batch size.
- Automatic CUDA/CPU device selection.
- Appropriate inference precision.
- No gradients during frozen inference.
- Efficient columnar or memory-mapped storage.
- Stable correspondence between product IDs and embedding rows.
- L2 normalization.
- Detection of NaNs, infinities and zero vectors.
- Progress logging and checkpointing.
- Incremental processing rather than holding all embeddings in RAM.
- Reuse of cached embeddings when the model, preprocessing and configuration have not changed.
- Model checkpoint/revision, dimensions, prompt, configuration and dataset identity recorded alongside the cache.

Estimate RAM and disk requirements before running large jobs.

For approximately 2.2 million products, 256-dimensional float32 embeddings require around 2.3 GB of raw vector storage; 768-dimensional float32 embeddings require around 6.8 GB, excluding index overhead and other artifacts.

Use an efficient representation or memmapping if necessary.

Make sure that cache contents cannot silently become misaligned with product IDs or reused with incompatible preprocessing.

## 6. Nearest-neighbor retrieval

Use FAISS for scalable nearest-neighbor search.

Normalize embeddings and use cosine similarity, implemented through inner-product search on normalized vectors.

For small datasets, use exact search where computationally feasible.

For larger datasets, use an approximate index such as IVF or HNSW depending on the available RAM, hardware and retrieval requirements.

Measure approximate-neighbor recall against exact neighbors on a representative sample. Report the index configuration.

The reference index must contain only training products when evaluating validation or test products.

Implement at least two retrieval modes:

### 6.1 Global kNN

Search across all training products.

For each query product, retrieve its K nearest neighbors with:

- Neighbor product ID.
- Neighbor title.
- Neighbor label.
- Cosine similarity.
- Category where available.

Support configurable K.

Suggested validation candidates:

`K = [5, 20, 50, 100, 200]`

### 6.2 Category-aware kNN

Implement either category-restricted retrieval or category-aware adjustment of the global-neighbor score.

The purpose is to determine whether the embedding model provides information **beyond simply recognizing that a product belongs to a category with a higher bestseller prevalence**.

For categories with insufficient training neighbors or no positive examples, implement a documented fallback to the global model.

Do not tune parameters using test-set results.

## 7. Bestseller scoring algorithms

Implement several simple, interpretable approaches.

### Score A: Unweighted neighborhood prevalence

For a query product, compute the fraction of K neighbors labeled as bestsellers:

`score = number_of_positive_neighbors / K`

This is the direct implementation of our original hypothesis.

### Score B: Similarity-weighted neighborhood prevalence

Give closer neighbors higher weights.

For example:

`w_i = exp((similarity_i - max_similarity) / temperature)`

Then compute:

`score = sum(w_i * label_i) / sum(w_i)`

Normalize weights for numerical stability.

Tune temperature on validation only.

### Score C: Prior-smoothed weighted prevalence

Because bestseller labels may be rare, local neighborhoods can contain no positive examples, making the raw score unstable.

Implement smoothing:

`score = (alpha * prior + sum(w_i * label_i)) / (alpha + sum(w_i))`

Use either:

- The overall training-set bestseller prior.
- A smoothed category-specific training-set prior.

Tune `alpha` on validation only.

This should reduce extreme predictions from sparse positive neighborhoods.

### Score D: Positive-versus-negative proximity

Implement an additional imbalance-aware retrieval score based on:

- Similarity to the nearest positive training products.
- Similarity to the nearest negative training products.
- The difference or ratio of these similarities.

If useful, maintain separate positive and negative reference indexes.

This is important because, under extreme class imbalance, even relatively large neighborhoods may contain almost no positive examples.

Do not assume the similarity scale is automatically a calibrated probability.

Use appropriate class-prior correction if constructing a density-ratio-style score.

### Scoring requirements

All scores must:

- Be computed without using the query product's label.
- Work with new, unseen product titles.
- Be numerically stable.
- Handle missing category metadata.
- Handle rare classes and empty neighborhoods.
- Be reproducible from saved artifacts.

Keep the scoring system understandable. Avoid adding numerous arbitrary heuristics without evidence of improvement.

## 8. Baselines

A good evaluation must establish whether embedding similarity actually adds useful information.

Implement at least:

**B0: Global prevalence baseline**

Every product receives the same score equal to the training positive rate.

This is the chance/reference baseline for classification and ranking.

**B1: Category prevalence baseline**

Predict a product's score using the smoothed historical bestseller prevalence in its category.

All category statistics must come from training data only.

This is a particularly important baseline because Amazon bestseller labels are category dependent.

**B2: Lexical similarity baseline**

Use TF-IDF representations of titles and a nearest-neighbor scorer with the same basic methodology.

This checks whether semantic embeddings outperform ordinary text overlap.

**B3: Lightweight supervised classifier**

Train a simple regularized logistic regression or linear classification head on the frozen embeddings.

This is useful for answering a separate question:

Does the embedding contain predictive bestseller information that our kNN scoring algorithm fails to exploit?

Start with a lightweight linear model, not a complex neural network.

For imbalance, test unweighted versus appropriately class-weighted logistic/BCE loss using the validation set.

Optionally add CatBoost or LightGBM if already available and straightforward, but do not let this delay the main experiment.

All models must use identical held-out partitions for fair comparison.

## 9. Class imbalance

First measure the actual positive rate. Do not assume its value.

Address imbalance in both evaluation and optional supervised training.

### Evaluation

Do not rely on classification accuracy.

Prioritize ranking and precision-recall metrics.

### Supervised learning

Use binary cross-entropy with logits as the default objective.

For positive class weighting, consider:

`pos_weight = min(20, sqrt(N_negative / N_positive))`

Treat this as an initial heuristic, not an automatically optimal value.

Compare against unweighted loss and tune using validation metrics.

Do not artificially rebalance validation or test data.

If training uses oversampling or negative sampling, ensure evaluation still represents the real product distribution.

Recognize that heavy class weighting can improve minority-class sensitivity while worsening probability calibration.

Do not add focal loss initially unless there is a demonstrated reason.

## 10. Evaluation protocol

This is one of the most important sections.

### Primary model-selection metric

Use **Average Precision (AP)** on the validation set.

Report its relationship to the positive-class prevalence.

### Business-facing ranking metrics

Report:

- Precision@100
- Precision@500
- Precision@1000
- Lift@100
- **Lift@500**
- Lift@1000
- Recall@500
- NDCG@500

Define:

`Lift@K = Precision@K / positive_prevalence_in_evaluation_population`

For example, a lift of 3 means the top K recommendations contain three times the positive rate of random selection.

Handle edge cases where K exceeds the evaluated population or where a metric is undefined.

### Additional metrics

Report:

- ROC-AUC as a secondary metric.
- Average Precision.
- Class prevalence.
- Macro category-level AP where defined.
- Category-specific Precision@K or lift for adequately populated categories.
- Prediction-score distributions for positives and negatives.

For classifiers that output probabilities, report Brier score or calibration diagnostics separately from ranking quality.

### Mandatory experimental procedure

1. Create and freeze the data splits.
2. Embed products using pretrained models.
3. Build retrieval indexes from training products only.
4. Tune scoring hyperparameters and choose the model using validation data.
5. Lock all model, scoring and configuration choices.
6. Evaluate the selected configurations on the held-out test set.
7. Report test performance without iteratively optimizing against it.

If the test results are disappointing, explain why rather than repeatedly adjusting parameters against the test set.

### Statistical uncertainty

Estimate confidence intervals for the most important metrics, using product-family-level bootstrapping where practical.

In particular, quantify uncertainty in the difference between your method and the category-prevalence baseline.

Also verify whether apparent gains are driven entirely by one or two product categories.

### Leakage diagnostics

Explicitly test:

- Group overlap between partitions.
- Exact and high-confidence near-duplicate overlap.
- Whether removing suspicious bestseller-related words changes results.
- Whether a strong improvement survives category-aware baselines.
- Whether top retrieved neighbors are genuinely distinct products.
- Whether results are stable across reasonable K values.

Optionally conduct a training-label permutation sanity check on validation data: destroying the relationship between embeddings and labels should eliminate the meaningful signal.

## 11. Efficient experiment execution

We have limited hackathon time and may not have extremely powerful hardware.

Before processing, inspect:

- CPU.
- GPU and VRAM.
- Available RAM.
- Available disk.
- Installed dependencies.
- Existing model caches.

Use an isolated environment where necessary and follow any existing repository instructions or software-installation restrictions.

Do not spend all available resources on one giant experiment before obtaining any useful measurements.

### Execution order

**Stage 1 — Data audit and smoke test**

- Load the existing dataset.
- Verify labels and columns.
- Implement split/deduplication.
- Run end-to-end on a small representative subset.
- Verify metrics and neighbor retrieval.

**Stage 2 — Fast model**

- Run MiniLM on a meaningful representative sample.
- Aim initially for approximately 100,000–250,000 products if appropriate.
- Preserve natural class prevalence and group separation.
- If there are too few positives, increase the sample instead of creating an artificially balanced evaluation set.
- Evaluate the different kNN scores and all simple baselines.

**Stage 3 — EmbeddingGemma 2**

- Run frozen text-only EmbeddingGemma 2 on the same sample.
- Compare the same scores against MiniLM.
- If feasible, expand the stronger approach toward the full dataset.

**Stage 4 — Full-scale experiment**

- Use the complete dataset if computationally feasible.
- Prefer a complete MiniLM experiment over a barely started full-scale EmbeddingGemma experiment.
- Evaluate the strongest approach on the final held-out test population.

**Stage 5 — Optional image experiment**

- If time and resources allow, run the multimodal comparison on an appropriately controlled subset.
- Use identical products and splits for text-only versus multimodal evaluation.

The exact sample size should depend on the observed class prevalence and hardware.

Make sure sampling is representative. Do not oversample positives in evaluation and then present the results as population-level performance.

If different models are evaluated on different populations, do not make direct performance claims from those scores.

Keep checkpoints and incremental artifacts so interrupted runs can resume.

## 12. Future fine-tuning architecture

I do **not** want full embedding-model fine-tuning to delay the initial experiments.

However, design the code so future fine-tuning is straightforward.

### First supervised experiment: Frozen encoder + classification head

Train a logistic regression or small linear head on frozen embeddings.

Use:

- BCE with logits or an equivalent logistic objective.
- Validation-based class weighting.
- Regularization.
- Early stopping/model selection based on validation AP where applicable.

Compare directly against the frozen kNN approaches.

### Future LoRA experiment

If the frozen embedding results justify further work, implement or document an optional LoRA adaptation mode for EmbeddingGemma 2.

Suggested starting configuration:

- LoRA rank: 8 or 16.
- Alpha: 16 or 32.
- Dropout: approximately 0.05.
- Adapt appropriate text attention projections after verifying actual module names.
- Freeze the rest of the model initially.
- Train a lightweight scoring head.
- Use a small learning rate and validation-based early stopping.

The **first objective should be class-weighted BCE with logits** on bestseller labels.

For subsequent experiments, consider a pairwise ranking objective:

`L_pair = softplus(-(score_positive - score_negative))`

Construct positive/negative pairs within comparable product categories, preferably using informative hard negatives.

A possible combined objective is:

`L = L_BCE + lambda * L_pair + mu * L_preserve`

Where:

- `L_BCE` is the supervised classification loss.
- `L_pair` encourages higher scores for positive products than comparable negatives.
- `L_preserve` optionally discourages excessive deviation from the frozen embedding representation.

Do not assume every bestseller should be semantically close to every other bestseller. Bestsellers from unrelated categories are not necessarily meaningful positive semantic pairs.

Likewise, do not use ordinary MultipleNegativesRankingLoss with arbitrary same-class pairs without considering false-negative and semantic-diversity problems.

If future contrastive fine-tuning is attempted, construct meaningful category-aware product pairs or triplets and explicitly test whether adapted embeddings improve nearest-neighbor retrieval.

After LoRA adaptation, compare:

1. Frozen-embedding kNN.
2. Fine-tuned-embedding kNN.
3. Frozen-embedding linear classifier.
4. Fine-tuned embedding + scoring head.

This distinguishes improvement in embedding geometry from improvement due to a supervised classifier.

Do not execute expensive LoRA training as part of the mandatory initial experiment.

Official fine-tuning reference:

https://ai.google.dev/gemma/docs/embeddinggemma/fine-tuning-embeddinggemma-with-sentence-transformers

## 13. Reusable product-discovery pipeline

Implement a clean inference interface for future supplier products.

It should accept a table containing:

- `product_id`
- `title`
- Optional `image_url` or local image
- Optional `category_id`
- Optional `price` for reporting, not necessarily scoring

For each supplier product:

1. Apply the same preprocessing.
2. Generate embeddings using the selected model.
3. Search the historical training/reference catalog.
4. Calculate the chosen bestseller-potential score.
5. Identify supporting nearest-neighbor examples.
6. Return a ranked list.

Include output columns such as:

- `product_id`
- `title`
- `score`
- `rank`
- `category`
- `nearest_bestseller_ids`
- `nearest_bestseller_similarities`
- `nearest_bestseller_titles`
- A neighborhood-reliability indication, where possible.

Implement an easy way to request the top 500 recommendations.

The pipeline must support entirely unseen products, not just products already in the Amazon dataset.

For the hackathon demonstration, use held-out Amazon products as simulated unseen supplier candidates.

Do not label a similarity-based score as a calibrated future sales probability unless calibration and transfer validity have been established.

Category IDs may not map directly between Amazon and AliExpress, so support a global-retrieval fallback.

Do not scrape AliExpress yet; concentrate on getting the scientific experiment and reusable inference interface correct.

## 14. Software quality and project structure

Use Python, PyTorch, Sentence Transformers, FAISS and standard scientific Python tools.

Prefer a small, modular project over a monolithic notebook.

A suggested structure is:

- `src/data.py` — dataset loading, cleaning, grouping and splitting.
- `src/embeddings.py` — embedding model interface and cached inference.
- `src/retrieval.py` — FAISS index construction and nearest-neighbor search.
- `src/scoring.py` — kNN and similarity-based scoring strategies.
- `src/baselines.py` — prevalence, TF-IDF and linear supervised baselines.
- `src/evaluation.py` — metrics and statistical evaluation.
- `src/training.py` — lightweight supervised training and optional future adaptation.
- `src/predict.py` — scoring new supplier catalogs.
- `configs/` — experiment configurations.
- `scripts/` or `run.py` — command-line entry points.
- `tests/` — essential correctness tests.
- `results/` — evaluation reports, plots and ranked predictions.

Adapt this structure if the existing repository already has useful conventions.

Provide CLI commands for preparing data, generating embeddings, evaluating models and ranking a new catalog.

### Implementation requirements

- Reproducible random seeds.
- Clear dependency definitions.
- Configuration-driven experiments.
- Consistent artifact and checkpoint paths.
- Reusable embedding caches.
- No hardcoded machine-specific paths.
- No unnecessary external services.
- Explicit failure handling.
- Minimal but useful tests.
- Concise documentation and docstrings.

Do not modify or overwrite the original dataset.

Do not add large downloaded data, image caches, model weights or embedding arrays to Git.

### Tests

At minimum test:

1. No product-family overlap between train/validation/test.
2. Correct label parsing.
3. Correct embedding dimensions and normalization.
4. No NaNs or invalid embeddings.
5. Retrieval returns expected neighbors on a synthetic example.
6. A query never uses its own hidden label in scoring.
7. kNN scoring works with all-negative neighborhoods.
8. Correct Precision@K, AP and Lift@K on small synthetic cases.
9. Missing images and missing categories are handled correctly.
10. Cached embeddings maintain product-ID alignment.
11. Predicting a new product works end-to-end.

## 15. Required results and reporting

Create a comprehensive but concise `REPORT.md`.

Include:

### A. Dataset

- Exact dataset filename and schema.
- Number of unique products.
- Positive label prevalence.
- Category distribution.
- Duplicate/near-duplicate findings.
- Final train/validation/test sizes and prevalence.
- Excluded records and reasons.

### B. Experiment configurations

For every model:

- Model identifier and revision.
- Text/image configuration.
- Prompt format.
- Embedding dimension.
- Precision.
- Number of embedded products.
- Reference/index size.
- Retrieval settings.
- Selected scoring hyperparameters.
- Training configuration where applicable.

### C. Main results

Present a comparison table with at least:

| Method | Test products | AP | P@500 | Lift@500 | NDCG@500 |
|---|---:|---:|---:|---:|---:|
| Global prevalence | | | | | |
| Category prevalence | | | | | |
| TF-IDF kNN | | | | | |
| MiniLM kNN | | | | | |
| EmbeddingGemma 2 kNN | | | | | |
| Frozen-embedding classifier | | | | | |
| Optional multimodal approach | | | | | |

Include only configurations that were actually evaluated.

Clearly distinguish validation from final test results. Never fill missing results with estimates.

### D. Ablations

Where available, analyze:

- K neighbors.
- Weighted versus unweighted scoring.
- Prior smoothing.
- Global versus category-aware retrieval.
- MiniLM versus EmbeddingGemma.
- 256 versus 768 dimensions.
- Text-only versus multimodal.
- kNN versus supervised linear classification.

Avoid unnecessary combinatorial sweeps.

### E. Visualizations

Produce:

- Model performance comparison.
- Precision/lift versus K.
- Positive/negative prediction-score distributions.
- Category-specific performance.
- Several example successful and unsuccessful recommendations, showing nearest-neighbor evidence.

### F. Interpretation

Answer these questions directly:

1. Does semantic nearest-neighbor similarity predict bestseller status better than random ranking?
2. Does it outperform the category-prevalence baseline?
3. Does it outperform lexical TF-IDF similarity?
4. Does EmbeddingGemma 2 improve over the smaller model?
5. Does the approach work broadly or only in certain categories?
6. Does a supervised linear classifier significantly outperform kNN?
7. Is the improvement meaningful given class imbalance and uncertainty?
8. What are the most common failure cases?
9. How likely is the method to transfer to AliExpress or HS Plus products, and what remains unvalidated?
10. Should we continue with this idea, add supervised learning, or pursue another product-selection approach?

Be critical and evidence-based. Do not exaggerate improvements.

### G. Runtime and scalability

Report:

- Embedding throughput.
- Index build time.
- Query throughput.
- Peak/estimated memory.
- Disk consumption.
- Approximate resources required for ranking 2 million supplier products.

### H. Final deliverables

At completion I expect:

1. A fully implemented, runnable project.
2. The original dataset preserved.
3. Reproducible train/validation/test manifests.
4. Working pretrained embedding generation.
5. Working FAISS kNN retrieval and scoring.
6. Working baselines.
7. A valid held-out evaluation with actual metrics.
8. A reusable supplier-product ranking interface.
9. A lightweight supervised learning baseline.
10. An optional, documented path toward LoRA fine-tuning.
11. A clear `README.md`.
12. A completed `REPORT.md` with results and conclusions.

**Important execution instruction:** Implement, test, and then actually run the experiments. Do not finish by saying the architecture has been implemented without performing evaluation.

Prioritize the fast baseline and frozen EmbeddingGemma text-only experiment. If resource limitations prevent completing the full dataset or multimodal experiments, execute the largest scientifically valid subset that is feasible, report its coverage, and clearly distinguish completed results from outstanding experiments.

The final objective is not to obtain the highest possible score at any cost. It is to determine whether nearest-neighbor similarity to existing bestsellers is a scientifically defensible and commercially promising basis for selecting new e-commerce products.