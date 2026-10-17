# Task: Upgrade the Bestseller Discovery Repository for GPU Fine-Tuning, Evaluation and Reproducible Handoff

## 1. Objective

We have an existing Python repository implementing an e-commerce product discovery system based on the Amazon UK Products Dataset 2023.

The original hypothesis is:

**Products with embeddings similar to existing bestsellers are more likely to have bestseller potential themselves.**

The existing project should already contain some combination of:

- Amazon UK dataset preparation and cleaning.
- `isBestSeller` labels.
- Train/validation/test splits.
- Product-title embedding generation.
- MiniLM and/or EmbeddingGemma 2.
- FAISS nearest-neighbor retrieval.
- Bestseller scoring methods.
- Evaluation metrics and experimental results.
- Potentially a lightweight supervised classifier.

I now have access to an **NVIDIA RTX 4060 GPU** and want to extend this repository so that I can fine-tune the embedding model, evaluate it against the original frozen model, and share the repository with other developers or coding agents.

**Your task is to inspect the existing repository, implement everything necessary for GPU fine-tuning, document the entire workflow, and run an initial end-to-end training and evaluation experiment.**

Do not rewrite working components unnecessarily. Reuse existing architecture, data preparation, split manifests, embedding interfaces, retrieval methods and evaluation code.

The completed repository must be usable by another person who has only the repository, the Amazon UK dataset and access to a compatible GPU.

The workflow must support configurable time budgets of approximately **2 hours, 5 hours and 24 hours**, plus a very short smoke-test mode.

These budgets refer to the end-to-end experiment on a prepared environment, including training and evaluation—not just GPU gradient-update time.

---

## 2. First inspect the existing repository

Before implementing anything:

1. Read `README.md`, existing agent instructions, configuration files and relevant documentation.
2. Identify the current project structure and available CLI commands.
3. Identify which models and embedding configurations are already implemented.
4. Find the current dataset and train/validation/test manifests.
5. Inspect how data deduplication and group-based splitting were performed.
6. Inspect the existing model evaluation, retrieval and bestseller scoring pipelines.
7. Review previously reported benchmark results, if present.
8. Identify existing dependencies, environment setup and artifact paths.
9. Check GPU detection and training compatibility.

Produce a concise internal implementation plan.

Preserve existing functionality. Training support should be an extension of the current repository, not a separate experimental codebase.

**Do not regenerate the original data splits simply because a new training pipeline is being added.**

If the existing splits are valid, reuse them exactly. If you discover serious leakage or invalid evaluation logic, fix the problem, document it and regenerate all relevant baselines using the corrected split before comparing results.

Do not overwrite previous experiment outputs.

---

## 3. Hardware compatibility and performance

### Primary target

Optimize for an RTX 4060 with approximately 8 GB VRAM.

Detect the actual GPU and available VRAM rather than assuming the precise model.

The training pipeline must also work on larger GPUs without unnecessary restrictions.

### Required model

The primary fine-tuning target is:

`google/embeddinggemma-2`

Official documentation:

https://ai.google.dev/gemma/docs/embeddinggemma/fine-tuning-embeddinggemma-with-sentence-transformers

PEFT documentation:

https://www.sbert.net/examples/sentence_transformer/training/peft/README.html

### Memory optimization

We currently want to fine-tune product-title embeddings, not images.

For EmbeddingGemma 2, initialize the text-only components:

```python
SentenceTransformer(
    "google/embeddinggemma-2",
    config_kwargs={
        "vision_config": None,
        "audio_config": None,
    },
)
```

Use the currently supported API and verify that the actual loaded model and parameter count are correct.

EmbeddingGemma 2 requires special attention to numerical precision:

- Prefer BF16 when supported.
- Use FP32 when BF16 is unavailable.
- **Do not use FP16 for EmbeddingGemma 2.**
- Check model outputs and gradients for NaNs and infinities.

Use `torch.cuda.is_bf16_supported()` to check compatibility.

Implement GPU-friendly options:

- LoRA instead of full fine-tuning.
- Gradient accumulation.
- Gradient checkpointing where supported.
- Configurable maximum title length.
- Configurable microbatch size.
- Automatic CUDA detection.
- CPU fallback for lightweight functionality and tests.
- Optional 8-bit optimizer or 4-bit quantization only if necessary and verified compatible.

Do not introduce QLoRA by default if ordinary BF16 LoRA fits in VRAM.

Do not silently switch models or precision because of an out-of-memory error.

Implement an informative GPU preflight reporting:

- GPU name.
- Total and available VRAM.
- CUDA and PyTorch versions.
- BF16 support.
- Estimated model memory.
- Selected microbatch size.
- Trainable parameter count.
- Expected experiment workload.

### Initial optimization settings

Use reasonable starting defaults:

- LoRA rank: 8.
- LoRA alpha: 16.
- LoRA dropout: 0.05.
- Target attention query/value projection layers initially.
- Maximum sequence length: 96 tokens, configurable.
- Microbatch size: 4 or smaller if needed.
- Gradient accumulation: configurable.
- Effective batch size: approximately 32 where feasible.
- AdamW optimizer.
- Initial LoRA learning rate: around 1e-4.
- Initial classification-head learning rate: around 3e-4.
- Warmup: approximately 3–5%.
- Gradient clipping: 1.0.

These are starting configurations, not fixed truths.

Inspect the actual model architecture to identify the correct LoRA target-module names.

Verify that adapters are attached correctly, that the base parameters are frozen, and that gradients reach the trainable parameters.

Run an actual forward/backward pass before implementing longer training.

---

## 4. Implement two supervised training approaches

I want to determine whether fine-tuning improves our original bestseller-discovery concept.

Implement two levels of training.

### A. Frozen encoder + linear classification head

This is the fast supervised baseline.

Architecture:

`Product title → Frozen EmbeddingGemma 2 → Embedding → Linear classifier → Bestseller logit`

Use cached frozen embeddings.

Start with regularized logistic regression or a small linear classification head.

Train using BCE with logits or the equivalent logistic objective.

Purpose:

- Establish whether embeddings contain learnable bestseller-prediction information.
- Provide a cheap supervised benchmark.
- Avoid unnecessary LoRA experiments if a linear model already performs well.

This experiment should be inexpensive enough to execute as part of every major benchmark.

### B. LoRA fine-tuning + classification head

This is the main new experiment.

Architecture:

`Product title → EmbeddingGemma 2 with LoRA → Normalized embedding → Trainable classification head → Bestseller logit`

Train the LoRA parameters and classification head jointly.

Freeze the base encoder parameters.

Use BCE with logits as the initial objective.

Implement configurable positive-class weighting to handle imbalance.

**Important:** `isBestSeller=True` is treated as evidence of a successful product. `isBestSeller=False` means no bestseller badge, not necessarily a commercially unsuccessful product.

Therefore, the supervised task is to predict the observed bestseller label, not actual future sales volume.

Do not interpret non-bestsellers as verified poor-selling products.

### Preserve embedding quality

Our original intended application is nearest-neighbor retrieval.

Therefore, it is not enough for a fine-tuned model to achieve better classification accuracy. It must also be evaluated as an embedding model.

Implement optional representation-preservation regularization if useful.

For example, a penalty between the original frozen embedding and the LoRA-updated embedding can discourage excessive semantic drift.

Keep this optional and disabled initially unless the results justify it.

Do not implement an unnecessarily complex contrastive-training system as part of the mandatory initial upgrade.

---

## 5. Class imbalance and loss functions

Inspect the actual positive-class frequency before deciding how to balance training.

Implement:

- Unweighted BCE as a reference.
- Configurable positive-class-weighted BCE.
- Optional balanced or positive-enriched training batches.
- Validation-driven loss-weight selection.

Avoid accidentally correcting imbalance twice, for example by combining aggressive positive oversampling with an equally aggressive positive-class loss weight.

If positives are extremely rare, ensure the training sample contains enough positive examples to learn meaningful patterns.

Training examples may be sampled differently from their natural distribution, but validation and test must preserve the actual evaluation population.

Record sampling rules and any correction applied to the training objective.

Avoid using classification accuracy as the main metric.

### Future ranking losses

Keep the training interface extensible for future objectives.

A possible next experiment is a category-aware pairwise ranking loss:

`L_pair = softplus(-(score_positive - score_negative))`

For this experiment, compare positive and non-bestseller products within comparable categories.

Do not automatically treat all positive products as semantically similar or all negative products as dissimilar.

In particular, ordinary supervised contrastive learning can be inappropriate when all products with the same bestseller label are treated as one semantic class.

**For now, prioritize successful LoRA+BCE training and valid before/after evaluation.**

---

## 6. Preserve the original nearest-neighbor hypothesis

This is a central requirement.

The fine-tuned model should be evaluated using **two independent scoring approaches**.

### Approach 1: Supervised bestseller prediction

Use the trained classification head directly.

Produce a bestseller-potential score for each held-out product.

Evaluate the model's ranking performance.

### Approach 2: Fine-tuned embedding retrieval

Discard the classification head for retrieval purposes.

Use the adapted encoder to generate new embeddings.

Build a fresh FAISS index using only the permitted training/reference products.

Evaluate the same kNN scoring methods as in the original repository:

- Fraction of positive neighbors.
- Similarity-weighted positive prevalence.
- Prior-smoothed positive prevalence.
- Positive-only nearest-neighbor retrieval.
- Category-aware variants, where implemented.

Crucially:

**Do not reuse original frozen-model embeddings when evaluating the fine-tuned retrieval model.**

Both query embeddings and reference embeddings must be generated by the same selected encoder checkpoint.

The embedding cache must uniquely identify the model revision, LoRA adapter checkpoint, preprocessing configuration, embedding dimension and prompt.

Rebuild or revalidate FAISS indexes accordingly.

Use the same embedding normalization, truncation and retrieval conventions as the original experiment wherever possible.

If testing 256-dimensional embeddings, verify that truncation and renormalization are implemented correctly. Also support the full 768 dimensions, because fine-tuning may affect the original model's Matryoshka behavior.

The most interesting outcome could be:

- The supervised head improves classification.
- But embedding-neighborhood quality does not improve.

If this happens, report the distinction clearly.

It would mean supervised learning helps bestseller prediction but has not necessarily improved our original retrieval idea.

---

## 7. Evaluation and leakage prevention

Maintain the original scientifically valid evaluation protocol.

### Data partitions

Reuse the frozen train/validation/test splits.

Verify:

- Product-family disjointness.
- No exact duplicate leakage.
- No high-confidence near-duplicate contamination.
- No use of validation/test labels during training.
- No target information embedded accidentally in titles.
- No popularity-related metadata used as model input.

Do not tune on the test set.

Use the validation partition for:

- Learning-rate selection.
- Class-weight selection.
- Early stopping.
- Checkpoint selection.
- kNN scoring hyperparameters, if applicable.

Only evaluate the final selected configuration on the held-out test set.

If repeated test evaluations have already been used to guide development, disclose this limitation and avoid presenting the test set as untouched.

### Metrics

Primary metric:

**Average Precision (AP).**

Also report:

- Precision@100.
- Precision@500.
- Precision@1000.
- Lift@500.
- Recall@500.
- NDCG@500.
- ROC-AUC.
- Positive-class prevalence.

Calculate Lift@K relative to the positive prevalence in the evaluated population.

Include category-specific results where statistically meaningful.

For probabilistic classification heads, include calibration metrics separately from ranking performance.

### Mandatory comparisons

Evaluate the following methods on the same held-out product population:

1. Global prevalence baseline.
2. Category prevalence baseline.
3. Original frozen-embedding kNN.
4. Original positive-only kNN.
5. Frozen embeddings + linear classifier.
6. LoRA embeddings + kNN.
7. LoRA embeddings + positive-only kNN.
8. LoRA embeddings + classification head.

Reuse other existing baselines if they are already implemented.

Do not report model improvements caused merely by evaluating different product subsets.

For a quick experiment, a fixed representative evaluation subset is acceptable, provided it preserves natural prevalence and is used consistently across models.

For longer experiments, use the full held-out set if feasible.

Never compare subset metrics directly against full-test metrics as though they were equivalent.

### Checkpoint evaluation

Frequent full-corpus re-embedding is likely to be expensive.

Implement two evaluation levels:

**Lightweight validation:** Evaluate the classification head and, where feasible, a fixed retrieval-validation subset during training.

**Full evaluation:** After training, reload the selected checkpoint, regenerate the necessary reference/query embeddings and run the established evaluator.

Use a fixed training-only reference subset for quick retrieval checks. Select retrieval checkpoints using validation performance, not test outcomes.

Provide clear separation between intermediate validation metrics and final test metrics.

---

## 8. Configurable experiment-duration presets

Implement four named presets:

- `smoke`
- `2h`
- `5h`
- `24h`

Store them in version-controlled configuration files.

The presets must control the overall experiment budget, not simply set a fixed epoch count.

A long experiment should process more training data or train longer where validation supports it, rather than repeating epochs blindly.

### Smoke preset

Purpose: Verify that training and evaluation work.

Requirements:

- Small dataset subset.
- Forward and backward passes.
- Optimizer steps.
- Save checkpoint.
- Reload checkpoint.
- Generate adapted embeddings.
- Build a small index.
- Evaluate on a tiny held-out sample.
- Report GPU memory usage.

This should be a short technical test, not a meaningful scientific benchmark.

### 2-hour preset: Fast proof of concept

Goal: Obtain a meaningful before/after comparison quickly.

Suggested strategy:

- Use a representative and sufficiently large training subset.
- Ensure adequate positive-label coverage.
- Run the frozen linear-head baseline.
- Run one LoRA+BCE configuration.
- Use limited hyperparameter tuning.
- Use early stopping and validation AP.
- Reserve enough runtime to regenerate embeddings and complete final evaluation.

Focus on proving that the complete pipeline works and identifying whether fine-tuning adds signal.

### 5-hour preset: Stronger single-GPU experiment

Goal: Obtain a more reliable assessment.

Suggested strategy:

- Increase training coverage.
- Train longer when validation metrics justify it.
- Compare unweighted and weighted BCE if feasible.
- Evaluate more checkpoints.
- Compare frozen versus LoRA retrieval quality.
- Run additional category diagnostics.
- Evaluate on a larger or complete held-out population where feasible.

Avoid searching dozens of configurations.

### 24-hour preset: Extended experiment

Goal: Use the available compute for a stronger experiment and more reliable model selection.

Suggested strategy:

- Use as much of the training dataset as feasible.
- Run a small number of controlled LoRA configurations.
- Include a meaningful loss-weight or regularization ablation if time permits.
- Select models using validation data.
- Perform thorough final evaluation.
- Include uncertainty estimates and category-level failure analysis.

If adequate training coverage can be achieved earlier, use the remaining budget for controlled experiments rather than blindly increasing the number of epochs.

### Runtime-budget management

The specified budgets are targets, not guaranteed runtimes.

Implement a short throughput calibration before starting each preset.

Measure:

- Training steps per second.
- Examples per second.
- GPU peak memory.
- Embedding throughput.
- FAISS indexing time.
- Approximate evaluation time.

Use these measurements to estimate how many steps and examples can realistically be processed.

Allocate time for:

1. Loading and preparation.
2. Training.
3. Checkpoint selection.
4. Re-embedding.
5. Retrieval evaluation.
6. Report generation.

For example, a two-hour preset should not spend the entire two hours training and then require several more hours for evaluation.

Implement a configurable wall-clock deadline and a safety margin.

When the remaining time approaches the estimated cost of evaluation, save the current state and proceed to final evaluation.

If the initial timing estimate proves inaccurate, produce the most complete valid result possible and report exactly which stages finished.

Do not promise that a specific number of examples or epochs will fit a given time budget without benchmarking the actual hardware.

### Additional controls

Allow overrides for:

- Maximum runtime.
- Maximum steps.
- Maximum training examples.
- Microbatch size.
- Gradient accumulation.
- Learning rate.
- LoRA rank.
- Embedding dimension.
- Validation frequency.
- Random seed.
- Checkpoint selection metric.

The preset configurations should be easy to inspect and modify.

---

## 9. Checkpoints and resumability

Implement robust checkpointing.

Each training run should have its own output directory.

Persist:

- LoRA adapter weights.
- Classification head.
- Optimizer state.
- Scheduler state.
- Training step and epoch.
- Random seeds and relevant RNG state.
- Current and best validation metrics.
- Training configuration.
- Model identifier and revision.
- Dataset/split identity.
- Software version information.

Support resuming an interrupted run without resetting the optimizer or learning-rate schedule.

Restore the sampler position where practical, or document any limitations.

Provide separate methods for:

- Resuming training.
- Loading the best checkpoint for evaluation.
- Loading the adapted embedding encoder for inference.

An adapter-only checkpoint must be reloadable with the original base model.

Test this explicitly.

Do not rely on Python objects remaining in memory after training.

Keep the best checkpoint, latest resumable checkpoint and final report. Avoid accumulating unnecessary full checkpoints or duplicate embedding caches.

---

## 10. Consistent CLI commands

I want the final repository to support a straightforward workflow.

Reuse the existing CLI if it is suitable. Otherwise, implement a single clean CLI with consistent commands.

The following is my preferred interface. Adapt naming only where necessary to preserve repository consistency.

### Hardware and dataset preflight

```bash
python -m bestseller doctor
```

Should report environment, GPU, dependencies, data paths and readiness for fine-tuning.

### Dataset preparation

```bash
python -m bestseller prepare --data data/raw/amazon_uk_products.csv
```

Should validate the dataset and reuse existing valid splits.

### Smoke test

```bash
python -m bestseller train --preset smoke
```

### Two-hour fine-tuning

```bash
python -m bestseller train --preset 2h
```

### Five-hour fine-tuning

```bash
python -m bestseller train --preset 5h
```

### One-day fine-tuning

```bash
python -m bestseller train --preset 24h
```

### Explicit training method

```bash
python -m bestseller train --preset 2h --method lora_bce
```

Also provide a `linear_probe` method for the frozen-embedding supervised baseline.

### Evaluate an existing checkpoint

```bash
python -m bestseller evaluate --run-dir runs/<run_id>
```

This should evaluate the selected checkpoint and produce supervised-head and embedding-retrieval comparisons where applicable.

### Resume training

```bash
python -m bestseller train --resume runs/<run_id>
```

### Score new candidate products

```bash
python -m bestseller predict \
  --run-dir runs/<run_id> \
  --input data/candidates.csv \
  --top-k 500
```

The prediction interface should support at least:

- Supervised-head scores.
- Fine-tuned embedding retrieval scores.
- Original frozen-model retrieval where available.

It should not require candidate bestseller labels.

### One-command workflow

Provide one command that performs the complete process:

`preflight → prepare/reuse data → train → select checkpoint → evaluate → report`

For example:

```bash
python -m bestseller run --preset 2h
```

Do not create duplicate implementations of training and evaluation for this wrapper.

It should call the same internal modules as the individual commands.

**Every command shown in the final documentation must be executed and verified**, at least using the smoke preset where appropriate.

Do not leave pseudocode commands in the README.

---

## 11. Dataset and repository portability

The repository must work on another computer without editing Python source code.

Provide a predictable default directory structure, such as:

```text
project/
├── README.md
├── pyproject.toml
├── configs/
│   ├── smoke.yaml
│   ├── 2h.yaml
│   ├── 5h.yaml
│   └── 24h.yaml
├── data/
│   ├── raw/
│   ├── processed/
│   └── candidates/
├── src/
├── tests/
├── runs/
└── docs/
    ├── SETUP.md
    ├── DATA.md
    ├── TRAINING.md
    ├── EVALUATION.md
    └── AGENT_HANDOFF.md
```

This structure is illustrative. Prefer consistency with the actual repository over reorganizing everything unnecessarily.

### Data handling

The dataset is the Amazon UK Products Dataset 2023.

Source:

https://www.kaggle.com/datasets/asaniczka/amazon-uk-products-dataset-2023

Document:

- Where to place the dataset.
- Which filename is expected.
- Which columns are required.
- How the program locates the dataset.
- How to specify a custom dataset path.
- How the data is cleaned.
- Where split manifests are stored.
- How to recreate or verify the preprocessing.
- Which files are safe to delete or regenerate.

Do not assume the dataset is committed to Git.

Support configurable data directories through CLI arguments or environment variables.

Prefer relative paths.

Avoid hardcoded usernames, absolute Windows paths or machine-specific directories.

### Cross-platform operation

The primary hardware target may be a Windows computer with an RTX 4060.

Provide setup instructions for:

- Windows, preferably through WSL2 when that is the most reliable path.
- Linux with NVIDIA CUDA.

For native Windows, document whether each dependency is supported. If the tested FAISS or training setup works only under WSL2, say so explicitly.

Use a reproducible environment specification.

Pin compatible dependency versions, especially:

- PyTorch.
- Transformers.
- Sentence Transformers.
- PEFT.
- Accelerate.
- FAISS.
- NumPy and related scientific libraries.

Use the repository's existing packaging approach if one exists.

Document Hugging Face access or licensing steps if required.

No secrets or access tokens should be committed.

### Large artifacts

Exclude from Git:

- Raw datasets.
- Model caches and downloaded weights.
- Generated embedding arrays.
- FAISS indexes.
- Training checkpoints.
- Logs and temporary artifacts.
- Downloaded images.

Keep configurations, source code, documentation, tests and small example inputs in Git.

---

## 12. Documentation for other coding agents

This is a major deliverable, not an afterthought.

Create or update the repository documentation so another coding agent can immediately understand how to operate the project.

### README.md

Keep it concise.

It should explain:

- What the project does.
- The research hypothesis.
- Which dataset it uses.
- Which models it supports.
- How to install.
- Where to place the dataset.
- The fastest way to run a smoke test.
- How to start a 2h, 5h or 24h experiment.
- Where to find results.

Link to the detailed documentation.

### docs/SETUP.md

Include exact commands for:

- Creating the Python environment.
- Installing dependencies.
- Installing a compatible CUDA-enabled PyTorch build.
- Verifying GPU availability.
- Downloading/accessing the required model.
- Running the smoke test.
- Troubleshooting common CUDA, VRAM and package errors.

### docs/DATA.md

Explain:

- Dataset source and expected columns.
- Dataset placement.
- Cleaning and duplicate handling.
- Label interpretation.
- Split generation and reuse.
- Data leakage protections.
- How to use a different supplier dataset for inference.

### docs/TRAINING.md

Explain:

- Frozen-head versus LoRA training.
- Why the chosen loss is used.
- All training configuration parameters.
- What each time-budget preset changes.
- How training time is estimated.
- How to run experiments.
- How to resume.
- How checkpoints are selected.
- How to use a larger GPU.
- How to reduce memory usage on an 8 GB GPU.

Provide tested copy-and-paste commands.

### docs/EVALUATION.md

Explain:

- How to evaluate a checkpoint.
- Difference between supervised scoring and kNN scoring.
- Which dataset partition is used.
- How the FAISS index is constructed.
- Why the original frozen embeddings cannot be reused after LoRA training.
- Metrics and their interpretation.
- How to compare with the existing frozen baseline.
- What the results can and cannot establish.

### docs/AGENT_HANDOFF.md

This document should be written specifically for a developer or coding agent encountering the repository for the first time.

It must contain:

1. A short project overview.
2. A concise repository map.
3. Where the dataset belongs.
4. Exact setup commands.
5. A one-command smoke test.
6. The exact command to launch a two-hour experiment.
7. Commands for the longer presets.
8. How to resume an interrupted experiment.
9. How to evaluate a checkpoint.
10. Where checkpoints, results and reports are saved.
11. How to score a CSV of new supplier products.
12. Known limitations and common errors.
13. How to verify that training actually used the GPU.
14. Which files are generated and should not be committed.

If the repository already has an `AGENTS.md` file, update it only where appropriate and preserve existing instructions.

The goal is that someone can clone the repository, provide the dataset, and run a complete experiment without needing information from this conversation.

---

## 13. Required tests

Add automated tests for the new functionality.

At minimum:

1. Verify LoRA adapters attach correctly.
2. Verify the frozen base model parameters are not accidentally trainable.
3. Verify gradient flow to LoRA parameters and the classifier.
4. Verify that a training step reduces loss on a tiny learnable synthetic dataset.
5. Verify class-weighted BCE works correctly.
6. Verify no validation or test labels are used for training.
7. Verify existing split manifests are reused.
8. Verify checkpoints can be saved and reloaded.
9. Verify resumed training restores the relevant optimizer/scheduler state.
10. Verify fine-tuned embeddings differ from frozen embeddings after nontrivial adaptation.
11. Verify fine-tuned query/reference embedding consistency.
12. Verify old embedding caches cannot silently be reused with a new adapter.
13. Verify retrieval excludes the query's own product family where necessary.
14. Verify the evaluation metrics on synthetic examples.
15. Verify the prediction CLI works with an unseen product CSV.
16. Verify all time-budget configurations parse correctly.
17. Verify smoke training works with a small GPU-compatible batch.

The smoke test should exercise the actual model-loading and fine-tuning pipeline where feasible, not only mocked components.

Do not create hundreds of unrelated tests. Focus on correctness-critical paths.

---

## 14. Execution requirements

After completing the implementation:

### Step 1: Verify environment

Run the hardware preflight.

Report whether a supported CUDA GPU is available.

### Step 2: Verify data

Locate and inspect the existing Amazon dataset.

Reuse the current data preparation artifacts where valid.

### Step 3: Run tests

Run unit tests and repository quality checks.

Fix failures caused by the implementation.

### Step 4: Run GPU smoke training

Execute the complete smoke workflow:

- Load the base model.
- Attach LoRA.
- Train.
- Save checkpoint.
- Reload checkpoint.
- Re-embed products.
- Run evaluation.

Record peak VRAM usage.

### Step 5: Run the first real experiment

If a compatible GPU and dataset are accessible in your environment, launch the **2-hour LoRA fine-tuning preset** and complete its evaluation.

Do not stop after proving the code imports.

If the existing repository already contains a useful frozen-model baseline, reuse its valid artifacts.

Otherwise, reproduce the necessary baseline on the same evaluation population.

If no GPU is available in your current execution environment, do not pretend that GPU training ran. Complete CPU-compatible tests and provide the exact verified startup instructions for the RTX 4060 machine.

### Step 6: Generate results

Produce a new experiment report comparing the frozen and fine-tuned approaches.

### Step 7: Verify handoff

Review the documentation as though you are another developer on a new computer.

Check that every required path, artifact, dependency and command is explained.

---

## 15. Required results report

For each real experiment, generate `REPORT.md` in its run directory.

It should include:

### Experiment identity

- Timestamp and run ID.
- Git commit hash.
- Model and revision.
- Dataset identity.
- Train/validation/test split ID.
- Configuration file.
- GPU name and VRAM.
- Software versions.
- Random seed.

### Training

- Training method.
- LoRA rank/alpha/target modules.
- Number and percentage of trainable parameters.
- Loss function and class weighting.
- Number of training examples.
- Number of positive examples seen.
- Steps and epochs completed.
- Effective batch size.
- Learning-rate schedule.
- Best checkpoint.
- Peak GPU memory usage.
- Actual training duration.
- Actual end-to-end experiment duration.

### Evaluation comparison

Report results such as:

| Method | AP | Precision@500 | Lift@500 | NDCG@500 |
|---|---|---|---|---|
| Category baseline | | | | |
| Frozen EmbeddingGemma kNN | | | | |
| Frozen positive-only kNN | | | | |
| Frozen + linear classifier | | | | |
| LoRA kNN | | | | |
| LoRA positive-only kNN | | | | |
| LoRA classification head | | | | |

Include only evaluated configurations.

Clearly identify which results are from validation and which are from the final test.

Report the evaluated population size, positive prevalence, and reference-index size.

### Interpretation

Explicitly answer:

1. Does LoRA improve bestseller-status prediction?
2. Does LoRA improve nearest-neighbor retrieval?
3. Does LoRA outperform a simple linear classifier?
4. Are improvements significant relative to the category baseline?
5. Is the improvement large enough to justify the extra training and inference costs?
6. Does performance vary across product categories?
7. Are there signs of overfitting?
8. What should we try next: more training, a different loss, more examples, multimodal information, or stopping fine-tuning?

Do not manufacture numerical results or claim that unexecuted experiments succeeded.

---

## 16. Completion criteria

The task is complete only when:

- [ ] Existing repository architecture has been reviewed and preserved where possible.
- [ ] GPU preflight works.
- [ ] Frozen-encoder linear classification training works.
- [ ] EmbeddingGemma 2 LoRA training works on the target hardware or a compatible GPU.
- [ ] BF16/FP32 precision is handled safely.
- [ ] Class imbalance is handled appropriately.
- [ ] Existing train/validation/test splits are reused.
- [ ] Checkpoints can be saved, loaded and resumed.
- [ ] Fine-tuned embeddings can be regenerated.
- [ ] Original FAISS retrieval works with adapted embeddings.
- [ ] The supervised head can rank products.
- [ ] Baselines and fine-tuned models can be compared fairly.
- [ ] `smoke`, `2h`, `5h` and `24h` presets are implemented.
- [ ] Runtime limits include evaluation time.
- [ ] Exact runnable CLI commands are documented.
- [ ] Dataset and artifact locations are documented.
- [ ] A new developer/coding agent can follow the repository handoff.
- [ ] All important automated tests pass.
- [ ] A real end-to-end experiment has been run wherever compatible hardware is available.
- [ ] Completed experiments have actual metrics and reports.

## Final instruction

**Prioritize getting a working RTX 4060 LoRA fine-tuning and evaluation workflow running as soon as possible.**

Do not spend excessive time refactoring unrelated code, implementing exotic contrastive losses, adding dashboards, or downloading product images.

Implement the minimum robust fine-tuning system first, validate it end-to-end, and then improve documentation and experiment configurability.

I want the repository to become a reproducible research project that another coding agent can operate without additional context.

After implementation, report:

1. What changed in the repository.
2. Which tests and smoke runs passed.
3. Whether full training was executed.
4. Actual experiment results, if available.
5. Exact commands to start 2h, 5h and 24h experiments.
6. Any remaining limitations or blockers.

Do not stop at implementation if training and evaluation can be executed in the available environment.