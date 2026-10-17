"""Validation-locked candidate selection and held-out ranking evaluation."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from .embeddings import _validate_cached_vectors, fingerprint_parquet
from .io_utils import atomic_write_json, ensure_directory, hash_file
from .metrics import category_metrics, compute_metrics, deterministic_order, family_bootstrap_differences
from .modeling import EmbeddingCandidateEngine, LexicalCandidateEngine, _candidate_id


METRIC_KS = (100, 500, 1000)
SCORING_VERSION = "validation-lock-v2"


def _metadata(parquet_path: Path) -> dict[str, np.ndarray]:
    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path, columns=["asin", "title", "category_id", "family_id", "split"])
    return {name: np.asarray(table[name].to_pylist(), dtype=str) for name in table.column_names}


def _labels_for_split(
    parquet_path: Path, expected_ids: np.ndarray, split: str, *, label_source_path: Path | None = None,
) -> np.ndarray:
    """Read labels only for the requested IDs; test callers run after the validation lock."""
    import pyarrow.dataset as ds

    source_path = Path(label_source_path or parquet_path)
    dataset = ds.dataset(str(source_path), format="parquet")
    requested = np.asarray(expected_ids, dtype=str)
    if len(np.unique(requested)) != len(requested):
        raise ValueError(f"Expected product IDs for split {split!r} are not unique.")
    row_filter = (ds.field("split") == split) & ds.field("asin").isin(requested.tolist())
    table = dataset.to_table(columns=["asin", "label"], filter=row_filter)
    ids = np.asarray(table["asin"].to_pylist(), dtype=str)
    raw_labels = table["label"].to_pylist()
    label_by_id = dict(zip(ids.tolist(), raw_labels))
    missing = [identifier for identifier in requested if identifier not in label_by_id]
    if missing:
        raise RuntimeError(f"Missing {split!r} labels for expected product IDs: {missing[:3]}.")
    aligned = [label_by_id[identifier] for identifier in requested]
    if any(label is None for label in aligned) or not np.isin(aligned, (0, 1)).all():
        raise ValueError(f"Split {split!r} contains a non-binary label.")
    return np.asarray(aligned, dtype=np.int8)


def _embedding_cache_path(config: dict[str, Any], subset_path: Path, model_spec: dict[str, Any]) -> tuple[Path, str]:
    fingerprint, row_count = fingerprint_parquet(subset_path, model_spec)
    matrix = Path(config["models"]["cache_dir"]) / "embeddings" / f"{model_spec['name']}-{fingerprint[:20]}.npy"
    if not matrix.is_file():
        raise FileNotFoundError(f"Embedding cache is missing for {model_spec['name']}; run `python run.py embed` first: {matrix}")
    metadata_path = matrix.with_suffix(".json")
    if not metadata_path.is_file():
        raise ValueError(f"Embedding cache metadata is missing for {model_spec['name']}: {metadata_path}")
    with metadata_path.open("r", encoding="utf-8") as handle:
        cache_metadata = json.load(handle)
    batch_size = int(cache_metadata.get("batch_size", 0))
    expected_batches = int(np.ceil(row_count / batch_size)) if batch_size > 0 else -1
    if (
        cache_metadata.get("fingerprint") != fingerprint
        or int(cache_metadata.get("row_count", -1)) != row_count
        or int(cache_metadata.get("dimension", -1)) != int(model_spec["dimension"])
        or int(cache_metadata.get("completed_batches", -1)) != expected_batches
    ):
        raise ValueError(f"Embedding cache metadata is incomplete or incompatible for {model_spec['name']}: {metadata_path}")
    if model_spec.get("adapter_path"):
        from .training import adapter_sha256

        if cache_metadata.get("adapter_sha256") != adapter_sha256(model_spec["adapter_path"]):
            raise ValueError(f"Embedding cache adapter identity does not match {model_spec['name']}.")
    cached = np.load(matrix, mmap_mode="r")
    if cached.shape != (row_count, int(model_spec["dimension"])) or cached.dtype != np.float32:
        raise ValueError(f"Embedding matrix has unexpected shape/dtype: {cached.shape} {cached.dtype}.")
    _validate_cached_vectors(cached, row_count, int(model_spec["dimension"]))
    return matrix, fingerprint


def _baseline_candidates(
    categories: np.ndarray,
    global_prior: float,
    category_priors: dict[str, float],
    strength: float = 20.0,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
    n = len(categories)
    candidates: dict[str, np.ndarray] = {}
    specs: dict[str, dict[str, Any]] = {}
    rows = (
        ("global_prevalence", {}, np.full(n, global_prior, dtype=np.float64)),
        (
            "category_smoothed_prior",
            {"strength": float(strength)},
            np.asarray([category_priors.get(category, global_prior) for category in categories], dtype=np.float64),
        ),
    )
    for family, params, scores in rows:
        candidate_id = _candidate_id("baseline", family, params)
        candidates[candidate_id] = scores
        specs[candidate_id] = {"candidate_id": candidate_id, "model": "baseline", "family": family, "params": params}
    return candidates, specs


def _build_engines(
    config: dict[str, Any],
    metadata: dict[str, np.ndarray],
    train_rows: np.ndarray,
    train_labels: np.ndarray,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, str], dict[str, float]]:
    output_root = Path(config["output"]["root"])
    subset_path = Path(config.get("prepared_data_root", output_root)) / "subset.parquet"
    evaluation_config = config["evaluation"]
    seed = int(config["experiment"]["seed"])
    train_categories = metadata["category_id"][train_rows]
    train_titles = metadata["title"][train_rows]
    train_ids = metadata["asin"][train_rows]
    train_families = metadata["family_id"][train_rows]
    engines: dict[str, Any] = {}
    vectors_by_model: dict[str, np.ndarray] = {}
    fingerprints: dict[str, str] = {}
    timing: dict[str, float] = {}

    for model_spec in config["models"]["models"]:
        matrix_path, fingerprint = _embedding_cache_path(config, subset_path, model_spec)
        vectors = np.load(matrix_path, mmap_mode="r")
        vectors_by_model[model_spec["name"]] = vectors
        fingerprints[model_spec["name"]] = fingerprint
        started = time.perf_counter()
        engine = EmbeddingCandidateEngine(
            model_spec["name"], vectors[train_rows], train_labels, train_categories,
            train_families, train_ids, train_titles, evaluation_config, seed,
        )
        engines[model_spec["name"]] = engine
        head_config = evaluation_config.get("supervised_heads", {}).get(model_spec["name"])
        if head_config:
            from safetensors.numpy import load_file

            head_path = Path(head_config["path"])
            if not head_path.is_file():
                raise FileNotFoundError(f"Configured supervised-head checkpoint is missing: {head_path}")
            head_state = load_file(str(head_path))
            engine.add_supervised_head(
                str(head_config.get("family", "supervised_head")), head_state["weight"], head_state["bias"],
            )
        timing[model_spec["name"]] = time.perf_counter() - started
        print(f"[evaluate] fitted {model_spec['name']} training references in {timing[model_spec['name']]:.1f}s", flush=True)

    started = time.perf_counter()
    lexical = LexicalCandidateEngine(train_labels, train_categories, train_titles, train_ids, evaluation_config, seed)
    engines["tfidf"] = lexical
    timing["tfidf"] = time.perf_counter() - started
    print(f"[evaluate] fitted TF-IDF baseline in {timing['tfidf']:.1f}s", flush=True)
    return engines, vectors_by_model, fingerprints, timing


def _predict_candidates(
    engines: dict[str, Any],
    vectors_by_model: dict[str, np.ndarray],
    metadata: dict[str, np.ndarray],
    rows: np.ndarray,
    train_labels: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
    scores: dict[str, np.ndarray] = {}
    specs: dict[str, dict[str, Any]] = {}
    categories = metadata["category_id"][rows]
    titles = metadata["title"][rows]
    ids = metadata["asin"][rows]
    for model_name, engine in engines.items():
        if model_name == "tfidf":
            model_scores, model_specs = engine.predict_candidates(titles, categories, ids)
        else:
            model_scores, model_specs = engine.predict_candidates(vectors_by_model[model_name][rows], categories)
        overlap = set(scores).intersection(model_scores)
        if overlap:
            raise RuntimeError(f"Candidate IDs collided across models: {sorted(overlap)[:3]}")
        scores.update(model_scores)
        specs.update(model_specs)
    reference_engine = next(iter(engines.values()))
    global_prior = float(np.mean(train_labels)) if len(train_labels) else 0.0
    category_priors: dict[str, float] = {}
    strength = float(reference_engine.evaluation_config["category_prior_strength"] if hasattr(reference_engine, "evaluation_config") else reference_engine.config["category_prior_strength"])
    for category in np.unique(reference_engine.categories):
        # The training category counts come from each engine's aligned train data.
        train_mask = reference_engine.categories == category
        if train_mask.any():
            category_priors[str(category)] = float(
                (train_labels[train_mask].sum() + strength * global_prior) / (int(train_mask.sum()) + strength)
            )
    baseline_scores, baseline_specs = _baseline_candidates(categories, global_prior, category_priors, strength)
    scores.update(baseline_scores)
    specs.update(baseline_specs)
    return scores, specs


def _score_rows(
    identifiers: np.ndarray,
    labels: np.ndarray,
    scores: dict[str, np.ndarray],
    specs: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for candidate_id in sorted(scores):
        spec = specs[candidate_id]
        metric_values = compute_metrics(
            identifiers, labels, scores[candidate_id],
            classifier=bool(spec.get("classifier", False) or spec["family"] == "logistic"), ks=METRIC_KS,
        )
        result.append({**spec, "metrics": metric_values})
    return result


def _candidate_sort_key(record: dict[str, Any]) -> tuple[float, str]:
    ap = record["metrics"].get("average_precision")
    return (-(float(ap) if ap is not None else -1.0), str(record["candidate_id"]))


def _select_candidates(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for record in records:
        key = (str(record["model"]), str(record["family"]))
        grouped.setdefault(key, []).append(record)
    selected = [sorted(group, key=_candidate_sort_key)[0] for _, group in sorted(grouped.items())]
    selected.sort(key=lambda row: (row["model"], row["family"], row["candidate_id"]))
    winners = sorted(records, key=_candidate_sort_key)
    if not winners or winners[0]["metrics"].get("average_precision") is None:
        raise ValueError("Validation split has no positive examples; AP-based candidate selection is undefined.")
    return selected, winners[0]


def _bootstrap_candidates(records: list[dict[str, Any]], winner: dict[str, Any]) -> list[dict[str, Any]]:
    """Choose at most three bootstrap candidates on validation AP alone."""
    semantic_families = {
        "category_aware": {"positive_category_restricted", "positive_category_standardized"},
        "embedding_knn": {"neighbor_prevalence", "neighbor_softmax", "neighbor_weighted_prior_smoothed"},
        "positive_only": {"positive_only"},
    }
    chosen = [winner]
    seen = {winner["candidate_id"]}
    winner_bucket = next((name for name, families in semantic_families.items() if winner["family"] in families and winner["model"] not in {"baseline", "tfidf"}), None)
    for bucket_name, families in semantic_families.items():
        if len(chosen) >= 3:
            break
        if bucket_name == winner_bucket:
            continue
        group = [row for row in records if row["model"] not in {"baseline", "tfidf"} and row["family"] in families]
        if not group:
            continue
        best = min(group, key=_candidate_sort_key)
        if best["candidate_id"] not in seen:
            chosen.append(best)
            seen.add(best["candidate_id"])
    return chosen


def _code_fingerprints() -> dict[str, str]:
    digest_files = ("evaluation.py", "modeling.py", "metrics.py", "retrieval.py")
    source_root = Path(__file__).resolve().parent
    return {name: hash_file(source_root / name) for name in digest_files}


def _save_train_references(
    output_root: Path,
    metadata: dict[str, np.ndarray],
    train_rows: np.ndarray,
    train_labels: np.ndarray,
    models_to_save: set[str],
    vectors_by_model: dict[str, np.ndarray],
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    reference_root = ensure_directory(output_root / "selection" / "train_references")
    rows = {
        "asin": metadata["asin"][train_rows],
        "title": metadata["title"][train_rows],
        "category_id": metadata["category_id"][train_rows],
        "family_id": metadata["family_id"][train_rows],
        "label": train_labels.astype(np.int8),
    }
    table = pa.table(rows)
    pq.write_table(table, reference_root / "train_products.parquet", compression="zstd")
    for model_name in sorted(models_to_save):
        if model_name in vectors_by_model:
            np.save(reference_root / f"{model_name}_vectors.npy", np.asarray(vectors_by_model[model_name][train_rows], dtype=np.float32))


def _write_scores(path: Path, metadata: dict[str, np.ndarray], rows: np.ndarray, scores: dict[str, np.ndarray], candidate_ids: list[str]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    columns: dict[str, Any] = {
        "asin": metadata["asin"][rows],
        "title": metadata["title"][rows],
        "category_id": metadata["category_id"][rows],
        "family_id": metadata["family_id"][rows],
        "split": metadata["split"][rows],
    }
    mapping: dict[str, str] = {}
    for index, candidate_id in enumerate(candidate_ids):
        column_name = f"score_{index:04d}"
        columns[column_name] = scores[candidate_id].astype(np.float32)
        mapping[column_name] = candidate_id
    pq.write_table(pa.table(columns), path, compression="zstd")
    atomic_write_json(path.with_suffix(".columns.json"), mapping)


def _selected_specs(lock: dict[str, Any]) -> list[dict[str, Any]]:
    records = list(lock["selected_by_model_family"])
    winner_id = lock["global_winner"]["candidate_id"]
    if all(row["candidate_id"] != winner_id for row in records):
        records.append(lock["global_winner"])
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for row in records:
        candidate_id = row["candidate_id"]
        if candidate_id not in seen:
            unique.append(row)
            seen.add(candidate_id)
    return unique


def _nearest_positive_evidence(
    model_name: str,
    engine: Any,
    query_rows: np.ndarray,
    query_vectors: np.ndarray | None,
    query_titles: np.ndarray,
    train_ids: np.ndarray,
    train_titles: np.ndarray,
    train_labels: np.ndarray,
    top_n: int = 3,
) -> list[list[dict[str, Any]]]:
    positive_rows = np.flatnonzero(train_labels == 1)
    if not len(positive_rows):
        return [[] for _ in query_rows]
    if model_name == "tfidf":
        query_matrix = engine.vectorizer.transform(query_titles[query_rows])
        positive_matrix = engine.reference_matrix[positive_rows]
        dense = (query_matrix @ positive_matrix.T).toarray().astype(np.float32, copy=False)
        result: list[list[dict[str, Any]]] = []
        for row in dense:
            chosen = np.argsort(-row, kind="stable")[: min(top_n, len(row))]
            result.append([
                {"asin": str(train_ids[positive_rows[index]]), "title": str(train_titles[positive_rows[index]]), "similarity": float(row[index])}
                for index in chosen
            ])
        return result
    if query_vectors is None or getattr(engine, "positive_search", None) is None:
        return [[] for _ in query_rows]
    similarities, references = engine.positive_search.search(query_vectors[query_rows], top_n)
    result = []
    for row_scores, row_refs in zip(similarities, references):
        evidence = []
        for score, reference_index in zip(row_scores, row_refs):
            if reference_index < 0:
                continue
            train_row = int(engine.positive_rows[int(reference_index)])
            evidence.append({"asin": str(train_ids[train_row]), "title": str(train_titles[train_row]), "similarity": float(score)})
        result.append(evidence)
    return result


def _save_diagnostics(
    output_root: Path,
    winner: dict[str, Any],
    winner_scores: np.ndarray,
    labels: np.ndarray,
    ids: np.ndarray,
    categories: np.ndarray,
    families: np.ndarray,
    titles: np.ndarray,
    evidence: list[list[dict[str, Any]]],
) -> None:
    import csv
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = deterministic_order(ids, winner_scores)
    top500 = order[: min(500, len(order))]
    with (output_root / "top500_demo.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ["rank", "asin", "title", "category_id", "score", "label", "family_id", "nearest_bestseller_evidence"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for rank, index in enumerate(top500, start=1):
            writer.writerow({
                "rank": rank, "asin": ids[index], "title": titles[index], "category_id": categories[index],
                "score": float(winner_scores[index]), "label": int(labels[index]), "family_id": families[index],
                "nearest_bestseller_evidence": json.dumps(evidence[index], ensure_ascii=False),
            })

    success = [int(index) for index in top500 if labels[index] == 1][:25]
    false_positive = [int(index) for index in top500 if labels[index] == 0][:25]
    false_negative = [int(index) for index in order[::-1] if labels[index] == 1][:25]
    with (output_root / "neighbor_evidence.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ["case", "rank", "asin", "title", "category_id", "score", "nearest_bestseller_evidence"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for case, indices in (("retrieved_bestseller", success), ("false_positive", false_positive), ("missed_bestseller", false_negative)):
            for index in indices:
                rank = int(np.flatnonzero(order == index)[0]) + 1
                writer.writerow({"case": case, "rank": rank, "asin": ids[index], "title": titles[index], "category_id": categories[index], "score": float(winner_scores[index]), "nearest_bestseller_evidence": json.dumps(evidence[index], ensure_ascii=False)})

    prevalence = float(labels.mean()) if len(labels) else 0.0
    ks = np.asarray([min(k, len(labels)) for k in (10, 25, 50, 100, 250, 500, 1000, 2000)], dtype=int)
    ks = np.unique(ks[ks > 0])
    precision = np.asarray([labels[order[:k]].mean() for k in ks], dtype=np.float64)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ks, precision, marker="o", label="precision")
    ax.axhline(prevalence, linestyle="--", color="gray", label="test prevalence")
    ax.set(xlabel="Top-ranked supplier products", ylabel="Precision", title="Held-out precision at k")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_root / "precision_lift_curve.png", dpi=160)
    plt.close(fig)

    group_counts = {category: int(np.sum(categories == category)) for category in np.unique(categories)}
    largest = sorted(group_counts, key=lambda category: (-group_counts[category], category))[:12]
    samples = [winner_scores[categories == category] for category in largest if np.any(categories == category)]
    names = [category for category in largest if np.any(categories == category)]
    fig, ax = plt.subplots(figsize=(max(8, len(names) * 0.6), 4.5))
    if samples:
        ax.boxplot(samples, showfliers=False)
        ax.set_xticks(np.arange(1, len(names) + 1), names, rotation=60, ha="right")
    ax.set(ylabel="Winner score", title="Held-out score distributions by largest categories")
    fig.tight_layout()
    fig.savefig(output_root / "score_category_distributions.png", dpi=160)
    plt.close(fig)


def _save_model_comparison(output_root: Path, selected: list[dict[str, Any]], test_metrics: dict[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = sorted(
        selected,
        key=lambda row: (
            -(float(row["metrics"].get("average_precision") or 0.0)),
            row["model"], row["family"], row["candidate_id"],
        ),
    )[:20]
    labels = [f"{row['model']} / {row['family']}" for row in rows]
    validation_ap = [float(row["metrics"].get("average_precision") or 0.0) for row in rows]
    test_ap = [float(test_metrics[row["candidate_id"]]["metrics"].get("average_precision") or 0.0) for row in rows]
    positions = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(10, max(5, len(rows) * 0.3)))
    ax.barh(positions + 0.18, validation_ap, height=0.35, label="validation AP")
    ax.barh(positions - 0.18, test_ap, height=0.35, label="test AP")
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Average precision")
    ax.set_title("Validation-selected method families")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_root / "model_comparison.png", dpi=160)
    plt.close(fig)


def _business_analysis(output_root: Path, test_ids: np.ndarray, test_categories: np.ndarray, test_scores: np.ndarray, purchases_path: Path, seed: int) -> dict[str, Any]:
    import pyarrow.parquet as pq
    from scipy.stats import spearmanr

    purchase_table = pq.read_table(purchases_path)
    purchase_map = dict(zip(purchase_table["asin"].to_pylist(), purchase_table["bought_in_last_month"].to_pylist()))
    values = np.asarray([purchase_map.get(identifier) for identifier in test_ids], dtype=object)
    valid = np.asarray([value is not None for value in values], dtype=bool)
    numeric = np.asarray([float(value) if value is not None else np.nan for value in values], dtype=np.float64)
    order = deterministic_order(test_ids, test_scores)
    top = order[: min(500, len(order))]
    generator = np.random.default_rng(seed)
    random_rows = generator.choice(len(test_ids), size=min(len(top), len(test_ids)), replace=False) if len(test_ids) else np.empty(0, dtype=int)
    category_matched: list[int] = []
    for category in np.unique(test_categories[top]):
        requested = int(np.sum(test_categories[top] == category))
        pool = np.flatnonzero(test_categories == category)
        chosen = generator.choice(pool, size=min(requested, len(pool)), replace=False)
        category_matched.extend(chosen.tolist())

    def summarize(indices: np.ndarray | list[int]) -> dict[str, Any]:
        selected = np.asarray(indices, dtype=np.int64)
        observed = selected[valid[selected]]
        nonzero = observed[numeric[observed] > 0]
        return {
            "rows": len(selected),
            "purchase_missing_rows": int(np.sum(~valid[selected])),
            "zero_ambiguous_rows": int(np.sum(valid[selected] & (numeric[selected] == 0))),
            "nonzero_observed_rows": len(nonzero),
            "observed_nonzero_purchase_sum": float(np.sum(numeric[nonzero])) if len(nonzero) else 0.0,
            "observed_nonzero_purchase_median": float(np.median(numeric[nonzero])) if len(nonzero) else None,
        }

    positive_observed = np.flatnonzero(valid & (numeric > 0))
    correlation = None
    if len(positive_observed) >= 2:
        correlation = float(spearmanr(test_scores[positive_observed], numeric[positive_observed]).statistic)
    result = {
        "descriptive_only_after_selection_lock": True,
        "zero_purchase_values_are_ambiguous": True,
        "winner_top500": summarize(top),
        "uniform_random_test_products": summarize(random_rows),
        "category_matched_test_products": summarize(category_matched),
        "spearman_score_vs_nonzero_observed_volume": correlation,
    }
    atomic_write_json(output_root / "business_analysis.json", result)
    return result


def evaluate(
    config: dict[str, Any], *, run_business: bool = False,
    deadline_monotonic: float | None = None,
) -> dict[str, Any]:
    output_root = ensure_directory(config["output"]["root"])
    completed_outputs = ["test_metrics.json", "test_scores.parquet", "top500_demo.csv", "evaluation_summary.json"]
    if any((output_root / name).exists() for name in completed_outputs):
        raise FileExistsError(f"Evaluation outputs already exist in {output_root}; choose a fresh output root rather than re-evaluating over them.")
    prepared_root = Path(config.get("prepared_data_root", output_root))
    subset_path = prepared_root / "subset.parquet"
    if not subset_path.is_file():
        raise FileNotFoundError(f"Prepared subset is missing: {subset_path}; run `python run.py prepare` first.")
    started = time.perf_counter()
    metadata = _metadata(subset_path)
    splits = metadata["split"]
    train_rows = np.flatnonzero(splits == "train")
    validation_rows = np.flatnonzero(splits == "validation")
    test_rows = np.flatnonzero(splits == "test")
    if not len(train_rows) or not len(validation_rows) or not len(test_rows):
        raise ValueError("Prepared subset must contain train, validation, and test rows.")
    train_ids = metadata["asin"][train_rows]
    validation_ids = metadata["asin"][validation_rows]
    train_labels = _labels_for_split(subset_path, train_ids, "train")
    validation_labels = _labels_for_split(subset_path, validation_ids, "validation")
    engines, vectors_by_model, model_fingerprints, fit_times = _build_engines(config, metadata, train_rows, train_labels)

    validation_scores, validation_specs = _predict_candidates(engines, vectors_by_model, metadata, validation_rows, train_labels)
    validation_records = _score_rows(validation_ids, validation_labels, validation_scores, validation_specs)
    validation_records.sort(key=_candidate_sort_key)
    atomic_write_json(output_root / "validation_candidates.json", {
        "selection_split": "validation",
        "test_labels_loaded": False,
        "candidate_count": len(validation_records),
        "candidates": validation_records,
    })
    candidate_order = [row["candidate_id"] for row in validation_records]
    validation_matrix_path = output_root / "validation_scores.npy"
    np.save(validation_matrix_path, np.stack([validation_scores[candidate_id] for candidate_id in candidate_order]).astype(np.float32))
    atomic_write_json(output_root / "validation_scores.columns.json", {str(index): candidate_id for index, candidate_id in enumerate(candidate_order)})

    selected, global_winner = _select_candidates(validation_records)
    configured_model_names = [str(model_spec["name"]) for model_spec in config["models"]["models"]]
    evidence_model = str(global_winner["model"]) if global_winner["model"] in configured_model_names else configured_model_names[0]
    fingerprint_payload = {
        "subset_sha256": hash_file(subset_path),
        "model_fingerprints": model_fingerprints,
        "candidate_ids": sorted(validation_scores),
        "evaluation_config": config["evaluation"],
        "seed": int(config["experiment"]["seed"]),
        "scoring_version": SCORING_VERSION,
        "code_fingerprints": _code_fingerprints(),
    }
    run_fingerprint = hashlib.sha256(json.dumps(fingerprint_payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    lock_path = output_root / "selection_lock.json"
    if lock_path.exists():
        with lock_path.open("r", encoding="utf-8") as handle:
            lock = json.load(handle)
        if lock.get("run_fingerprint") != run_fingerprint:
            raise ValueError("Existing selection lock belongs to a different prepared subset/model set; use a new output root.")
        known_candidates = set(validation_scores)
        if lock["global_winner"]["candidate_id"] not in known_candidates or any(row["candidate_id"] not in known_candidates for row in lock["selected_by_model_family"]):
            raise ValueError("Existing selection lock references candidates absent from the current validation run.")
    else:
        lock = {
            "schema_version": 1,
            "run_fingerprint": run_fingerprint,
            "selection_metric": "validation average precision",
            "selection_split": "validation",
            "test_labels_accessed": False,
            "scoring_version": SCORING_VERSION,
            "code_fingerprints": fingerprint_payload["code_fingerprints"],
            "selected_by_model_family": selected,
            "global_winner": global_winner,
            "bootstrap_comparison_candidates": _bootstrap_candidates(validation_records, global_winner),
            "evidence_model": evidence_model,
        }
        atomic_write_json(lock_path, lock)
        print(f"[evaluate] selection lock written: {lock_path}", flush=True)

    # The locked candidate set is frozen before test predictions and test labels are accessed.
    if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
        return {
            "status": "budget_exhausted_after_selection",
            "selection_lock": str(lock_path),
            "test_labels_loaded": False,
            "total_evaluation_seconds": time.perf_counter() - started,
        }
    selected_rows = _selected_specs(lock)
    test_predictions, test_specs = _predict_candidates(engines, vectors_by_model, metadata, test_rows, train_labels)
    selected_ids = [record["candidate_id"] for record in selected_rows]
    missing_predictions = [candidate_id for candidate_id in selected_ids if candidate_id not in test_predictions]
    if missing_predictions:
        raise RuntimeError(f"Locked candidates cannot be regenerated: {missing_predictions[:3]}")
    _write_scores(output_root / "test_scores.parquet", metadata, test_rows, test_predictions, selected_ids)

    # Test labels are deliberately loaded only after the immutable validation lock exists.
    test_ids = metadata["asin"][test_rows]
    label_source = config.get("test_label_source_path")
    test_labels = _labels_for_split(
        subset_path, test_ids, "test",
        label_source_path=Path(label_source) if label_source else None,
    )
    test_categories = metadata["category_id"][test_rows]
    test_families = metadata["family_id"][test_rows]
    test_titles = metadata["title"][test_rows]
    test_metrics: dict[str, Any] = {}
    category_reports: dict[str, Any] = {}
    for record in selected_rows:
        candidate_id = record["candidate_id"]
        score_values = test_predictions[candidate_id]
        metrics = compute_metrics(
            test_ids, test_labels, score_values,
            classifier=bool(record.get("classifier", False) or record["family"] == "logistic"), ks=METRIC_KS,
        )
        per_category, macro_ap = category_metrics(test_ids, test_labels, score_values, test_categories, k=500)
        test_metrics[candidate_id] = {**record, "metrics": metrics, "macro_category_average_precision": macro_ap}
        category_reports[candidate_id] = per_category
    atomic_write_json(output_root / "test_metrics.json", {
        "selection_lock": str(lock_path),
        "selected_candidate_count": len(test_metrics),
        "metrics": test_metrics,
        "test_labels_loaded_after_lock": True,
    })
    atomic_write_json(output_root / "test_category_metrics.json", category_reports)
    _save_model_comparison(output_root, lock["selected_by_model_family"], test_metrics)

    winner = lock["global_winner"]
    winner_id = winner["candidate_id"]
    winner_scores = test_predictions[winner_id]
    winner_model = str(winner["model"])
    evidence_model = str(lock.get("evidence_model", winner_model if winner_model in engines else configured_model_names[0]))
    engine = engines.get(winner_model) if winner_model in engines else engines[evidence_model]
    train_categories = metadata["category_id"][train_rows]
    train_titles = metadata["title"][train_rows]
    train_reference_ids = metadata["asin"][train_rows]
    train_reference_rows_labels = train_labels
    evidence_vectors = vectors_by_model.get(winner_model) if winner_model in vectors_by_model else vectors_by_model[evidence_model]
    evidence = _nearest_positive_evidence(
        winner_model if winner_model in engines else evidence_model, engine, test_rows, evidence_vectors, metadata["title"],
        train_reference_ids, train_titles, train_reference_rows_labels,
    )
    evidence_by_row: list[list[dict[str, Any]]] = [[] for _ in range(len(test_rows))]
    for row_number, value in enumerate(evidence):
        evidence_by_row[row_number] = value
    _save_diagnostics(
        output_root, winner, winner_scores, test_labels, test_ids, test_categories,
        test_families, test_titles, evidence_by_row,
    )

    baseline_id = next((row["candidate_id"] for row in lock["selected_by_model_family"] if row["family"] == "category_smoothed_prior"), None)
    lexical_record = min((row for row in validation_records if row["model"] == "tfidf"), key=_candidate_sort_key, default=None)
    bootstraps = {}
    comparator_ids = {
        "category_smoothed_prior": baseline_id,
        "tfidf_validation_winner": lexical_record["candidate_id"] if lexical_record else None,
    }
    bootstrap_candidates = lock.get("bootstrap_comparison_candidates", [winner])
    for candidate in bootstrap_candidates:
        candidate_id = str(candidate["candidate_id"])
        if candidate_id not in test_predictions:
            continue
        for baseline_name, baseline_id_value in comparator_ids.items():
            if baseline_id_value and baseline_id_value != candidate_id:
                key = f"{candidate_id}_vs_{baseline_name}"
                bootstraps[key] = family_bootstrap_differences(
                    test_ids, test_labels, test_predictions[candidate_id], test_predictions[baseline_id_value], test_families,
                    replicates=int(config["evaluation"]["bootstrap_replicates"]),
                    seed=int(config["experiment"]["seed"]), ks=(500,),
                )
    atomic_write_json(output_root / "paired_family_bootstrap.json", bootstraps)

    robustness: dict[str, Any] = {}
    category_counts = {category: int(np.sum(test_categories == category)) for category in np.unique(test_categories)}
    top_categories = sorted(category_counts, key=lambda category: (-category_counts[category], category))[:2]
    remaining = np.asarray([category not in top_categories for category in test_categories], dtype=bool)
    if remaining.any():
        robustness = {
            "excluded_largest_categories": top_categories,
            "remaining_test_rows": int(remaining.sum()),
            "winner_metrics": compute_metrics(test_ids[remaining], test_labels[remaining], winner_scores[remaining], ks=METRIC_KS),
        }
    atomic_write_json(output_root / "leave_top_two_categories_out.json", robustness)

    positive_counts = {category: int(test_labels[test_categories == category].sum()) for category in np.unique(test_categories)}
    top_positive_categories = sorted(positive_counts, key=lambda category: (-positive_counts[category], category))[:2]
    remaining_positive_categories = np.asarray([category not in top_positive_categories for category in test_categories], dtype=bool)
    positive_robustness: dict[str, Any] = {"excluded_categories_by_test_positive_count": top_positive_categories}
    if remaining_positive_categories.any():
        descriptive_ids = [winner_id]
        if baseline_id and baseline_id != winner_id:
            descriptive_ids.append(baseline_id)
        if lexical_record and lexical_record["candidate_id"] not in descriptive_ids:
            descriptive_ids.append(lexical_record["candidate_id"])
        positive_robustness["remaining_test_rows"] = int(remaining_positive_categories.sum())
        positive_robustness["metrics"] = {
            candidate_id: compute_metrics(
                test_ids[remaining_positive_categories], test_labels[remaining_positive_categories],
                test_predictions[candidate_id][remaining_positive_categories], ks=METRIC_KS,
            )
            for candidate_id in descriptive_ids
        }
    atomic_write_json(output_root / "leave_top_positive_categories_out.json", positive_robustness)

    models_to_save = set(configured_model_names) if config["evaluation"].get("save_all_train_references") else {evidence_model}
    if winner_model in vectors_by_model:
        models_to_save.add(winner_model)
    _save_train_references(output_root, metadata, train_rows, train_labels, models_to_save, vectors_by_model)
    embedding_runs: dict[str, Any] = {}
    resource_estimates: dict[str, Any] = {}
    for model_spec in config["models"]["models"]:
        model_name = str(model_spec["name"])
        metadata_path = Path(config["models"]["cache_dir"]) / "embeddings" / f"{model_name}-{model_fingerprints[model_name][:20]}.json"
        if metadata_path.is_file():
            embedding_runs[model_name] = _read_metadata(metadata_path)
        dimension = int(model_spec["dimension"])
        vector_bytes = int(len(train_rows) * dimension * np.dtype(np.float32).itemsize)
        positive_count = int(train_labels.sum())
        # The engine retains its train matrix plus all-product, positive, negative,
        # and per-category positive FAISS reference vectors. HNSW graph bytes are additional.
        index_vector_bytes = int((3 * len(train_rows) + positive_count) * dimension * np.dtype(np.float32).itemsize)
        resource_estimates[model_name] = {
            "training_vector_matrix_bytes": vector_bytes,
            "estimated_reference_vector_bytes": index_vector_bytes,
            "reference_vector_estimate_excludes_hnsw_graph_and_python_overhead": True,
            "train_rows": len(train_rows),
            "dimension": dimension,
        }
    report = {
        "run_fingerprint": run_fingerprint,
        "subset_rows": len(metadata["asin"]),
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "test_rows": len(test_rows),
        "validation_positive_rows": int(validation_labels.sum()),
        "test_positive_rows": int(test_labels.sum()),
        "winner": winner,
        "winner_test_metrics": test_metrics[winner_id],
        "fit_seconds": fit_times,
        "embedding_runs": embedding_runs,
        "resource_estimates": resource_estimates,
        "total_evaluation_seconds": time.perf_counter() - started,
        "hnsw_stats": {name: engine.index_stats for name, engine in engines.items() if hasattr(engine, "index_stats")},
        "test_score_tie_fraction": compute_metrics(test_ids, test_labels, winner_scores, ks=METRIC_KS)["score_tie_fraction"],
        "limitations": [
            "Validation-selected AP estimates can be optimistic across many candidates.",
            "Tied scores are ordered by a stable SHA-256 product-ID hash; high tie fractions reduce ranking resolution.",
            "Category adjustment and positive-category fallback are training-only heuristics.",
        ],
    }
    atomic_write_json(output_root / "evaluation_summary.json", report)
    if run_business:
        purchases_path = prepared_root / "purchase_subset.parquet"
        if purchases_path.is_file():
            _business_analysis(output_root, test_ids, test_categories, winner_scores, purchases_path, int(config["experiment"]["seed"]))
        else:
            atomic_write_json(output_root / "business_analysis.json", {"status": "purchase data missing", "descriptive_only_after_selection_lock": True})
    return report


def _read_metadata(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return {"metadata_path": str(path), "status": "unreadable"}
