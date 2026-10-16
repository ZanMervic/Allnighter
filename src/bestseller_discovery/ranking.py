"""Apply the locked validation winner to a label-free supplier catalog."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .data import prepare_supplier_rows
from .embeddings import embed_parquet
from .modeling import EmbeddingCandidateEngine, LexicalCandidateEngine
from .metrics import deterministic_order


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _rank_baseline(
    winner: dict[str, Any],
    train_labels: np.ndarray,
    train_categories: np.ndarray,
    query_categories: np.ndarray,
) -> np.ndarray:
    global_prior = float(train_labels.mean()) if len(train_labels) else 0.0
    if winner["family"] == "global_prevalence":
        return np.full(len(query_categories), global_prior, dtype=np.float64)
    if winner["family"] == "category_smoothed_prior":
        strength = float(winner["params"].get("strength", 20))
        priors: dict[str, float] = {}
        for category in np.unique(train_categories):
            mask = train_categories == category
            priors[str(category)] = float((train_labels[mask].sum() + strength * global_prior) / (mask.sum() + strength))
        return np.asarray([priors.get(category, global_prior) for category in query_categories], dtype=np.float64)
    raise ValueError(f"Unsupported locked baseline family: {winner['family']}")


def _nearest_semantic(
    engine: EmbeddingCandidateEngine,
    query_vectors: np.ndarray,
    train_products: dict[str, np.ndarray],
    top_k: int,
) -> list[list[dict[str, Any]]]:
    if engine.positive_search is None or not engine.positive_rows.size:
        return [[] for _ in range(len(query_vectors))]
    similarities, refs = engine.positive_search.search(query_vectors, top_k)
    result: list[list[dict[str, Any]]] = []
    for score_row, ref_row in zip(similarities, refs):
        evidence = []
        for score, reference_index in zip(score_row, ref_row):
            if reference_index < 0:
                continue
            training_index = int(engine.positive_rows[int(reference_index)])
            evidence.append({
                "product_id": str(train_products["asin"][training_index]),
                "title": str(train_products["title"][training_index]),
                "similarity": float(score),
            })
        result.append(evidence)
    return result


def _nearest_lexical(
    engine: LexicalCandidateEngine,
    query_titles: np.ndarray,
    train_products: dict[str, np.ndarray],
    top_k: int,
) -> list[list[dict[str, Any]]]:
    positive_rows = np.flatnonzero(train_products["label"] == 1)
    if not len(positive_rows):
        return [[] for _ in query_titles]
    query_matrix = engine.vectorizer.transform(query_titles)
    positive_matrix = engine.reference_matrix[positive_rows]
    result: list[list[dict[str, Any]]] = []
    batch_size = max(1, int(engine.config["tfidf_batch_size"]))
    for start in range(0, len(query_titles), batch_size):
        dense = (query_matrix[start : start + batch_size] @ positive_matrix.T).toarray().astype(np.float32, copy=False)
        for row in dense:
            chosen = np.argsort(-row, kind="stable")[: min(top_k, len(row))]
            result.append([
                {
                    "product_id": str(train_products["asin"][positive_rows[index]]),
                    "title": str(train_products["title"][positive_rows[index]]),
                    "similarity": float(row[index]),
                }
                for index in chosen
            ])
    return result


def rank_supplier_csv(
    config: dict[str, Any], input_path: str | Path, output_path: str | Path,
    top_k: int | None = None, neighbors: int = 3,
) -> dict[str, Any]:
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    output_root = Path(config["output"]["root"])
    lock_path = output_root / "selection_lock.json"
    if not lock_path.is_file():
        raise FileNotFoundError(f"Selection lock is missing: {lock_path}; run `python run.py evaluate` first.")
    lock = _read_json(lock_path)
    winner = lock["global_winner"]
    model_specs = {str(spec["name"]): spec for spec in config["models"]["models"]}
    evidence_model = str(lock.get("evidence_model", winner["model"] if winner["model"] in model_specs else next(iter(model_specs))))
    train_path = output_root / "selection" / "train_references" / "train_products.parquet"
    if not train_path.is_file():
        raise FileNotFoundError(f"Saved training references are missing: {train_path}; rerun evaluation after locking selection.")
    train_table = pq.read_table(train_path)
    train_products = {name: np.asarray(train_table[name].to_pylist()) for name in train_table.column_names}
    train_products["label"] = np.asarray(train_products["label"], dtype=np.int8)
    train_categories = train_products["category_id"].astype(str)
    train_labels = train_products["label"]
    evaluation_config = config["evaluation"]
    seed = int(config["experiment"]["seed"])

    source_frame = pd.read_csv(input_path, dtype=str, keep_default_na=False)
    category_map_path = output_root / "prepare_audit.json"
    category_map = _read_json(category_map_path).get("category_map", {}) if category_map_path.is_file() else {}
    products = prepare_supplier_rows(source_frame, category_map)
    if not products:
        raise ValueError("Supplier input is empty.")
    recommendation_limit = int(top_k if top_k is not None else evaluation_config.get("rank_top_k", 500))
    if recommendation_limit < 0:
        raise ValueError("top_k must be zero or greater.")
    if neighbors < 1:
        raise ValueError("neighbors must be positive.")
    product_ids = np.asarray([row["product_id"] for row in products], dtype=str)
    titles = np.asarray([row["title"] for row in products], dtype=str)
    categories = np.asarray([row["category_id"] for row in products], dtype=str)

    # All query embeddings use the shared cleaned-title fingerprinted cache.
    query_parquet = output_root / "selection" / "rank_queries.parquet"
    query_parquet.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"asin": product_ids, "title": titles}), query_parquet, compression="zstd")
    required_embed_models: set[str] = set()
    if str(winner["model"]) in model_specs:
        required_embed_models.add(str(winner["model"]))
    if str(winner["model"]) == "baseline":
        required_embed_models.add(evidence_model)
    query_vectors: dict[str, np.ndarray] = {}
    for model_name in sorted(required_embed_models):
        spec = model_specs.get(model_name)
        if spec is None:
            raise ValueError(f"Locked winner requires model {model_name!r}, which is not in this config.")
        cache_path = embed_parquet(config, spec, query_parquet)
        query_vectors[model_name] = np.load(cache_path, mmap_mode="r")

    engine: Any | None = None
    candidate_scores: dict[str, np.ndarray] = {}
    candidate_specs: dict[str, dict[str, Any]] = {}
    scoring_model = str(winner["model"])
    if scoring_model in model_specs:
        reference_vectors_path = output_root / "selection" / "train_references" / f"{scoring_model}_vectors.npy"
        if not reference_vectors_path.is_file():
            raise FileNotFoundError(f"Saved training vectors are missing: {reference_vectors_path}.")
        reference_vectors = np.load(reference_vectors_path, mmap_mode="r")
        engine = EmbeddingCandidateEngine(
            scoring_model, reference_vectors, train_labels, train_categories,
            train_products["family_id"].astype(str), train_products["asin"].astype(str),
            train_products["title"].astype(str), evaluation_config, seed,
        )
        candidate_scores, candidate_specs = engine.predict_candidates(query_vectors[scoring_model], categories)
    elif scoring_model == "tfidf":
        engine = LexicalCandidateEngine(
            train_labels, train_categories, train_products["title"].astype(str),
            train_products["asin"].astype(str), evaluation_config, seed,
        )
        candidate_scores, candidate_specs = engine.predict_candidates(titles, categories, product_ids)
    elif scoring_model == "baseline":
        candidate_scores[str(winner["candidate_id"])] = _rank_baseline(winner, train_labels, train_categories, categories)
    else:
        raise ValueError(f"Unsupported locked winner model: {scoring_model!r}")

    candidate_id = str(winner["candidate_id"])
    if candidate_id not in candidate_scores:
        raise ValueError(f"Locked candidate {candidate_id} is not produced by this configuration.")
    scores = np.asarray(candidate_scores[candidate_id], dtype=np.float64)
    order = deterministic_order(product_ids, scores)
    evidence_count = int(neighbors)

    if scoring_model == "tfidf":
        evidence = _nearest_lexical(engine, titles, train_products, evidence_count)
        evidence_source = "tfidf title cosine"
    else:
        evidence_engine = engine
        evidence_vectors = query_vectors.get(scoring_model)
        evidence_source = scoring_model
        if evidence_engine is None or evidence_vectors is None:
            evidence_model = str(lock.get("evidence_model", evidence_model))
            reference_vectors_path = output_root / "selection" / "train_references" / f"{evidence_model}_vectors.npy"
            if evidence_model not in model_specs or not reference_vectors_path.is_file():
                raise FileNotFoundError(f"Semantic evidence references for {evidence_model!r} are unavailable.")
            evidence_vectors = query_vectors.get(evidence_model)
            if evidence_vectors is None:
                evidence_vectors = np.load(embed_parquet(config, model_specs[evidence_model], query_parquet), mmap_mode="r")
                query_vectors[evidence_model] = evidence_vectors
            evidence_engine = EmbeddingCandidateEngine(
                evidence_model, np.load(reference_vectors_path, mmap_mode="r"), train_labels, train_categories,
                train_products["family_id"].astype(str), train_products["asin"].astype(str),
                train_products["title"].astype(str), evaluation_config, seed,
            )
            evidence_source = evidence_model
        evidence = _nearest_semantic(evidence_engine, evidence_vectors, train_products, evidence_count)

    reliability = candidate_specs.get(candidate_id, {}).get("reliability", {})
    if scoring_model == "baseline":
        reliability_note = "Training prevalence baseline; unknown categories use the global training prior."
    elif reliability.get("fallback_rows"):
        reliability_note = f"Category-specific method fell back to global references for {reliability['fallback_rows']} query rows; this row may use fallback."
    else:
        reliability_note = f"Validation-locked {winner['family']} score; nearest-product evidence uses {evidence_source}."

    recommendations = np.empty(len(order), dtype=bool)
    recommendations[order] = np.arange(1, len(order) + 1) <= recommendation_limit
    allowed_supplier_fields = {"product_id", "title", "category_id", "categoryname", "price"}
    retained_fields = [column for column in source_frame.columns if column.casefold() in allowed_supplier_fields]
    output_frame = source_frame[retained_fields].copy()
    output_frame["cleaned_title"] = titles
    output_frame["category_id_used"] = categories
    output_frame["discovery_score"] = scores
    output_frame["rank"] = np.empty(len(order), dtype=np.int64)
    output_frame.loc[order, "rank"] = np.arange(1, len(order) + 1)
    output_frame["recommended_top_k"] = recommendations
    output_frame["locked_candidate_id"] = candidate_id
    output_frame["reliability_note"] = reliability_note
    output_frame["nearest_bestseller_ids"] = [" | ".join(item["product_id"] for item in row) for row in evidence]
    output_frame["nearest_bestseller_titles"] = [json.dumps([item["title"] for item in row], ensure_ascii=False) for row in evidence]
    output_frame["nearest_bestseller_similarities"] = [" | ".join(f"{item['similarity']:.6f}" for item in row) for row in evidence]
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    output_frame.sort_values("rank", kind="stable").to_csv(destination, index=False, encoding="utf-8-sig")
    summary = {
        "input_rows": len(output_frame),
        "recommended_rows": int(recommendations.sum()),
        "recommendation_limit": recommendation_limit,
        "neighbors_per_product": evidence_count,
        "winner": {"candidate_id": candidate_id, "model": winner["model"], "family": winner["family"], "params": winner["params"]},
        "output_path": str(destination.resolve()),
        "selection_lock": str(lock_path),
        "query_labels_used": False,
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary
