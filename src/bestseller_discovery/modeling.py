"""Training-only retrieval and classifier candidate generation."""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from .retrieval import FaissSearch, build_category_searches, build_faiss_index


def _candidate_id(model_name: str, method_family: str, params: dict[str, Any]) -> str:
    encoded = json.dumps(params, sort_keys=True, separators=(",", ":"))
    suffix = hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:10]
    return f"{model_name}::{method_family}::{suffix}"


def _softmax_label_mean(similarities: np.ndarray, labels: np.ndarray, temperature: float) -> float:
    if not len(similarities):
        return 0.0
    shifted = (similarities.astype(np.float64) - float(np.max(similarities))) / temperature
    weights = np.exp(shifted)
    return float(np.dot(weights, labels) / weights.sum())


def _softmax_weights(similarities: np.ndarray, temperature: float) -> np.ndarray:
    """Return stable exponential weights with mean one, preserving an effective K."""
    if not len(similarities):
        return np.empty(0, dtype=np.float64)
    shifted = (similarities.astype(np.float64) - float(np.max(similarities))) / temperature
    weights = np.exp(shifted)
    return weights * (len(weights) / weights.sum())


def _positive_similarity_score(similarities: np.ndarray, mode: str, temperature: float) -> float:
    if not len(similarities):
        return 0.0
    if mode == "max":
        return float(np.max(similarities))
    if mode == "mean":
        return float(np.mean(similarities))
    if mode == "softmax":
        return _softmax_label_mean(similarities, np.asarray(similarities, dtype=np.float64), temperature)
    raise ValueError(f"Unknown positive similarity aggregation: {mode}")


def _category_priors(labels: np.ndarray, categories: np.ndarray, global_prior: float, strength: float) -> dict[str, float]:
    result: dict[str, float] = {}
    for category in np.unique(categories):
        mask = categories == category
        result[str(category)] = float((labels[mask].sum() + strength * global_prior) / (mask.sum() + strength))
    return result


def _fit_category_calibration(
    vectors: np.ndarray,
    categories: np.ndarray,
    families: np.ndarray,
    ids: np.ndarray,
    positive_search: FaissSearch | None,
    positive_reference_rows: np.ndarray,
    *,
    max_queries: int,
    calibration_k: int,
    temperature: float,
    seed: int,
) -> tuple[dict[str, tuple[float, float, int]], tuple[float, float, int], dict[str, Any]]:
    if positive_search is None or positive_search.size == 0:
        return {}, (0.0, 1.0, 0), {"queries": 0, "valid_queries": 0, "fallback": "no_train_positives"}
    first_per_family: dict[str, int] = {}
    for index, family in enumerate(families.astype(str)):
        first_per_family.setdefault(family, index)
    ordered = sorted(first_per_family.values(), key=lambda index: hashlib.sha256(f"{seed}:{ids[index]}".encode()).digest())
    calibration_rows = np.asarray(ordered[:max_queries], dtype=np.int64)
    all_scores, all_references = positive_search.search(vectors[calibration_rows], positive_search.size)
    category_values = categories.astype(str)
    family_values = families.astype(str)
    by_category: dict[str, list[float]] = defaultdict(list)
    overall: list[float] = []
    for row_number, train_row in enumerate(calibration_rows):
        scores = all_scores[row_number]
        refs = all_references[row_number]
        valid = refs >= 0
        if valid.any():
            ref_rows = positive_reference_rows[refs[valid]]
            valid_scores = scores[valid]
            keep = family_values[ref_rows] != family_values[train_row]
            valid_scores = valid_scores[keep]
        else:
            valid_scores = np.empty(0, dtype=np.float32)
        if not len(valid_scores):
            continue
        chosen = valid_scores[:calibration_k]
        value = _positive_similarity_score(chosen, "softmax", temperature)
        overall.append(value)
        by_category[category_values[train_row]].append(value)
    if overall:
        global_mean = float(np.mean(overall))
        global_std = float(np.std(overall, ddof=1)) if len(overall) > 1 else 0.0
    else:
        global_mean, global_std = 0.0, 0.0
    if global_std <= 1e-12:
        global_std = 1.0
    per_category: dict[str, tuple[float, float, int]] = {}
    for category, values in by_category.items():
        if len(values) >= 2:
            std = float(np.std(values, ddof=1))
            per_category[category] = (float(np.mean(values)), std if std > 1e-12 else global_std, len(values))
    return per_category, (global_mean, global_std, len(overall)), {
        "queries": len(calibration_rows),
        "valid_queries": len(overall),
        "categories_calibrated": len(per_category),
        "excluded_same_family": True,
    }


class EmbeddingCandidateEngine:
    """Build train-only references and generate embedding retrieval/classifier scores."""

    def __init__(
        self,
        model_name: str,
        vectors: Any,
        labels: Any,
        categories: Any,
        families: Any,
        ids: Any,
        titles: Any,
        evaluation_config: dict[str, Any],
        seed: int,
    ) -> None:
        self.model_name = model_name
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.int8)
        self.categories = np.asarray(categories).astype(str)
        self.families = np.asarray(families).astype(str)
        self.ids = np.asarray(ids).astype(str)
        self.titles = np.asarray(titles).astype(str)
        n = len(self.labels)
        if not all(len(item) == n for item in (self.vectors, self.categories, self.families, self.ids, self.titles)):
            raise ValueError("Training vectors and metadata are not aligned.")
        if not np.isin(self.labels, (0, 1)).all():
            raise ValueError("Training labels must be binary.")
        self.evaluation_config = evaluation_config
        self.seed = seed
        self.global_prior = float(self.labels.mean()) if n else 0.0
        self.category_prior = _category_priors(
            self.labels,
            self.categories,
            self.global_prior,
            float(evaluation_config["category_prior_strength"]),
        )
        self.all_search, all_stats = build_faiss_index(self.vectors, evaluation_config, seed=seed)
        self.positive_rows = np.flatnonzero(self.labels == 1)
        self.negative_rows = np.flatnonzero(self.labels == 0)
        self.positive_search = None
        self.negative_search = None
        self.positive_category_searches: dict[str, FaissSearch] = {}
        category_index_stats: dict[str, Any] = {}
        if len(self.positive_rows):
            self.positive_search, pos_stats = build_faiss_index(self.vectors[self.positive_rows], evaluation_config, seed=seed)
        else:
            pos_stats = {"references": 0, "kind": "empty"}
        if len(self.negative_rows):
            self.negative_search, neg_stats = build_faiss_index(self.vectors[self.negative_rows], evaluation_config, seed=seed)
        else:
            neg_stats = {"references": 0, "kind": "empty"}
        if len(self.positive_rows):
            self.positive_category_searches, category_index_stats = build_category_searches(
                self.vectors[self.positive_rows],
                self.categories[self.positive_rows],
                np.ones(len(self.positive_rows), dtype=bool),
                evaluation_config,
                seed=seed,
            )
        self.category_calibration, self.global_calibration, self.calibration_stats = _fit_category_calibration(
            self.vectors,
            self.categories,
            self.families,
            self.ids,
            self.positive_search,
            self.positive_rows,
            max_queries=int(evaluation_config["category_calibration_queries"]),
            calibration_k=int(evaluation_config["positive_calibration_k"]),
            temperature=0.05,
            seed=seed,
        )
        self.logistic_models: dict[str, LogisticRegression] = {}
        self.logistic_specs: dict[str, dict[str, Any]] = {}
        self.supervised_heads: dict[str, tuple[np.ndarray, float]] = {}
        self._fit_logistic_models()
        self.index_stats = {
            "all_products": all_stats,
            "positive_products": pos_stats,
            "negative_products": neg_stats,
            "positive_categories": category_index_stats,
            "category_calibration": self.calibration_stats,
            "train_rows": n,
            "train_positives": int(self.labels.sum()),
            "train_negatives": int(n - self.labels.sum()),
        }

    def _fit_logistic_models(self) -> None:
        if len(np.unique(self.labels)) < 2:
            return
        positives = max(1, int(self.labels.sum()))
        negatives = int(len(self.labels) - positives)
        positive_weight = min(float(self.evaluation_config["positive_weight_cap"]), float(np.sqrt(negatives / positives)))
        weights: list[tuple[str, dict[int, float] | None]] = [("unweighted", None), ("positive_weighted", {0: 1.0, 1: positive_weight})]
        for c_value in self.evaluation_config["logistic_c"]:
            for weight_name, class_weight in weights:
                candidate = _candidate_id(self.model_name, "logistic", {"C": float(c_value), "class_weight": weight_name, "positive_weight": positive_weight if weight_name != "unweighted" else 1.0})
                model = LogisticRegression(C=float(c_value), class_weight=class_weight, max_iter=1000, solver="lbfgs", random_state=self.seed)
                model.fit(self.vectors, self.labels)
                self.logistic_models[candidate] = model
                self.logistic_specs[candidate] = {
                    "family": "logistic",
                    "params": {"C": float(c_value), "class_weight": weight_name, "positive_weight": positive_weight if weight_name != "unweighted" else 1.0},
                }

    def add_supervised_head(self, family: str, weight: Any, bias: Any) -> None:
        """Register a train-only linear BCE head for validation/test prediction."""
        vector = np.asarray(weight, dtype=np.float32).reshape(-1)
        offset = float(np.asarray(bias, dtype=np.float32).reshape(-1)[0])
        if vector.shape != (self.vectors.shape[1],) or not np.isfinite(vector).all() or not np.isfinite(offset):
            raise ValueError("Supervised head weights must be finite and match the embedding dimension.")
        if not family or family in self.supervised_heads:
            raise ValueError(f"Invalid or duplicate supervised head family: {family!r}")
        self.supervised_heads[str(family)] = (vector, offset)

    def predict_candidates(self, query_vectors: Any, query_categories: Any) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
        queries = np.ascontiguousarray(query_vectors, dtype=np.float32)
        categories = np.asarray(query_categories).astype(str)
        if len(queries) != len(categories):
            raise ValueError("Query vectors and categories must align.")
        candidate_scores: dict[str, np.ndarray] = {}
        candidate_specs: dict[str, dict[str, Any]] = {}

        def add(
            family: str, params: dict[str, Any], scores: np.ndarray,
            reliability: dict[str, Any] | None = None, *, classifier: bool = False,
        ) -> None:
            cid = _candidate_id(self.model_name, family, params)
            candidate_scores[cid] = np.asarray(scores, dtype=np.float64)
            candidate_specs[cid] = {
                "candidate_id": cid, "model": self.model_name, "family": family,
                "params": params, "reliability": reliability or {}, "classifier": bool(classifier),
            }

        for family, (weight, bias) in sorted(self.supervised_heads.items()):
            logits = queries @ weight + bias
            if not np.isfinite(logits).all():
                raise FloatingPointError(f"Supervised head {family!r} produced non-finite logits.")
            probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits.astype(np.float64), -80.0, 80.0)))
            add(family, {"objective": "binary_cross_entropy_with_logits"}, probabilities, classifier=True)

        global_neighbors, global_indices = self.all_search.search(queries, max(self.evaluation_config["neighbor_k"]))
        label_neighbors = self.labels[global_indices] if global_indices.shape[1] else np.empty(global_indices.shape, dtype=np.int8)
        k_values = [int(value) for value in self.evaluation_config["neighbor_k"]]
        for k in k_values:
            count = min(k, global_neighbors.shape[1])
            similarities = global_neighbors[:, :count]
            neighbor_labels = label_neighbors[:, :count]
            prevalence = neighbor_labels.mean(axis=1) if count else np.zeros(len(queries))
            add("neighbor_prevalence", {"k": k}, prevalence)
            for temperature in self.evaluation_config["neighbor_temperatures"]:
                values = np.asarray([_softmax_label_mean(similarities[index], neighbor_labels[index], float(temperature)) for index in range(len(queries))])
                add("neighbor_softmax", {"k": k, "temperature": float(temperature)}, values)
                adjusted = np.empty(len(queries), dtype=np.float64)
                for index, category in enumerate(categories):
                    prior = self.category_prior.get(category, self.global_prior)
                    adjusted[index] = np.clip(values[index] - prior + self.global_prior, 0.0, 1.0)
                add("neighbor_category_adjusted", {"k": k, "temperature": float(temperature), "category_prior_strength": float(self.evaluation_config["category_prior_strength"])}, adjusted)
            for alpha in self.evaluation_config["prior_alpha"]:
                smoothed = (neighbor_labels.sum(axis=1) + float(alpha) * self.global_prior) / (count + float(alpha)) if count else np.full(len(queries), self.global_prior)
                add("neighbor_prior_smoothed", {"k": k, "alpha": float(alpha)}, smoothed)
                for temperature in self.evaluation_config["neighbor_temperatures"]:
                    weighted = np.empty(len(queries), dtype=np.float64)
                    weighted_category = np.empty(len(queries), dtype=np.float64)
                    for index in range(len(queries)):
                        weights = _softmax_weights(similarities[index], float(temperature))
                        weighted_mass = float(np.dot(weights, neighbor_labels[index]))
                        weighted_total = float(weights.sum())
                        weighted[index] = (
                            (weighted_mass + float(alpha) * self.global_prior) / (weighted_total + float(alpha))
                            if count else self.global_prior
                        )
                        category_prior = self.category_prior.get(str(categories[index]), self.global_prior)
                        weighted_category[index] = (
                            (weighted_mass + float(alpha) * category_prior) / (weighted_total + float(alpha))
                            if count else category_prior
                        )
                    add("neighbor_weighted_prior_smoothed", {"k": k, "alpha": float(alpha), "temperature": float(temperature), "prior_scope": "global"}, weighted)
                    add("neighbor_weighted_prior_smoothed", {"k": k, "alpha": float(alpha), "temperature": float(temperature), "prior_scope": "category"}, weighted_category)

        if self.positive_search is not None:
            positive_scores, positive_indices = self.positive_search.search(queries, max(self.evaluation_config["positive_only_k"]))
            for k in self.evaluation_config["positive_only_k"]:
                count = min(int(k), positive_scores.shape[1])
                sims = positive_scores[:, :count]
                for mode in ("max", "mean", "softmax"):
                    temperature = 0.05
                    values = np.asarray([_positive_similarity_score(sims[index], mode, temperature) for index in range(len(queries))])
                    params = {"k": int(k), "aggregation": mode}
                    if mode == "softmax":
                        params["temperature"] = temperature
                    add("positive_only", params, values)

            global_positive_values: dict[tuple[int, str], np.ndarray] = {}
            for k in self.evaluation_config["positive_only_k"]:
                count = min(int(k), positive_scores.shape[1])
                sims = positive_scores[:, :count]
                for mode in ("max", "mean", "softmax"):
                    global_positive_values[(int(k), mode)] = np.asarray([
                        _positive_similarity_score(sims[index], mode, 0.05) for index in range(len(queries))
                    ])
                    fallback_count = 0
                    restricted = global_positive_values[(int(k), mode)].copy()
                    for category in np.unique(categories):
                        rows = np.flatnonzero(categories == category)
                        search = self.positive_category_searches.get(str(category))
                        if search is None or search.size < int(k):
                            fallback_count += len(rows)
                            continue
                        local_scores, _ = search.search(queries[rows], int(k))
                        if local_scores.shape[1] < int(k):
                            fallback_count += len(rows)
                            continue
                        restricted[rows] = np.asarray([
                            _positive_similarity_score(local_scores[index], mode, 0.05) for index in range(len(rows))
                        ])
                    add("positive_category_restricted", {"k": int(k), "aggregation": mode, "temperature": 0.05 if mode == "softmax" else None}, restricted, {"fallback_rows": fallback_count, "query_rows": len(queries), "fallback_if_category_has_fewer_than_k_positive_refs": True})

            base_k = int(self.evaluation_config["positive_calibration_k"])
            base_values = global_positive_values.get((base_k, "softmax"), global_positive_values[(int(self.evaluation_config["positive_only_k"][-1]), "softmax")])
            standardized = np.empty(len(queries), dtype=np.float64)
            fallback_rows = 0
            for index, category in enumerate(categories):
                calibration = self.category_calibration.get(category)
                if calibration is None:
                    mean, std, _ = self.global_calibration
                    fallback_rows += 1
                else:
                    mean, std, _ = calibration
                standardized[index] = (base_values[index] - mean) / (std if std > 1e-12 else 1.0)
            add("positive_category_standardized", {"base": "positive_only_softmax", "k": base_k, "temperature": 0.05, "calibration": "train leave-family-out"}, standardized, {"fallback_rows": fallback_rows, "query_rows": len(queries)})

        if self.positive_search is not None and self.negative_search is not None and self.positive_search.size and self.negative_search.size:
            nearest_positive, _ = self.positive_search.search(queries, 1)
            nearest_negative, _ = self.negative_search.search(queries, 1)
            margin = nearest_positive[:, 0] - nearest_negative[:, 0]
            add("nearest_positive_minus_negative", {"positive_k": 1, "negative_k": 1}, margin)
        elif self.positive_search is None:
            add("nearest_positive_minus_negative", {"positive_k": 1, "negative_k": 1}, np.full(len(queries), -1.0), {"warning": "no training positives"})
        else:
            add("nearest_positive_minus_negative", {"positive_k": 1, "negative_k": 1}, np.ones(len(queries)), {"warning": "no training negatives"})

        for candidate, model in self.logistic_models.items():
            candidate_scores[candidate] = model.predict_proba(queries)[:, 1].astype(np.float64)
            candidate_specs[candidate] = {"candidate_id": candidate, "model": self.model_name, **self.logistic_specs[candidate]}
        return candidate_scores, candidate_specs


class LexicalCandidateEngine:
    """Train-fitted TF-IDF with batched exact sparse cosine nearest neighbors."""

    def __init__(
        self,
        labels: Any,
        categories: Any,
        titles: Any,
        ids: Any,
        evaluation_config: dict[str, Any],
        seed: int,
    ) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.labels = np.asarray(labels, dtype=np.int8)
        self.categories = np.asarray(categories).astype(str)
        self.titles = np.asarray(titles).astype(str)
        self.ids = np.asarray(ids).astype(str)
        if not (len(self.labels) == len(self.categories) == len(self.titles) == len(self.ids)):
            raise ValueError("TF-IDF training metadata must align.")
        self.config = evaluation_config
        self.seed = seed
        self.global_prior = float(self.labels.mean())
        self.category_prior = _category_priors(self.labels, self.categories, self.global_prior, float(evaluation_config["category_prior_strength"]))
        self.vectorizer = TfidfVectorizer(max_features=int(evaluation_config["tfidf_max_features"]), ngram_range=(1, 2), min_df=2, sublinear_tf=True, dtype=np.float32)
        self.reference_matrix = self.vectorizer.fit_transform(self.titles)
        self.tie_hashes = np.fromiter(
            (int.from_bytes(hashlib.sha256(identifier.encode("utf-8")).digest()[:8], "big") for identifier in self.ids),
            dtype=np.uint64,
            count=len(self.ids),
        )
        self.tie_ranks = np.empty(len(self.ids), dtype=np.int64)
        self.tie_ranks[np.argsort(self.tie_hashes, kind="stable")] = np.arange(len(self.ids), dtype=np.int64)
        self.stats = {"train_rows": len(self.ids), "features": len(self.vectorizer.vocabulary_), "max_features": int(evaluation_config["tfidf_max_features"]), "fit_seconds": None, "exact_batched_cosine": True}

    def _top_neighbors(self, query_matrix: Any, query_ids: np.ndarray, maximum_k: int) -> tuple[np.ndarray, np.ndarray]:
        n_query = query_matrix.shape[0]
        k = min(maximum_k, self.reference_matrix.shape[0])
        if not k:
            return np.empty((n_query, 0), np.float32), np.empty((n_query, 0), np.int64)
        batch_size = int(self.config["tfidf_batch_size"])
        similarities = np.empty((n_query, k), dtype=np.float32)
        indices = np.empty((n_query, k), dtype=np.int64)
        for start in range(0, n_query, batch_size):
            stop = min(start + batch_size, n_query)
            dense = (query_matrix[start:stop] @ self.reference_matrix.T).toarray().astype(np.float32, copy=False)
            for offset, row_scores in enumerate(dense):
                partition = np.argpartition(row_scores, len(row_scores) - k)[len(row_scores) - k :]
                threshold = float(np.min(row_scores[partition]))
                above = np.flatnonzero(row_scores > threshold)
                tied = np.flatnonzero(row_scores == threshold)
                needed = k - len(above)
                if needed > 0 and len(tied) > needed:
                    tied_rank = self.tie_ranks[tied]
                    tied = tied[np.argpartition(tied_rank, needed - 1)[:needed]]
                selected = np.concatenate((above, tied[:needed])) if needed else above
                if len(selected) > k:
                    selected = selected[:k]
                order = np.lexsort((self.tie_hashes[selected], -row_scores[selected]))
                selected = selected[order]
                query_index = start + offset
                similarities[query_index] = row_scores[selected]
                indices[query_index] = selected
            print(f"[tfidf] scored queries={stop:,}/{n_query:,}", flush=True)
        return similarities, indices

    def predict_candidates(self, query_titles: Any, query_categories: Any, query_ids: Any) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
        titles = np.asarray(query_titles).astype(str)
        categories = np.asarray(query_categories).astype(str)
        ids = np.asarray(query_ids).astype(str)
        if not (len(titles) == len(categories) == len(ids)):
            raise ValueError("TF-IDF query metadata must align.")
        query_matrix = self.vectorizer.transform(titles)
        scores, indices = self._top_neighbors(query_matrix, ids, max(self.config["neighbor_k"]))
        neighbor_labels = self.labels[indices] if indices.shape[1] else np.empty(indices.shape, dtype=np.int8)
        candidate_scores: dict[str, np.ndarray] = {}
        candidate_specs: dict[str, dict[str, Any]] = {}

        def add(family: str, params: dict[str, Any], values: Any) -> None:
            cid = _candidate_id("tfidf", family, params)
            candidate_scores[cid] = np.asarray(values, dtype=np.float64)
            candidate_specs[cid] = {"candidate_id": cid, "model": "tfidf", "family": family, "params": params}

        for k in self.config["neighbor_k"]:
            count = min(int(k), scores.shape[1])
            sim = scores[:, :count]
            labels = neighbor_labels[:, :count]
            add("neighbor_prevalence", {"k": int(k)}, labels.mean(axis=1) if count else np.zeros(len(ids)))
            for temperature in self.config["neighbor_temperatures"]:
                values = np.asarray([_softmax_label_mean(sim[index], labels[index], float(temperature)) for index in range(len(ids))])
                add("neighbor_softmax", {"k": int(k), "temperature": float(temperature)}, values)
                adjusted = np.asarray([
                    np.clip(value - self.category_prior.get(category, self.global_prior) + self.global_prior, 0.0, 1.0)
                    for value, category in zip(values, categories)
                ])
                add("neighbor_category_adjusted", {"k": int(k), "temperature": float(temperature), "category_prior_strength": float(self.config["category_prior_strength"])}, adjusted)
            for alpha in self.config["prior_alpha"]:
                values = (labels.sum(axis=1) + float(alpha) * self.global_prior) / (count + float(alpha)) if count else np.full(len(ids), self.global_prior)
                add("neighbor_prior_smoothed", {"k": int(k), "alpha": float(alpha)}, values)
                for temperature in self.config["neighbor_temperatures"]:
                    weighted = np.empty(len(ids), dtype=np.float64)
                    weighted_category = np.empty(len(ids), dtype=np.float64)
                    for index in range(len(ids)):
                        weights = _softmax_weights(sim[index], float(temperature))
                        mass = float(np.dot(weights, labels[index]))
                        total = float(weights.sum())
                        category_prior = self.category_prior.get(categories[index], self.global_prior)
                        weighted[index] = (mass + float(alpha) * self.global_prior) / (total + float(alpha)) if count else self.global_prior
                        weighted_category[index] = (mass + float(alpha) * category_prior) / (total + float(alpha)) if count else category_prior
                    add("neighbor_weighted_prior_smoothed", {"k": int(k), "alpha": float(alpha), "temperature": float(temperature), "prior_scope": "global"}, weighted)
                    add("neighbor_weighted_prior_smoothed", {"k": int(k), "alpha": float(alpha), "temperature": float(temperature), "prior_scope": "category"}, weighted_category)
        return candidate_scores, candidate_specs

