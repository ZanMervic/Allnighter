"""Ranking metrics, category summaries, and paired family bootstrap intervals."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from functools import lru_cache
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


@lru_cache(maxsize=250_000)
def _tie_key(identifier: Any) -> int:
    return int.from_bytes(hashlib.sha256(str(identifier).encode("utf-8")).digest()[:8], "big")


def deterministic_order(ids: Any, scores: Any) -> np.ndarray:
    identifiers = np.asarray(ids).astype(str)
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or identifiers.ndim != 1 or len(values) != len(identifiers):
        raise ValueError("ids and scores must be equal-length one-dimensional arrays.")
    if not np.isfinite(values).all():
        raise ValueError("Ranking scores must be finite.")
    tie = np.fromiter((_tie_key(identifier) for identifier in identifiers), dtype=np.uint64, count=len(identifiers))
    return np.lexsort((tie, -values))


def _ranking_metrics(ids: np.ndarray, labels: np.ndarray, scores: np.ndarray, ks: tuple[int, ...]) -> dict[str, Any]:
    n = len(labels)
    positives = int(labels.sum())
    prevalence = positives / n if n else 0.0
    order = deterministic_order(ids, scores)
    result: dict[str, Any] = {
        "n": n,
        "positives": positives,
        "positive_prevalence": prevalence,
        "average_precision": float(average_precision_score(labels, scores)) if positives and positives < n else (1.0 if positives == n and n else None),
        "roc_auc": float(roc_auc_score(labels, scores)) if positives and positives < n else None,
        "score_tie_fraction": float(1.0 - (len(np.unique(scores)) / n)) if n else None,
    }
    for requested_k in ks:
        k = min(int(requested_k), n)
        if k <= 0:
            result[f"precision_at_{requested_k}"] = None
            result[f"lift_at_{requested_k}"] = None
            result[f"recall_at_{requested_k}"] = None
            result[f"ndcg_at_{requested_k}"] = None
            continue
        top_labels = labels[order[:k]].astype(np.float64)
        precision = float(top_labels.mean())
        dcg = float(np.sum(top_labels / np.log2(np.arange(2, k + 2))))
        ideal_count = min(positives, k)
        ideal = float(np.sum(np.ones(ideal_count) / np.log2(np.arange(2, ideal_count + 2)))) if ideal_count else 0.0
        result[f"precision_at_{requested_k}"] = precision
        result[f"lift_at_{requested_k}"] = precision / prevalence if prevalence else None
        result[f"recall_at_{requested_k}"] = float(top_labels.sum() / positives) if positives else None
        result[f"ndcg_at_{requested_k}"] = dcg / ideal if ideal else None
    return result


def compute_metrics(
    ids: Any,
    labels: Any,
    scores: Any,
    *,
    classifier: bool = False,
    ks: tuple[int, ...] = (100, 500, 1000),
) -> dict[str, Any]:
    identifiers = np.asarray(ids).astype(str)
    y = np.asarray(labels, dtype=np.int8)
    values = np.asarray(scores, dtype=np.float64)
    if identifiers.ndim != 1 or y.ndim != 1 or values.ndim != 1 or len(identifiers) != len(y) or len(y) != len(values):
        raise ValueError("ids, labels, and scores must have equal lengths and be one-dimensional.")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("Labels must be binary integers 0 or 1.")
    result = _ranking_metrics(identifiers, y, values, tuple(ks))
    result["brier_score"] = float(np.mean((values - y) ** 2)) if classifier and len(y) else None
    return result


def category_metrics(ids: Any, labels: Any, scores: Any, categories: Any, *, k: int = 500) -> tuple[list[dict[str, Any]], float | None]:
    identifiers = np.asarray(ids).astype(str)
    y = np.asarray(labels, dtype=np.int8)
    values = np.asarray(scores, dtype=np.float64)
    category_values = np.asarray(categories).astype(str)
    rows: list[dict[str, Any]] = []
    aps: list[float] = []
    for category in sorted(np.unique(category_values)):
        mask = category_values == category
        labels_category = y[mask]
        scores_category = values[mask]
        ids_category = identifiers[mask]
        metrics = compute_metrics(ids_category, labels_category, scores_category, ks=(k,))
        if 0 < int(labels_category.sum()) < len(labels_category):
            aps.append(float(metrics["average_precision"]))
        rows.append({"category_id": category, **metrics})
    return rows, float(np.mean(aps)) if aps else None


def family_bootstrap_differences(
    ids: Any,
    labels: Any,
    candidate_scores: Any,
    baseline_scores: Any,
    family_ids: Any,
    *,
    replicates: int = 200,
    seed: int = 42,
    ks: tuple[int, ...] = (500,),
) -> dict[str, Any]:
    identifiers = np.asarray(ids).astype(str)
    y = np.asarray(labels, dtype=np.int8)
    candidate = np.asarray(candidate_scores, dtype=np.float64)
    baseline = np.asarray(baseline_scores, dtype=np.float64)
    families = np.asarray(family_ids).astype(str)
    if not (len(identifiers) == len(y) == len(candidate) == len(baseline) == len(families)):
        raise ValueError("Bootstrap inputs must have equal lengths.")
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, family in enumerate(families):
        grouped[family].append(index)
    family_names = sorted(grouped)
    if not family_names:
        return {"replicates": 0, "families": 0, "differences": {}}
    generator = np.random.default_rng(seed)
    differences: dict[str, list[float]] = {"average_precision": [], f"precision_at_{ks[0]}": [], f"lift_at_{ks[0]}": []}
    for _ in range(replicates):
        drawn = generator.integers(0, len(family_names), size=len(family_names))
        indices = np.fromiter((index for draw in drawn for index in grouped[family_names[int(draw)]]), dtype=np.int64)
        if not int(y[indices].sum()):
            continue
        metric_a = compute_metrics(identifiers[indices], y[indices], candidate[indices], ks=ks)
        metric_b = compute_metrics(identifiers[indices], y[indices], baseline[indices], ks=ks)
        for metric_name in differences:
            left = metric_a.get(metric_name)
            right = metric_b.get(metric_name)
            if left is not None and right is not None:
                differences[metric_name].append(float(left - right))
    summary: dict[str, Any] = {}
    for metric_name, values in differences.items():
        if values:
            summary[metric_name] = {
                "mean_difference": float(np.mean(values)),
                "ci_2_5": float(np.quantile(values, 0.025)),
                "ci_97_5": float(np.quantile(values, 0.975)),
                "valid_replicates": len(values),
            }
        else:
            summary[metric_name] = {"mean_difference": None, "ci_2_5": None, "ci_97_5": None, "valid_replicates": 0}
    return {"replicates": replicates, "families": len(family_names), "seed": seed, "differences": summary}

