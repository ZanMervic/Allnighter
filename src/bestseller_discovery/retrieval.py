"""FAISS exact and HNSW inner-product search utilities."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class FaissSearch:
    index: Any
    size: int
    dimension: int
    kind: str
    ef_search: int

    def search(self, queries: Any, k: int) -> tuple[np.ndarray, np.ndarray]:
        vectors = np.ascontiguousarray(queries, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.dimension:
            raise ValueError(f"Expected query shape (*, {self.dimension}), got {vectors.shape}.")
        if not np.isfinite(vectors).all():
            raise ValueError("Queries contain NaN or infinite values.")
        if self.size == 0 or k <= 0:
            return np.empty((len(vectors), 0), dtype=np.float32), np.empty((len(vectors), 0), dtype=np.int64)
        actual_k = min(int(k), self.size)
        scores, indices = self.index.search(vectors, actual_k)
        return scores.astype(np.float32, copy=False), indices.astype(np.int64, copy=False)


def _make_flat_index(vectors: np.ndarray, metric: int) -> Any:
    import faiss

    index = faiss.IndexFlatIP(vectors.shape[1]) if metric == faiss.METRIC_INNER_PRODUCT else faiss.IndexFlatL2(vectors.shape[1])
    index.add(vectors)
    return index


def build_faiss_index(vectors: Any, evaluation_config: dict[str, Any], *, seed: int = 42, allow_hnsw: bool = True) -> tuple[FaissSearch, dict[str, Any]]:
    import faiss

    matrix = np.ascontiguousarray(vectors, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError("Reference vectors must be a matrix.")
    if not matrix.shape[0]:
        raise ValueError("Cannot index an empty reference set.")
    if not np.isfinite(matrix).all():
        raise ValueError("Reference vectors contain NaN or infinite values.")
    norms = np.linalg.norm(matrix, axis=1)
    if not np.allclose(norms, 1.0, rtol=1e-4, atol=1e-4):
        raise ValueError("Reference vectors must already be L2-normalized.")
    threshold = int(evaluation_config["faiss_hnsw_threshold"])
    ef_search = int(evaluation_config.get("faiss_ef_search", 128))
    started = time.perf_counter()
    if allow_hnsw and len(matrix) >= threshold:
        index = faiss.IndexHNSWFlat(matrix.shape[1], int(evaluation_config.get("faiss_hnsw_m", 32)), faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efSearch = ef_search
        index.add(matrix)
        kind = "hnsw"
    else:
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        kind = "flat_ip"
    build_seconds = time.perf_counter() - started
    search = FaissSearch(index=index, size=len(matrix), dimension=matrix.shape[1], kind=kind, ef_search=ef_search)
    stats: dict[str, Any] = {
        "kind": kind,
        "references": len(matrix),
        "dimension": matrix.shape[1],
        "build_seconds": build_seconds,
        "ef_search": ef_search if kind == "hnsw" else None,
        "recall_at_20": 1.0 if kind == "flat_ip" else None,
    }
    if kind == "hnsw":
        query_count = min(int(evaluation_config.get("faiss_recall_queries", 256)), len(matrix))
        rng = np.random.default_rng(seed)
        chosen = np.sort(rng.choice(len(matrix), size=query_count, replace=False))
        queries = matrix[chosen]
        k = min(20, len(matrix))
        ann_scores, ann_indices = search.search(queries, k)
        exact = _make_flat_index(matrix, faiss.METRIC_INNER_PRODUCT)
        exact_scores, exact_indices = exact.search(queries, k)
        del ann_scores, exact_scores
        matches = 0
        total = query_count * k
        for approximate, truth in zip(ann_indices, exact_indices):
            matches += len(set(approximate.tolist()).intersection(truth.tolist()))
        stats["recall_at_20"] = matches / total if total else None
        stats["recall_queries"] = query_count
    return search, stats


def build_category_searches(
    vectors: Any,
    categories: Any,
    positive_mask: Any,
    evaluation_config: dict[str, Any],
    *,
    seed: int = 42,
) -> tuple[dict[str, FaissSearch], dict[str, Any]]:
    matrix = np.asarray(vectors, dtype=np.float32)
    category_values = np.asarray(categories).astype(str)
    positives = np.asarray(positive_mask, dtype=bool)
    if len(matrix) != len(category_values) or len(matrix) != len(positives):
        raise ValueError("vectors, categories, and positive_mask must align.")
    searches: dict[str, FaissSearch] = {}
    stats: dict[str, Any] = {}
    for category in sorted(np.unique(category_values[positives])):
        indices = np.flatnonzero(positives & (category_values == category))
        if not len(indices):
            continue
        search, category_stats = build_faiss_index(matrix[indices], evaluation_config, seed=seed, allow_hnsw=False)
        search.index_to_reference = indices  # type: ignore[attr-defined]
        searches[category] = search
        stats[category] = category_stats
    return searches, stats

