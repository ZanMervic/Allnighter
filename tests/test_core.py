from __future__ import annotations

import csv
import inspect
import json
import zipfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from bestseller_discovery.data import parse_label, prepare_or_reuse_dataset, stable_sample_family, stable_split_for_family
from bestseller_discovery.config import load_config
from bestseller_discovery.embeddings import assert_cache_compatible, fingerprint_parquet, normalize_vectors
from bestseller_discovery.metrics import compute_metrics
from bestseller_discovery.modeling import EmbeddingCandidateEngine
from bestseller_discovery.retrieval import build_faiss_index


def test_strict_label_parser_and_stable_family_assignment() -> None:
    assert [parse_label(value) for value in (True, False, 1, 0, "YES", "n", 2, "unknown", None)] == [1, 0, 1, 0, 1, 0, None, None, None]
    family = "family-abc"
    assert stable_split_for_family(family, 42) == stable_split_for_family(family, 42)
    assert stable_sample_family(family, 42, 0.1) == stable_sample_family(family, 42, 0.1)
    assert stable_sample_family(family, 42, 0.02) <= stable_sample_family(family, 42, 0.1)


def test_embedding_truncation_precedes_normalization_and_rejects_invalid_vectors() -> None:
    result = normalize_vectors(np.asarray([[3.0, 4.0, 12.0]], dtype=np.float32), dimension=2)
    np.testing.assert_allclose(result, [[0.6, 0.8]], atol=1e-6)
    with pytest.raises(ValueError, match="NaN or infinite"):
        normalize_vectors([[np.nan, 1.0]])
    with pytest.raises(ValueError, match="zero or invalid"):
        normalize_vectors([[0.0, 0.0]])


def test_cache_metadata_rejects_identity_mismatch() -> None:
    with pytest.raises(ValueError, match="does not match"):
        assert_cache_compatible({"revision": "one"}, {"revision": "two"})


def test_relative_config_paths_anchor_to_config_project_root(tmp_path) -> None:
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    path = config_dir / "run.json"
    path.write_text(json.dumps({
        "project_root": "..",
        "source": {"archive": "archive.zip"},
        "output": {"root": "artifacts"},
        "models": {"cache_dir": "artifacts/models", "hf_home": "artifacts/models"},
    }), encoding="utf-8")
    config = load_config(path)
    assert config["source"]["archive"] == str(tmp_path / "archive.zip")
    assert config["output"]["root"] == str(tmp_path / "artifacts")
    assert config["models"]["hf_home"] == str(tmp_path / "artifacts" / "models")


def test_faiss_exact_inner_product_orders_normalized_vectors() -> None:
    vectors = np.asarray([[1, 0], [0, 1], [-1, 0]], dtype=np.float32)
    config = {"faiss_hnsw_threshold": 100, "faiss_ef_search": 128, "faiss_hnsw_m": 32}
    search, stats = build_faiss_index(vectors, config, seed=42)
    scores, indices = search.search(np.asarray([[0.9, 0.1]], dtype=np.float32) / np.linalg.norm([0.9, 0.1]), 2)
    assert search.kind == "flat_ip"
    assert stats["recall_at_20"] == 1.0
    assert indices.tolist() == [[0, 1]]
    assert scores[0, 0] > scores[0, 1]


def _tiny_evaluation_config() -> dict[str, object]:
    return {
        "faiss_hnsw_threshold": 100,
        "faiss_ef_search": 128,
        "faiss_hnsw_m": 32,
        "faiss_recall_queries": 16,
        "neighbor_k": [1, 2],
        "positive_only_k": [1, 2],
        "neighbor_temperatures": [0.05],
        "prior_alpha": [1],
        "category_prior_strength": 2,
        "logistic_c": [1.0],
        "positive_weight_cap": 20,
        "positive_calibration_k": 2,
        "category_calibration_queries": 16,
    }


def test_prediction_api_does_not_accept_query_labels_and_unknown_category_falls_back() -> None:
    vectors = np.asarray([[1, 0], [0.9, 0.1], [0, 1], [0.1, 0.9]], dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    engine = EmbeddingCandidateEngine(
        "synthetic", vectors, np.asarray([1, 0, 0, 1], dtype=np.int8),
        np.asarray(["a", "a", "b", "b"]), np.asarray(["fa", "fb", "fc", "fd"]),
        np.asarray(["A000000001", "A000000002", "A000000003", "A000000004"]),
        np.asarray(["red item", "blue item", "green item", "black item"]),
        _tiny_evaluation_config(), 42,
    )
    assert "query_labels" not in inspect.signature(engine.predict_candidates).parameters
    queries = vectors[[0, 2]]
    categories = np.asarray(["unseen", "b"])
    scores_a, specs_a = engine.predict_candidates(queries, categories)
    hidden_labels = np.asarray([1, 0], dtype=np.int8)
    scores_b, specs_b = engine.predict_candidates(queries, categories)
    assert hidden_labels.tolist() == [1, 0]  # Target labels are not passed into prediction.
    assert specs_a.keys() == specs_b.keys()
    for candidate_id in scores_a:
        np.testing.assert_array_equal(scores_a[candidate_id], scores_b[candidate_id])
        assert np.isfinite(scores_a[candidate_id]).all()


def test_all_negative_model_scores_are_finite_and_no_positive_is_reported() -> None:
    vectors = np.eye(3, dtype=np.float32)
    engine = EmbeddingCandidateEngine(
        "synthetic", vectors, np.zeros(3, dtype=np.int8), np.asarray(["a", "a", "b"]),
        np.asarray(["f1", "f2", "f3"]), np.asarray(["A000000001", "A000000002", "A000000003"]),
        np.asarray(["first thing", "second thing", "third thing"]), _tiny_evaluation_config(), 42,
    )
    scores, specs = engine.predict_candidates(vectors[:1], np.asarray(["new-category"]))
    assert scores
    assert all(np.isfinite(values).all() for values in scores.values())
    assert not any(spec["family"] == "positive_only" for spec in specs.values())


def test_ranking_metrics_handle_k_larger_than_population_and_all_negative_labels() -> None:
    result = compute_metrics(["a", "b"], [0, 0], [0.8, 0.2], ks=(1, 10))
    assert result["average_precision"] is None
    assert result["roc_auc"] is None
    assert result["precision_at_10"] == 0.0
    assert result["lift_at_10"] is None
    assert result["recall_at_10"] is None
    assert result["ndcg_at_10"] is None


def test_positive_ranking_metrics_match_exact_fixture() -> None:
    result = compute_metrics(
        ["A", "B", "C", "D"], [1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1], ks=(2, 4)
    )
    assert result["average_precision"] == pytest.approx(5 / 6)
    assert result["precision_at_2"] == pytest.approx(0.5)
    assert result["lift_at_2"] == pytest.approx(1.0)
    assert result["precision_at_4"] == pytest.approx(0.5)
    assert result["lift_at_4"] == pytest.approx(1.0)


def test_parquet_cache_fingerprint_tracks_order_and_text_content(tmp_path) -> None:
    spec = {"model_id": "test/model", "revision": "a" * 40, "dimension": 3}

    def write(path, asins, titles):
        pq.write_table(pa.table({"asin": asins, "title": titles}), path)

    original = tmp_path / "original.parquet"
    reordered = tmp_path / "reordered.parquet"
    changed = tmp_path / "changed.parquet"
    write(original, ["A000000001", "A000000002"], ["first title", "second title"])
    write(reordered, ["A000000002", "A000000001"], ["second title", "first title"])
    write(changed, ["A000000001", "A000000002"], ["first title", "changed title"])

    fingerprint, count = fingerprint_parquet(original, spec)
    reordered_fingerprint, reordered_count = fingerprint_parquet(reordered, spec)
    changed_fingerprint, changed_count = fingerprint_parquet(changed, spec)
    assert count == reordered_count == changed_count == 2
    assert fingerprint != reordered_fingerprint
    assert fingerprint != changed_fingerprint


def test_prepare_tiny_zip_groups_and_splits_full_manifest(tmp_path) -> None:
    archive = tmp_path / "mini.zip"
    output = tmp_path / "artifacts"
    model_cache = output / "models" / "cached-model"
    smoke_outputs = output / "smoke"
    model_cache.mkdir(parents=True)
    smoke_outputs.mkdir(parents=True)
    (model_cache / "sentinel.txt").write_text("keep", encoding="utf-8")
    (smoke_outputs / "sentinel.txt").write_text("keep", encoding="utf-8")
    columns = ["asin", "title", "imgUrl", "categoryName", "isBestSeller", "boughtInLastMonth"]
    rows = [
        ["A000000001", "Acme Premium Cotton Wireless Bluetooth Headphones", "image-1", "Audio", "1", "12"],
        ["A000000001", "Acme Premium Cotton Wireless Bluetooth Headphones", "", "Audio", "1", "12"],
        ["A000000002", "acme premium cotton wireless bluetooth headphones!", "", "Audio", "0", "0"],
        ["A000000003", "Northstar smart home indoor security camera 1080p Black", "image-3", "", "1", "4"],
        ["A000000004", "Northstar smart home indoor security camera 1080p White", "image-4", "Electronics", "0", "0"],
        ["A000000005", "", "image-5", "Books", "1", "1"],
        ["A000000006", "Conflicting item title has several useful words", "image-6", "Other", "1", "1"],
        ["A000000006", "Conflicting item title has several useful words", "image-6", "Other", "0", "0"],
    ]
    for index in range(30):
        rows.append([
            f"Z{index:09d}",
            f"Unique catalog description family marker productword{index}",
            "" if index == 0 else f"image-{index + 10}",
            "" if index == 0 else f"Category {index % 4}",
            str(index % 2),
            "0",
        ])
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
        import io

        text = io.StringIO(newline="")
        writer = csv.writer(text)
        writer.writerow(columns)
        writer.writerows(rows)
        zipped.writestr("amz_uk_processed_data.csv", text.getvalue())

    config = {
        "source": {
            "archive": str(archive),
            "member": "amz_uk_processed_data.csv",
            "chunk_rows": 5,
            "columns": {
                "asin": "asin", "title": "title", "image": "imgUrl", "category": "categoryName",
                "label": "isBestSeller", "purchase": "boughtInLastMonth",
            },
        },
        "output": {"root": str(output)},
        "experiment": {"seed": 42},
        "data": {
            "sample_fraction": 1.0,
            "train_fraction": 0.7,
            "validation_fraction": 0.15,
            "grouping": {
                "variant_min_tokens": 5, "rare_token_max_frequency": 1000,
                "rare_tokens_per_title": 4, "near_duplicate_block_cap": 100,
                "near_duplicate_sequence_ratio": 0.94, "near_duplicate_token_jaccard": 0.9,
            },
        },
    }
    audit = prepare_or_reuse_dataset(config)
    assert audit["reused"] is False
    assert (model_cache / "sentinel.txt").read_text(encoding="utf-8") == "keep"
    assert (smoke_outputs / "sentinel.txt").read_text(encoding="utf-8") == "keep"
    manifest = pq.read_table(output / "full_manifest.parquet").to_pandas()
    subset = pq.read_table(output / "subset.parquet").to_pandas()

    by_asin = manifest.set_index("asin")
    assert "A000000005" not in by_asin.index  # Missing title is excluded.
    assert "A000000006" not in by_asin.index  # Conflicting duplicate labels are excluded.
    expected_asins = {f"A{index:09d}" for index in range(1, 5)} | {f"Z{index:09d}" for index in range(30)}
    assert set(manifest["asin"]) == expected_asins
    assert by_asin.loc["A000000001", "label"] == 1
    assert by_asin.loc["A000000002", "label"] == 0
    assert by_asin.loc["A000000003", "label"] == 1
    assert by_asin.loc["A000000004", "label"] == 0
    assert int((manifest["asin"] == "A000000001").sum()) == 1
    assert by_asin.loc["A000000001", "family_id"] == by_asin.loc["A000000002", "family_id"]
    assert by_asin.loc["A000000003", "family_id"] == by_asin.loc["A000000004", "family_id"]
    assert by_asin.loc["A000000001", "family_id"] != by_asin.loc["A000000003", "family_id"]
    assert by_asin.loc["A000000003", "category_id"] == "cat-missing"
    assert by_asin.loc["Z000000000", "category_id"] == "cat-missing"  # Missing image and category stay eligible.
    assert set(manifest["asin"]) == set(subset["asin"])
    assert set(subset["selected"]) == {True}
    assert set(subset["label"].astype(int)) == {0, 1}
    assert manifest.groupby("family_id")["split"].nunique().max() == 1
    assert manifest.groupby("normalized_title")["split"].nunique().max() == 1
    assert audit["counts"]["conflicting_asins"] == 1

