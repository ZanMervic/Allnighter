from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from bestseller_discovery.modeling import _candidate_id
from bestseller_discovery.ranking import rank_supplier_csv


def test_supplier_rank_is_label_blind_and_flags_top_k(tmp_path) -> None:
    output_root = tmp_path / "artifacts"
    reference_root = output_root / "selection" / "train_references"
    reference_root.mkdir(parents=True)
    train = pa.table({
        "asin": ["B000000001", "B000000002", "B000000003", "B000000004"],
        "title": [
            "alpha beta gamma delta widget", "alpha beta gamma delta device",
            "alpha beta epsilon zeta tool", "alpha beta epsilon zeta gadget",
        ],
        "category_id": ["cat-a", "cat-a", "cat-b", "cat-b"],
        "family_id": ["f1", "f2", "f3", "f4"],
        "label": np.asarray([1, 0, 1, 0], dtype=np.int8),
    })
    pq.write_table(train, reference_root / "train_products.parquet")
    params = {"k": 1}
    candidate_id = _candidate_id("tfidf", "neighbor_prevalence", params)
    lock = {
        "global_winner": {
            "candidate_id": candidate_id, "model": "tfidf", "family": "neighbor_prevalence", "params": params,
        },
        "evidence_model": "minilm",
    }
    (output_root / "selection_lock.json").write_text(json.dumps(lock), encoding="utf-8")
    config = {
        "output": {"root": str(output_root)},
        "models": {"models": [{"name": "minilm"}]},
        "experiment": {"seed": 42},
        "evaluation": {
            "neighbor_k": [1, 2], "neighbor_temperatures": [0.05], "prior_alpha": [1],
            "category_prior_strength": 20, "tfidf_max_features": 100,
            "tfidf_batch_size": 8, "rank_top_k": 1,
        },
    }
    input_a = tmp_path / "supplier_a.csv"
    input_b = tmp_path / "supplier_b.csv"
    pd.DataFrame({
        "product_id": ["S1", "S2"], "title": ["alpha beta gamma delta widget", "alpha beta gamma delta widget"],
        "category_id": ["unseen", "unseen"], "isBestSeller": ["0", "0"],
    }).to_csv(input_a, index=False)
    pd.DataFrame({
        "product_id": ["S1", "S2"], "title": ["alpha beta gamma delta widget", "alpha beta gamma delta widget"],
        "category_id": ["unseen", "unseen"], "isBestSeller": ["1", "1"],
    }).to_csv(input_b, index=False)

    result_a = rank_supplier_csv(config, input_a, tmp_path / "ranked_a.csv", top_k=1, neighbors=2)
    result_b = rank_supplier_csv(config, input_b, tmp_path / "ranked_b.csv", top_k=1, neighbors=2)
    ranked_a = pd.read_csv(tmp_path / "ranked_a.csv")
    ranked_b = pd.read_csv(tmp_path / "ranked_b.csv")
    np.testing.assert_array_equal(ranked_a["discovery_score"], ranked_b["discovery_score"])
    assert int(ranked_a["recommended_top_k"].sum()) == 1
    assert "isBestSeller" not in ranked_a.columns
    assert result_a["query_labels_used"] is False
    assert result_b["query_labels_used"] is False
    assert all(len(value.split(" | ")) == 2 for value in ranked_a["nearest_bestseller_ids"])
