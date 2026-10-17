from __future__ import annotations

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from bestseller_discovery.embeddings import fingerprint_parquet
from bestseller_discovery.training import adapter_sha256, train_bce_head
from bestseller_discovery.evaluation import _labels_for_split
from bestseller_discovery.workflow import _cohort, _persist_run_cohort


def _vectors(labels: np.ndarray, offset: float = 0.0) -> np.ndarray:
    direction = np.where(labels[:, None] == 1, np.asarray([[1.0, 0.12]]), np.asarray([[-1.0, 0.12]]))
    values = direction.astype(np.float32)
    values[:, 1] += offset
    return values / np.linalg.norm(values, axis=1, keepdims=True)


def _training_fixture(tmp_path, *, max_steps: int = 6):
    train_y = np.asarray([1, 0] * 12, dtype=np.int8)
    validation_y = np.asarray([1, 0] * 5, dtype=np.int8)
    config = {
        "experiment": {"seed": 7},
        "training": {
            "max_steps": max_steps, "max_epochs": 20, "micro_batch_size": 4,
            "gradient_accumulation_steps": 2, "adapter_learning_rate": 0.01,
            "head_learning_rate": 0.1, "weight_decay": 0.0, "warmup_fraction": 0.0,
            "positive_weight": "sqrt", "positive_weight_cap": 20,
            "gradient_clip_norm": 1.0, "validation_interval_steps": 1,
            "checkpoint_interval_steps": 1, "early_stopping_patience": 20,
            "evaluation_batch_size": 4, "include_initial_checkpoint": True,
        },
    }
    model_spec = {"name": "tiny", "model_id": "offline/tiny", "revision": "a" * 40, "dimension": 2}
    train_ids = np.asarray([f"T{i:010d}" for i in range(len(train_y))])
    validation_ids = np.asarray([f"V{i:010d}" for i in range(len(validation_y))])
    train_families = np.asarray([f"train-family-{i}" for i in range(len(train_y))])
    validation_families = np.asarray([f"validation-family-{i}" for i in range(len(validation_y))])
    head = torch.nn.Linear(2, 1, dtype=torch.float32)
    return {
        "encoder": None, "head": head,
        "train_texts": [f"train product {i}" for i in range(len(train_y))],
        "train_labels": train_y, "train_ids": train_ids, "train_families": train_families,
        "validation_texts": [f"validation product {i}" for i in range(len(validation_y))],
        "validation_labels": validation_y, "validation_ids": validation_ids,
        "validation_families": validation_families,
        "model_spec": model_spec, "config": config,
        "train_vectors": _vectors(train_y), "validation_vectors": _vectors(validation_y, 0.03),
        "run_dir": tmp_path / "tiny-run",
    }


def test_frozen_bce_training_uses_weighted_loss_and_reduces_loss(tmp_path):
    fixture = _training_fixture(tmp_path)
    result = train_bce_head(**fixture)
    records = [json.loads(line) for line in (fixture["run_dir"] / "training_metrics.jsonl").read_text().splitlines()]
    assert result["status"] == "completed"
    assert result["positive_weight"] == pytest.approx(1.0)
    assert result["examples_seen"] > 0
    assert records[-1]["train_loss"] < records[0]["train_loss"]
    assert (fixture["run_dir"] / "checkpoints" / "best" / "head.safetensors").is_file()
    assert (fixture["run_dir"] / "checkpoints" / "latest" / "training_state.pt").is_file()


def test_positive_weight_changes_bce_loss_by_expected_factor(tmp_path):
    fixture = _training_fixture(tmp_path, max_steps=1)
    fixture["train_labels"] = fixture["train_labels"][:2]
    fixture["train_ids"] = fixture["train_ids"][:2]
    fixture["train_families"] = fixture["train_families"][:2]
    fixture["train_texts"] = fixture["train_texts"][:2]
    fixture["train_vectors"] = fixture["train_vectors"][:2]
    fixture["validation_labels"] = fixture["validation_labels"][:2]
    fixture["validation_ids"] = fixture["validation_ids"][:2]
    fixture["validation_families"] = fixture["validation_families"][:2]
    fixture["validation_texts"] = fixture["validation_texts"][:2]
    fixture["validation_vectors"] = fixture["validation_vectors"][:2]
    training = fixture["config"]["training"]
    training.update({
        "micro_batch_size": 2, "gradient_accumulation_steps": 1,
        "positive_weight": 4.0, "head_learning_rate": 0.0,
    })
    with torch.no_grad():
        fixture["head"].weight.zero_()
        fixture["head"].bias.zero_()
    result = train_bce_head(**fixture)
    record = json.loads((fixture["run_dir"] / "training_metrics.jsonl").read_text().splitlines()[0])
    assert result["positive_weight"] == pytest.approx(4.0)
    assert record["train_loss"] == pytest.approx(2.5 * np.log(2.0), rel=1e-6)


def test_resume_restores_optimizer_scheduler_rng_and_update_cursor(tmp_path, monkeypatch):
    fixture = _training_fixture(tmp_path, max_steps=2)
    import bestseller_discovery.training as training

    ticks = iter([0.0, 2.0])
    monkeypatch.setattr(training.time, "monotonic", lambda: next(ticks, 2.0))
    first = train_bce_head(**fixture, deadline_monotonic=1.0)
    assert first["status"] == "budget_exhausted"
    assert first["steps"] == 1
    resumed_fixture = _training_fixture(tmp_path, max_steps=2)
    resumed_fixture["run_dir"] = fixture["run_dir"]
    resumed = train_bce_head(**resumed_fixture, resume=True)
    assert resumed["resumed"] is True
    assert resumed["steps"] == 2
    assert resumed["examples_seen"] > first["examples_seen"]
    assert resumed["elapsed_seconds"] >= first["elapsed_seconds"]
    assert resumed["session_elapsed_seconds"] > 0
    assert resumed["elapsed_seconds"] > resumed["session_elapsed_seconds"]
    assert resumed["optimizer_steps_per_second"] == pytest.approx(
        resumed["steps"] / resumed["elapsed_seconds"], rel=1e-6,
    )
    assert resumed["examples_per_second"] == pytest.approx(
        resumed["examples_seen"] / resumed["elapsed_seconds"], rel=1e-6,
    )
    metadata = json.loads((fixture["run_dir"] / "checkpoints" / "latest" / "metadata.json").read_text())
    assert metadata["step"] == 2
    assert metadata["cumulative_elapsed_seconds"] == pytest.approx(resumed["elapsed_seconds"], rel=1e-6)


def test_adapter_fingerprint_tracks_saved_file_contents(tmp_path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text('{"r":8}', encoding="utf-8")
    (adapter / "adapter_model.safetensors").write_bytes(b"adapter-one")
    first = adapter_sha256(adapter)
    (adapter / "adapter_model.safetensors").write_bytes(b"adapter-two")
    assert adapter_sha256(adapter) != first


def test_adapter_content_is_part_of_embedding_cache_fingerprint(tmp_path):
    parquet = tmp_path / "titles.parquet"
    pq.write_table(pa.table({"asin": ["A1", "A2"], "title": ["first title", "second title"]}), parquet)
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text('{"r":8}', encoding="utf-8")
    weights = adapter / "adapter_model.safetensors"
    weights.write_bytes(b"weights-a")
    spec = {
        "name": "tiny-lora", "model_id": "offline/tiny", "revision": "b" * 40,
        "dimension": 2, "max_seq_length": 96, "preprocessing_version": "test-v1",
        "adapter_path": str(adapter),
    }
    before, _ = fingerprint_parquet(parquet, spec)
    weights.write_bytes(b"weights-b")
    after, _ = fingerprint_parquet(parquet, spec)
    assert before != after


def test_training_cohort_caps_whole_families_without_split_overlap(tmp_path):
    rows = []
    for split in ("train", "validation", "test"):
        for family_index in range(5):
            family = f"{split}-{family_index}"
            for variant in range(2):
                rows.append({
                    "asin": f"{split[0]}{family_index:03d}{variant}",
                    "title": f"product {family} variant {variant}",
                    "label": int(family_index % 2 == 0),
                    "category_id": "cat-a" if family_index % 2 else "cat-b",
                    "family_id": family, "split": split,
                })
    path = tmp_path / "subset.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    config = {"output": {"root": str(tmp_path)}, "experiment": {"seed": 7}}
    cohorts, summary = _cohort(
        config,
        max_families={"train": None, "validation": None, "test": None},
        max_rows={"train": 3, "validation": 3, "test": 3},
    )
    for split, data in cohorts.items():
        family_counts = np.unique(data["family_id"], return_counts=True)[1]
        assert np.all(family_counts == 2)
        assert len(data["asin"]) in (2, 4)
        assert summary["splits"][split]["selection"].startswith("sha256")
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        assert set(cohorts[left]["family_id"]).isdisjoint(cohorts[right]["family_id"])
    assert "label" not in cohorts["test"]
    assert summary["splits"]["test"]["test_labels_loaded"] is False


def test_frozen_cohort_keeps_test_labels_null_and_loads_only_expected_labels_after_lock(tmp_path):
    source_root = tmp_path / "source"
    source_root.mkdir()
    rows = [
        {"asin": "TR1", "title": "train one", "normalized_title": "train one", "category_id": "c1", "family_id": "train-family", "split": "train", "selected": True, "label": 1},
        {"asin": "TR0", "title": "train zero", "normalized_title": "train zero", "category_id": "c1", "family_id": "train-family-0", "split": "train", "selected": True, "label": 0},
        {"asin": "VA1", "title": "validation one", "normalized_title": "validation one", "category_id": "c1", "family_id": "validation-family", "split": "validation", "selected": True, "label": 1},
        {"asin": "VA0", "title": "validation zero", "normalized_title": "validation zero", "category_id": "c1", "family_id": "validation-family-0", "split": "validation", "selected": True, "label": 0},
        {"asin": "TE1", "title": "test one", "normalized_title": "test one", "category_id": "c1", "family_id": "test-family", "split": "test", "selected": True, "label": 1},
        {"asin": "TE0", "title": "test zero", "normalized_title": "test zero", "category_id": "c1", "family_id": "test-family-0", "split": "test", "selected": True, "label": 0},
    ]
    source_subset = source_root / "subset.parquet"
    pq.write_table(pa.Table.from_pylist(rows), source_subset)
    source_config = {"output": {"root": str(source_root)}}
    cohorts = {}
    for split in ("train", "validation", "test"):
        selected = [row for row in rows if row["split"] == split]
        cohorts[split] = {
            key: np.asarray([row[key] for row in selected])
            for key in ("asin", "title", "normalized_title", "category_id", "family_id")
        }
        if split != "test":
            cohorts[split]["label"] = np.asarray([row["label"] for row in selected], dtype=np.int8)
    frozen, _ = _persist_run_cohort(source_config, tmp_path / "run", cohorts)
    frozen_table = pq.read_table(frozen, columns=["asin", "split", "label"])
    frozen_rows = frozen_table.to_pylist()
    assert [row["label"] for row in frozen_rows if row["split"] == "test"] == [None, None]
    aligned = _labels_for_split(frozen, np.asarray(["TE0", "TE1"]), "test", label_source_path=source_subset)
    assert aligned.tolist() == [0, 1]
