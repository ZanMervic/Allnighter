from __future__ import annotations

import json
import numpy as np
import torch
from pathlib import Path

from bestseller_discovery.budget import calibrate_runtime, estimate_evaluation_reserve
from bestseller_discovery.workflow import _assert_evaluation_identity, _missing_required_checkpoints


class _TinySentenceEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = torch.nn.Linear(3, 2)
        self.max_seq_length = 32

    def preprocess(self, titles, prompt=None):
        values = []
        for title in titles:
            text = f"{prompt or ''}{title}"
            values.append([len(text), len(text.split()), sum(map(ord, text)) % 31])
        return {"features": torch.tensor(values, dtype=torch.float32)}

    def forward(self, features):
        return {"sentence_embedding": self.projection(features["features"])}


def test_budget_estimate_uses_observed_costs_safety_margin_and_configured_minimum():
    estimate = estimate_evaluation_reserve(
        cohort_rows=100, train_rows=60, validation_rows=20, test_rows=20,
        model_passes=2, encoder_rows_per_second=10.0,
        faiss_sample_references=10, faiss_build_seconds=0.1,
        faiss_sample_queries=4, faiss_search_seconds=0.2,
        configured_reserve_seconds=5.0, safety_factor=2.0,
        fixed_margin_seconds=10.0,
    )
    assert estimate["estimated_embedding_seconds"] == 20.0
    assert estimate["raw_evaluation_estimate_seconds"] > 27.0
    assert estimate["evaluation_reserve_seconds"] == estimate["raw_evaluation_estimate_seconds"] * 2.0 + 10.0
    assert estimate["reserve_source"] == "measured_samples_with_margin"
    assert estimate["faiss_query_reference_scale"] == 6.0
    assert estimate["faiss_query_index_overhead_factor"] == 1.5
    bounded = estimate_evaluation_reserve(
        cohort_rows=100, train_rows=60, validation_rows=20, test_rows=20,
        model_passes=0, encoder_rows_per_second=None,
        faiss_sample_references=0, faiss_build_seconds=0,
        faiss_sample_queries=0, faiss_search_seconds=0,
        configured_reserve_seconds=900,
    )
    assert bounded["evaluation_reserve_seconds"] == 900
    assert bounded["reserve_source"] == "configured_minimum"


def test_runtime_calibration_restores_encoder_head_and_rng_state():
    encoder = _TinySentenceEncoder()
    head = torch.nn.Linear(2, 1)
    encoder.train()
    head.train()
    encoder_before = {name: value.detach().clone() for name, value in encoder.named_parameters()}
    head_before = {name: value.detach().clone() for name, value in head.named_parameters()}
    torch_rng_before = torch.get_rng_state().clone()
    numpy_rng_before = np.random.get_state()
    result = calibrate_runtime(
        encoder=encoder, head=head,
        train_texts=[f"toy listing {index}" for index in range(8)],
        train_labels=np.asarray([0, 1] * 4, dtype=np.int8), train_vectors=None,
        model_spec={"name": "tiny", "dimension": 2, "prompt_text": ""},
        training_config={
            "micro_batch_size": 2, "gradient_accumulation_steps": 1,
            "adapter_learning_rate": 1e-3, "head_learning_rate": 1e-3,
            "weight_decay": 0.0, "positive_weight": "sqrt",
        },
        evaluation_config={"faiss_hnsw_threshold": 10000, "faiss_ef_search": 128, "faiss_hnsw_m": 32},
        cohort_rows=16, train_rows=8, validation_rows=4, test_rows=4,
        model_passes=2, model_engines=2, configured_reserve_seconds=0,
    )
    assert result["state_restored"] is True
    assert result["train_update_seconds"] > 0
    assert result["encoder_calibration_batch_size"] == 2
    assert result["faiss_sample_references"] == 8  # min(4,096, train rows)
    assert result["faiss_search_timing_repetitions"] == 3
    assert result["evaluation_reserve_seconds"] >= result["configured_reserve_seconds"]
    assert encoder.training is True and head.training is True
    for name, value in encoder.named_parameters():
        assert torch.equal(value, encoder_before[name])
        assert value.grad is None
    for name, value in head.named_parameters():
        assert torch.equal(value, head_before[name])
        assert value.grad is None
    assert torch.equal(torch.get_rng_state(), torch_rng_before)
    after_state = np.random.get_state()
    assert after_state[0] == numpy_rng_before[0]
    assert np.array_equal(after_state[1], numpy_rng_before[1])


def test_evaluation_identity_refreshes_only_before_lock_and_refuses_after_lock(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    (prepared / "subset.parquet").write_bytes(b"frozen-cohort")
    evaluation_root = run / "evaluation"
    evaluation_root.mkdir()
    config = {
        "prepared_data_root": str(prepared),
        "models": {"models": [{"name": "tiny", "model_id": "toy", "revision": "r1", "dimension": 2}]},
        "evaluation": {"supervised_heads": {}, "parameter": 1},
        "output": {"root": str(evaluation_root)},
    }
    metadata = {"run_dir": str(run), "cohort_lineage": {"original_subset_sha256": "source-hash"}}
    _assert_evaluation_identity(run, config, metadata)
    config["evaluation"]["parameter"] = 2
    _assert_evaluation_identity(run, config, metadata)
    (evaluation_root / "selection_lock.json").write_text("{}", encoding="utf-8")
    config["evaluation"]["parameter"] = 3
    try:
        _assert_evaluation_identity(run, config, metadata)
    except ValueError as error:
        assert "changed after evaluation was locked" in str(error)
    else:
        raise AssertionError("Locked evaluation identity accepted changed scoring settings.")


def test_required_lora_checkpoint_presence_and_presets_are_well_formed(tmp_path):
    missing = _missing_required_checkpoints(tmp_path, {"method": "lora_bce", "model_names": ["tiny"]})
    assert missing == ["tiny"]
    best = tmp_path / "models" / "tiny" / "checkpoints" / "best"
    adapter = best / "adapter"
    adapter.mkdir(parents=True)
    (best / "head.safetensors").write_bytes(b"head")
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    (adapter / "adapter_model.safetensors").write_bytes(b"adapter")
    assert _missing_required_checkpoints(tmp_path, {"method": "lora_bce", "model_names": ["tiny"]}) == []

    preset_dir = Path(__file__).resolve().parents[1] / "configs" / "presets"
    presets = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(preset_dir.glob("*.json"))]
    assert {preset["name"] for preset in presets} == {"smoke", "2h", "5h", "24h"}
    for preset in presets:
        assert preset["run"]["max_runtime_seconds"] > 0
        assert preset["training"]["max_steps"] > 0
        assert preset["training"]["lora_rank"] in (8, 16)

