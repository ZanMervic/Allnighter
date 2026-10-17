"""Bounded, train-only runtime calibration for finite training/evaluation budgets."""

from __future__ import annotations

import random
import time
from typing import Any

import numpy as np


def estimate_evaluation_reserve(
    *,
    cohort_rows: int,
    train_rows: int,
    validation_rows: int,
    test_rows: int,
    model_passes: int,
    encoder_rows_per_second: float | None,
    faiss_sample_references: int,
    faiss_build_seconds: float,
    faiss_sample_queries: int,
    faiss_search_seconds: float,
    configured_reserve_seconds: float,
    model_engines: int = 1,
    safety_factor: float = 1.5,
    fixed_margin_seconds: float = 60.0,
    candidate_count: int = 32,
) -> dict[str, Any]:
    """Estimate evaluation wall time from observed bounded samples, then add margin."""
    rows_per_second = max(0.0, float(encoder_rows_per_second or 0.0))
    embedding_seconds = (cohort_rows * model_passes / rows_per_second) if rows_per_second else 0.0
    index_seconds_per_reference = (
        max(0.0, faiss_build_seconds) / faiss_sample_references if faiss_sample_references > 0 else 0.0
    )
    # Candidate engines build all, positive, negative, and category indexes; total indexed rows are
    # approximately 2.5x the training references when category indexes are included.
    index_seconds = index_seconds_per_reference * train_rows * 2.5 * max(1, int(model_engines))
    search_seconds_per_query = max(0.0, faiss_search_seconds) / faiss_sample_queries if faiss_sample_queries > 0 else 0.0
    # The calibration index is deliberately small and exact. Extrapolate flat-search work to the
    # full training reference count, then allow extra time for larger-index overhead/HNSW builds.
    sample_reference_count = max(1, int(faiss_sample_references))
    query_reference_scale = max(1.0, float(train_rows) / sample_reference_count)
    query_index_overhead_factor = 1.5
    query_seconds = (
        search_seconds_per_query * (validation_rows + test_rows) * 3.0
        * max(1, int(model_engines)) * query_reference_scale * query_index_overhead_factor
    )
    # Score assembly and metric tables scale by rows and locked candidate count; this small fixed
    # per-cell allowance is intentionally covered by the safety margin as well.
    score_assembly_seconds = (validation_rows + test_rows) * max(1, candidate_count) * 2e-6
    raw_estimate = embedding_seconds + index_seconds + query_seconds + score_assembly_seconds
    reserve = max(
        max(0.0, float(configured_reserve_seconds)),
        raw_estimate * max(1.0, float(safety_factor)) + max(0.0, float(fixed_margin_seconds)),
    )
    return {
        "estimated_embedding_seconds": embedding_seconds,
        "estimated_faiss_index_seconds": index_seconds,
        "estimated_faiss_query_seconds": query_seconds,
        "faiss_query_reference_scale": query_reference_scale,
        "faiss_query_index_overhead_factor": query_index_overhead_factor,
        "estimated_score_assembly_seconds": score_assembly_seconds,
        "raw_evaluation_estimate_seconds": raw_estimate,
        "safety_factor": max(1.0, float(safety_factor)),
        "fixed_margin_seconds": max(0.0, float(fixed_margin_seconds)),
        "configured_reserve_seconds": max(0.0, float(configured_reserve_seconds)),
        "evaluation_reserve_seconds": reserve,
        "reserve_source": "measured_samples_with_margin" if reserve > configured_reserve_seconds else "configured_minimum",
    }


def _synchronize(torch: Any, device: Any) -> None:
    if getattr(device, "type", str(device).split(":", 1)[0]) == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _rng_snapshot(torch: Any) -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state().clone(),
        "cuda": [state.clone() for state in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else None,
    }


def _restore_rng(torch: Any, state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def calibrate_runtime(
    *,
    encoder: Any | None,
    head: Any,
    train_texts: list[str] | np.ndarray,
    train_labels: Any,
    train_vectors: Any | None,
    model_spec: dict[str, Any],
    training_config: dict[str, Any],
    evaluation_config: dict[str, Any],
    cohort_rows: int,
    train_rows: int,
    validation_rows: int,
    test_rows: int,
    model_passes: int,
    model_engines: int,
    configured_reserve_seconds: float,
) -> dict[str, Any]:
    """Measure inference, FAISS, and one restored train-only update without changing model/RNG state."""
    import torch

    from .retrieval import build_faiss_index
    from .training import encode_text_batch, encode_texts

    started = time.perf_counter()
    device = next(head.parameters()).device
    _synchronize(torch, device)
    rng = _rng_snapshot(torch)
    encoder_parameters = [] if encoder is None else [(name, parameter) for name, parameter in encoder.named_parameters() if parameter.requires_grad]
    trainable_parameters = encoder_parameters + [(f"head.{name}", parameter) for name, parameter in head.named_parameters() if parameter.requires_grad]
    parameter_snapshot = {name: parameter.detach().clone() for name, parameter in trainable_parameters}
    module_states = []
    if encoder is not None:
        module_states.extend((module, bool(module.training)) for module in encoder.modules())
    module_states.extend((module, bool(module.training)) for module in head.modules())
    sample_count = min(16, len(train_texts))
    if not sample_count:
        raise ValueError("Runtime calibration requires at least one train-only title.")
    titles = [str(title) for title in np.asarray(train_texts, dtype=object)[:sample_count]]
    dimension = int(model_spec["dimension"])
    max_seq_length = int(training_config.get("max_seq_length", 96))
    prompt_text = str(model_spec.get("prompt_text", ""))
    inference_rows_per_second: float | None = None
    inference_vectors: np.ndarray
    inference_seconds = 0.0
    inference_batch_size = min(max(1, int(training_config.get("micro_batch_size", 4))), sample_count)
    peak_allocated = 0
    peak_reserved = 0
    using_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    if using_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    try:
        if encoder is not None:
            encode_started = time.perf_counter()
            inference_vectors = encode_texts(
                encoder, titles, prompt_text=prompt_text, dimension=dimension,
                max_seq_length=max_seq_length, batch_size=inference_batch_size,
            )
            _synchronize(torch, device)
            inference_seconds = max(1e-9, time.perf_counter() - encode_started)
            inference_rows_per_second = sample_count / inference_seconds
        else:
            if train_vectors is None:
                raise ValueError("Frozen-head runtime calibration requires cached train vectors.")
            inference_vectors = np.asarray(train_vectors[:sample_count], dtype=np.float32)
            if inference_vectors.shape != (sample_count, dimension) or not np.isfinite(inference_vectors).all():
                raise ValueError("Calibration vectors are invalid or misaligned.")

        sample_references = min(4096, max(1, int(train_rows)))
        reference_vectors = np.ascontiguousarray(
            np.resize(inference_vectors, (sample_references, dimension)), dtype=np.float32,
        )
        reference_vectors /= np.maximum(np.linalg.norm(reference_vectors, axis=1, keepdims=True), 1e-12)
        index, index_stats = build_faiss_index(reference_vectors, evaluation_config, allow_hnsw=False)
        sample_queries = min(128, max(1, int(validation_rows) + int(test_rows)))
        query_vectors = np.ascontiguousarray(
            np.resize(inference_vectors, (sample_queries, dimension)), dtype=np.float32,
        )
        query_vectors /= np.maximum(np.linalg.norm(query_vectors, axis=1, keepdims=True), 1e-12)
        _synchronize(torch, device)
        search_k = min(20, sample_references)
        index.search(query_vectors, search_k)  # warm up before collecting bounded timings
        search_timings: list[float] = []
        for _ in range(3):
            _synchronize(torch, device)
            search_started = time.perf_counter()
            index.search(query_vectors, search_k)
            _synchronize(torch, device)
            search_timings.append(max(1e-9, time.perf_counter() - search_started))
        faiss_search_seconds = float(np.median(search_timings))

        batch_size = min(max(1, int(training_config.get("micro_batch_size", 4))), len(train_texts))
        labels = np.asarray(train_labels, dtype=np.float32)[:batch_size]
        if encoder is None:
            batch_vectors = torch.as_tensor(np.asarray(train_vectors[:batch_size], dtype=np.float32), device=device)
        else:
            batch_vectors = None
        if encoder is not None:
            encoder.train()
        head.train()
        parameter_groups = []
        if encoder_parameters:
            parameter_groups.append({"params": [parameter for _, parameter in encoder_parameters], "lr": float(training_config.get("adapter_learning_rate", 1e-4))})
        head_parameters = [parameter for parameter in head.parameters() if parameter.requires_grad]
        parameter_groups.append({"params": head_parameters, "lr": float(training_config.get("head_learning_rate", 3e-4))})
        optimizer = torch.optim.AdamW(parameter_groups, weight_decay=float(training_config.get("weight_decay", 0.01)))
        configured_weight = training_config.get("positive_weight", "sqrt")
        if configured_weight == "sqrt":
            positives = float(np.sum(np.asarray(train_labels, dtype=np.float64)))
            weight = min(float(training_config.get("positive_weight_cap", 20.0)), float(np.sqrt(max(0.0, len(train_labels) - positives) / max(1.0, positives))))
        else:
            weight = float(configured_weight)
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([weight], dtype=torch.float32, device=device))
        optimizer.zero_grad(set_to_none=True)
        step_started = time.perf_counter()
        if encoder is not None:
            vectors = encode_text_batch(encoder, titles[:batch_size], prompt_text=prompt_text, dimension=dimension, max_seq_length=max_seq_length)
        else:
            vectors = batch_vectors
        logits = head(vectors.float()).reshape(-1)
        labels_tensor = torch.as_tensor(labels, dtype=torch.float32, device=device)
        loss = criterion(logits, labels_tensor)
        if not torch.isfinite(loss):
            raise FloatingPointError("Runtime calibration produced non-finite BCE loss.")
        loss.backward()
        _synchronize(torch, device)
        optimizer.step()
        _synchronize(torch, device)
        training_update_seconds = max(1e-9, time.perf_counter() - step_started)
        if using_cuda:
            peak_allocated = int(torch.cuda.max_memory_allocated(device))
            peak_reserved = int(torch.cuda.max_memory_reserved(device))
        del optimizer
    finally:
        with torch.no_grad():
            for name, parameter in trainable_parameters:
                parameter.copy_(parameter_snapshot[name])
        for parameter in [parameter for _, parameter in trainable_parameters]:
            parameter.grad = None
        for module, was_training in module_states:
            module.training = was_training
        _restore_rng(torch, rng)

    estimate = estimate_evaluation_reserve(
        cohort_rows=int(cohort_rows), train_rows=int(train_rows), validation_rows=int(validation_rows), test_rows=int(test_rows),
        model_passes=int(model_passes), model_engines=int(model_engines), encoder_rows_per_second=inference_rows_per_second,
        faiss_sample_references=sample_references, faiss_build_seconds=float(index_stats["build_seconds"]),
        faiss_sample_queries=len(query_vectors), faiss_search_seconds=faiss_search_seconds,
        configured_reserve_seconds=configured_reserve_seconds,
        safety_factor=float(training_config.get("evaluation_safety_factor", 1.5)),
        fixed_margin_seconds=float(training_config.get("evaluation_fixed_margin_seconds", 60.0)),
        candidate_count=int(evaluation_config.get("candidate_limit_for_budget", 32)),
    )
    _synchronize(torch, device)
    return {
        **estimate,
        "calibration_seconds": time.perf_counter() - started,
        "encoder_inference_seconds": inference_seconds,
        "encoder_calibration_rows": sample_count if encoder is not None else 0,
        "encoder_calibration_batch_size": inference_batch_size if encoder is not None else 0,
        "encoder_rows_per_second": inference_rows_per_second,
        "train_update_seconds": training_update_seconds,
        "train_update_examples": batch_size,
        "faiss_sample_references": sample_references,
        "faiss_sample_queries": len(query_vectors),
        "faiss_sample_index": index_stats["kind"],
        "faiss_sample_build_seconds": float(index_stats["build_seconds"]),
        "faiss_sample_search_seconds": faiss_search_seconds,
        "faiss_search_timing_repetitions": len(search_timings),
        "peak_cuda_memory_allocated_bytes": peak_allocated,
        "peak_cuda_memory_reserved_bytes": peak_reserved,
        "device": str(device),
        "state_restored": True,
    }
