"""Pinned SentenceTransformer loading and resumable float32 embedding caches."""

from __future__ import annotations

import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Iterable

from .io_utils import atomic_write_json, ensure_directory


def assert_cache_compatible(stored: dict[str, Any], expected: dict[str, Any]) -> None:
    mismatches = [key for key, value in expected.items() if stored.get(key) != value]
    if mismatches:
        details = ", ".join(f"{key}: stored={stored.get(key)!r}, expected={expected[key]!r}" for key in mismatches)
        raise ValueError(f"Embedding cache metadata does not match this run ({details}).")


def normalize_vectors(vectors: Any, dimension: int | None = None) -> Any:
    import numpy as np

    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError(f"Expected a two-dimensional embedding matrix, got shape {matrix.shape}.")
    if dimension is not None:
        if matrix.shape[1] < dimension:
            raise ValueError(f"Model returned {matrix.shape[1]} dimensions; requested truncate dimension {dimension}.")
        matrix = matrix[:, :dimension]
    if not np.isfinite(matrix).all():
        raise ValueError("Embedding matrix contains NaN or infinite values.")
    norms = np.linalg.norm(matrix, axis=1)
    invalid = np.flatnonzero(~np.isfinite(norms) | (norms <= 1e-12))
    if invalid.size:
        raise ValueError(f"Embedding matrix contains {invalid.size} zero or invalid vectors; first row index is {int(invalid[0])}.")
    return np.ascontiguousarray(matrix / norms[:, None], dtype=np.float32)


def _validate_cached_vectors(matrix: Any, row_count: int, dimension: int, chunk_rows: int = 8192) -> None:
    """Check a completed/persisted cache in bounded memory chunks."""
    import numpy as np

    for start in range(0, row_count, chunk_rows):
        block = np.asarray(matrix[start : min(start + chunk_rows, row_count)], dtype=np.float32)
        if not np.isfinite(block).all():
            raise ValueError(f"Embedding cache contains NaN or infinite values in rows {start}:{start + len(block)}.")
        norms = np.linalg.norm(block, axis=1)
        invalid = np.flatnonzero(~np.isfinite(norms) | (norms <= 1e-12) | (np.abs(norms - 1.0) > 2e-3))
        if invalid.size:
            row = start + int(invalid[0])
            raise ValueError(f"Embedding cache contains a zero or non-unit vector at row {row}.")


def fingerprint_parquet(parquet_path: str | Path, model_spec: dict[str, Any]) -> tuple[str, int]:
    import pyarrow.parquet as pq

    from .training import adapter_sha256

    digest = hashlib.sha256()
    count = 0
    parquet = pq.ParquetFile(parquet_path)
    for batch in parquet.iter_batches(columns=["asin", "title"], batch_size=8192):
        asin_values = batch.column(0).to_pylist()
        title_values = batch.column(1).to_pylist()
        for asin, title in zip(asin_values, title_values):
            for value in (asin or "", title or ""):
                encoded = value.encode("utf-8")
                digest.update(len(encoded).to_bytes(8, "little"))
                digest.update(encoded)
            count += 1
    config_payload = {
            "model_id": model_spec["model_id"],
            "revision": model_spec["revision"],
            "prompt_name": model_spec.get("prompt_name"),
            "prompt_text": model_spec.get("prompt_text", ""),
            "dimension": int(model_spec["dimension"]),
            "symmetric_prompt": True,
        }
    # Keep the original frozen-model fingerprint stable. Add identity inputs only for
    # model specs that opt into the extended preprocessing/adapter path.
    for key in ("max_seq_length", "preprocessing_version"):
        if key in model_spec:
            config_payload[key] = model_spec[key]
    adapter_path = model_spec.get("adapter_path")
    if adapter_path:
        actual_adapter_hash = adapter_sha256(adapter_path)
        expected_adapter_hash = model_spec.get("adapter_sha256")
        if expected_adapter_hash and str(expected_adapter_hash) != actual_adapter_hash:
            raise ValueError("Saved adapter contents changed after the model spec was fingerprinted.")
        config_payload["adapter_sha256"] = actual_adapter_hash
    config_bytes = json.dumps(config_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest.update(len(config_bytes).to_bytes(8, "little"))
    digest.update(config_bytes)
    return digest.hexdigest(), count


def _resolve_device(model_spec: dict[str, Any], config: dict[str, Any]) -> str:
    import torch

    device_setting = str(config["models"].get("device", "cpu"))
    if device_setting == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif device_setting == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested in config, but CUDA is unavailable.")
    else:
        device = device_setting
    return device


def _load_sentence_transformer(model_spec: dict[str, Any], config: dict[str, Any]) -> Any:
    import torch
    from sentence_transformers import SentenceTransformer

    revision = str(model_spec.get("revision", ""))
    if len(revision) != 40 or any(char not in "0123456789abcdef" for char in revision.lower()):
        raise ValueError(f"Model {model_spec['name']} must use an immutable 40-character commit revision.")
    device = _resolve_device(model_spec, config)
    kwargs: dict[str, Any] = {"revision": revision, "device": device}
    prompt_name = model_spec.get("prompt_name")
    if prompt_name:
        kwargs["prompts"] = {prompt_name: model_spec.get("prompt_text", "")}
        kwargs["default_prompt_name"] = prompt_name
    if model_spec["model_id"] == "google/embeddinggemma-2":
        dtype = torch.bfloat16 if device.startswith("cuda") and torch.cuda.is_bf16_supported() else torch.float32
        kwargs["model_kwargs"] = {"torch_dtype": dtype}
        kwargs["config_kwargs"] = {"vision_config": None, "audio_config": None}
    model = SentenceTransformer(model_spec["model_id"], **kwargs)
    if model_spec.get("adapter_path"):
        model.load_adapter(str(model_spec["adapter_path"]))
    if model_spec.get("max_seq_length"):
        model.max_seq_length = int(model_spec["max_seq_length"])
    return model


def _expected_cache_metadata(
    model_spec: dict[str, Any], fingerprint: str, row_count: int, batch_size: int,
    device: str, inference_dtype: str,
) -> dict[str, Any]:
    package_versions = {}
    for package in ("torch", "sentence-transformers", "transformers"):
        try:
            package_versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            package_versions[package] = None
    metadata = {
        "format_version": 1,
        "fingerprint": fingerprint,
        "row_count": row_count,
        "dimension": int(model_spec["dimension"]),
        "model_name": model_spec["name"],
        "model_id": model_spec["model_id"],
        "revision": model_spec["revision"],
        "prompt_name": model_spec.get("prompt_name"),
        "prompt_text": model_spec.get("prompt_text", ""),
        "symmetric_prompt": True,
        "batch_size": batch_size,
        "inference_device": device,
        "inference_dtype": inference_dtype,
        "dependency_versions": package_versions,
        "dtype": "float32",
        "normalized_after_truncation": True,
    }
    if "max_seq_length" in model_spec:
        metadata["max_seq_length"] = int(model_spec["max_seq_length"])
    if "preprocessing_version" in model_spec:
        metadata["preprocessing_version"] = model_spec["preprocessing_version"]
    if model_spec.get("adapter_path"):
        from .training import adapter_sha256

        metadata["adapter_sha256"] = adapter_sha256(model_spec["adapter_path"])
    return metadata


def embed_parquet(
    config: dict[str, Any], model_spec: dict[str, Any], parquet_path: str | Path | None = None,
    *, deadline_monotonic: float | None = None,
) -> Path:
    import numpy as np
    import pyarrow.parquet as pq
    import torch

    output_root = Path(config["output"]["root"])
    prepared_root = Path(config.get("prepared_data_root", output_root))
    subset_path = Path(parquet_path or (prepared_root / "subset.parquet"))
    if not subset_path.is_file():
        raise FileNotFoundError(f"Prepared subset not found: {subset_path}; run `python run.py prepare` first.")
    batch_size = int(config["models"].get("batch_size", 32))
    if batch_size < 1:
        raise ValueError("models.batch_size must be positive.")
    num_threads = int(config["experiment"].get("torch_num_threads", 8))
    torch.set_num_threads(num_threads)
    device = _resolve_device(model_spec, config)
    is_gemma = model_spec["model_id"] == "google/embeddinggemma-2"
    inference_dtype = "bfloat16" if is_gemma and device.startswith("cuda") and torch.cuda.is_bf16_supported() else "float32"
    hf_home = Path(config["models"].get("hf_home", Path(config["models"]["cache_dir"]) / "huggingface"))
    hf_home.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(hf_home)

    fingerprint, row_count = fingerprint_parquet(subset_path, model_spec)
    if row_count == 0:
        raise ValueError("Prepared subset is empty.")
    cache_root = ensure_directory(Path(config["models"]["cache_dir"]) / "embeddings")
    stem = f"{model_spec['name']}-{fingerprint[:20]}"
    matrix_path = cache_root / f"{stem}.npy"
    metadata_path = cache_root / f"{stem}.json"
    expected = _expected_cache_metadata(model_spec, fingerprint, row_count, batch_size, device, inference_dtype)
    total_batches = math.ceil(row_count / batch_size)
    completed_batches = 0
    if metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        assert_cache_compatible(metadata, expected)
        completed_batches = int(metadata.get("completed_batches", 0))
        if not 0 <= completed_batches <= total_batches or not matrix_path.exists():
            raise ValueError("Embedding cache checkpoint is invalid or incomplete.")
        existing = np.load(matrix_path, mmap_mode="r")
        if existing.shape != (row_count, int(model_spec["dimension"])) or existing.dtype != np.float32:
            raise ValueError(f"Embedding cache matrix has incompatible shape or dtype: {existing.shape} {existing.dtype}.")
        _validate_cached_vectors(existing, min(row_count, completed_batches * batch_size), int(model_spec["dimension"]))
        del existing
        print(f"[embed:{model_spec['name']}] resuming at batch {completed_batches}/{total_batches}", flush=True)
    else:
        if matrix_path.exists():
            raise ValueError(f"Embedding matrix exists without matching metadata: {matrix_path}")
        metadata = {**expected, "completed_batches": 0}
        matrix = np.lib.format.open_memmap(
            matrix_path,
            mode="w+",
            dtype=np.float32,
            shape=(row_count, int(model_spec["dimension"])),
        )
        matrix.flush()
        del matrix
        atomic_write_json(metadata_path, metadata)

    if completed_batches == total_batches:
        complete = np.load(matrix_path, mmap_mode="r")
        _validate_cached_vectors(complete, row_count, int(model_spec["dimension"]))
        del complete
        return matrix_path

    if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
        raise TimeoutError(f"Embedding budget expired before loading {model_spec['name']}.")
    model = _load_sentence_transformer(model_spec, config)
    model.eval()
    matrix = np.load(matrix_path, mmap_mode="r+")
    parquet = pq.ParquetFile(subset_path)
    offset = 0
    elapsed_before = float(metadata.get("elapsed_seconds", 0.0))
    started_at = time.perf_counter()
    for batch_number, batch in enumerate(parquet.iter_batches(columns=["title"], batch_size=batch_size)):
        titles = batch.column(0).to_pylist()
        start = offset
        offset += len(titles)
        if batch_number < completed_batches:
            continue
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            matrix.flush()
            elapsed_seconds = elapsed_before + time.perf_counter() - started_at
            atomic_write_json(metadata_path, {
                **expected,
                "completed_batches": completed_batches,
                "elapsed_seconds": elapsed_seconds,
                "rows_per_second": offset / elapsed_seconds if elapsed_seconds > 0 else None,
                "status": "partial_budget_exhausted",
            })
            raise TimeoutError(
                f"Embedding budget expired for {model_spec['name']} after {completed_batches}/{total_batches} batches."
            )
        encode_kwargs: dict[str, Any] = {
            "batch_size": batch_size,
            "show_progress_bar": False,
            "convert_to_numpy": True,
            "normalize_embeddings": False,
        }
        if model_spec.get("prompt_name"):
            encode_kwargs["prompt_name"] = model_spec["prompt_name"]
        with torch.inference_mode():
            encoded = model.encode(titles, **encode_kwargs)
        normalized = normalize_vectors(encoded, int(model_spec["dimension"]))
        if normalized.shape[0] != len(titles):
            raise ValueError(f"Model returned {normalized.shape[0]} rows for a batch of {len(titles)} titles.")
        matrix[start : start + len(titles)] = normalized
        matrix.flush()
        completed_batches = batch_number + 1
        elapsed_seconds = elapsed_before + time.perf_counter() - started_at
        atomic_write_json(metadata_path, {
            **expected,
            "completed_batches": completed_batches,
            "elapsed_seconds": elapsed_seconds,
            "rows_per_second": offset / elapsed_seconds if elapsed_seconds > 0 else None,
        })
        if completed_batches % 50 == 0 or completed_batches == total_batches:
            print(f"[embed:{model_spec['name']}] batches={completed_batches}/{total_batches} rows={offset:,}/{row_count:,} elapsed={elapsed_seconds:.1f}s rows_per_second={offset / elapsed_seconds if elapsed_seconds > 0 else 0:.2f}", flush=True)
    if offset != row_count or completed_batches != total_batches:
        raise RuntimeError(f"Embedding pass ended at {offset} of {row_count} rows and {completed_batches} batches.")
    del matrix
    del model
    gc.collect()
    complete = np.load(matrix_path, mmap_mode="r")
    _validate_cached_vectors(complete, row_count, int(model_spec["dimension"]))
    del complete
    return matrix_path


def embed_all(config: dict[str, Any], *, deadline_monotonic: float | None = None) -> dict[str, str]:
    result: dict[str, str] = {}
    for model_spec in config["models"]["models"]:
        result[model_spec["name"]] = str(embed_parquet(config, model_spec, deadline_monotonic=deadline_monotonic))
    return result

