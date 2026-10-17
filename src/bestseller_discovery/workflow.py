"""Run-directory orchestration for frozen probes and Gemma LoRA experiments."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from .config import load_config
from .io_utils import atomic_write_json


def _deep_merge(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(left)
    for key, value in right.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_experiment_config(config_path: str | Path | None, preset_path: str | Path | None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load base experiment JSON plus optional committed preset overrides."""
    repo_root = Path(__file__).resolve().parents[2]
    if preset_path:
        preset_file = Path(preset_path).expanduser().resolve()
        preset = json.loads(preset_file.read_text(encoding="utf-8"))
        base_path = Path(config_path).expanduser().resolve() if config_path else (preset_file.parent / preset.get("base_config", "../../configs/default.json")).resolve()
        config = load_config(base_path)
        for section in ("training", "run", "cohort"):
            if section in preset:
                config[section] = copy.deepcopy(preset[section])
        config["_preset_path"] = str(preset_file)
        config["_preset_name"] = str(preset.get("name", preset_file.stem))
        config["requires_cuda"] = bool(preset.get("requires_cuda", False))
        config["_preset"] = preset
    else:
        path = Path(config_path).expanduser().resolve() if config_path else repo_root / "configs" / "default.json"
        config = load_config(path)
        config.setdefault("training", {})
        config.setdefault("run", {})
        config.setdefault("cohort", {})
        config["requires_cuda"] = False
        config["_preset_name"] = "custom"
        config["_preset"] = {}
    configured_source = os.environ.get("BESTSELLER_DATA")
    if configured_source:
        config["source"]["archive"] = str(Path(configured_source).expanduser().resolve())
    return config, config.get("_preset", {})


def _set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _model_environment(config: dict[str, Any]) -> None:
    import torch

    torch.set_num_threads(int(config.get("experiment", {}).get("torch_num_threads", 8)))
    home = Path(config["models"].get("hf_home", Path(config["models"]["cache_dir"]) / "huggingface"))
    home.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(home)


def _cohort(
    config: dict[str, Any], *, max_families: dict[str, int | None] | None = None,
    max_rows: dict[str, int | None] | None = None,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    import pyarrow.parquet as pq

    path = Path(config["output"]["root"]) / "subset.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"Prepared subset is missing: {path}; run python -m bestseller prepare first.")
    table = pq.read_table(path, columns=["asin", "title", "category_id", "family_id", "split"])
    raw = {name: np.asarray(table[name].to_pylist()) for name in table.column_names}
    output: dict[str, dict[str, np.ndarray]] = {}
    summary: dict[str, Any] = {"subset_path": str(path), "splits": {}}
    caps = max_families or {}
    row_caps = max_rows or {}
    seed = int(config["experiment"]["seed"])
    for split in ("train", "validation", "test"):
        rows = np.flatnonzero(raw["split"].astype(str) == split)
        families = raw["family_id"][rows].astype(str)
        unique_families = sorted(set(families.tolist()))
        from collections import Counter

        family_sizes = Counter(families.tolist())
        cap = caps.get(split)
        row_cap = row_caps.get(split)
        if cap is not None and int(cap) < 1:
            raise ValueError(f"Maximum {split} family count must be positive.")
        if row_cap is not None and int(row_cap) < 1:
            raise ValueError(f"Maximum {split} row count must be positive.")
        if cap is not None or row_cap is not None:
            ranked = sorted(unique_families, key=lambda family: (hashlib.sha256(f"{seed}|{split}|{family}".encode()).hexdigest(), family))
            selected: list[str] = []
            selected_rows = 0
            for family in ranked:
                family_rows = int(family_sizes[family])
                if cap is not None and len(selected) >= int(cap):
                    break
                if row_cap is not None and selected and selected_rows + family_rows > int(row_cap):
                    break
                selected.append(family)
                selected_rows += family_rows
            rows = rows[np.isin(families, selected)]
        split_data = {name: values[rows] for name, values in raw.items() if name != "split"}
        if split in {"train", "validation"}:
            labels_table = pq.read_table(
                path,
                columns=["asin", "label"],
                filters=[("split", "=", split)],
            )
            label_ids = np.asarray(labels_table["asin"].to_pylist(), dtype=str)
            labels = np.asarray(labels_table["label"].to_numpy(zero_copy_only=False), dtype=np.int8)
            label_map = dict(zip(label_ids, labels))
            try:
                split_data["label"] = np.asarray([label_map[str(identifier)] for identifier in split_data["asin"]], dtype=np.int8)
            except KeyError as exc:
                raise RuntimeError(f"Missing {split} label for product {exc.args[0]!r}.") from exc
        split_data["family_id"] = split_data["family_id"].astype(str)
        split_data["category_id"] = split_data["category_id"].astype(str)
        output[split] = split_data
        positive_count = int(split_data["label"].sum()) if split != "test" else None
        summary["splits"][split] = {
            "rows": int(len(rows)), "families": int(len(set(split_data["family_id"].tolist()))),
            "positives": positive_count,
            "prevalence": float(split_data["label"].mean()) if split != "test" and len(rows) else None,
            "test_labels_loaded": split != "test",
            "family_cap": cap, "row_cap": row_cap,
            "selection": "sha256(seed|split|family_id), complete families selected without labels" if cap is not None or row_cap is not None else "all prepared families",
        }
    if not all(len(output[split]["asin"]) for split in output):
        raise ValueError("Training cohort requires nonempty train, validation and test splits.")
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if set(output[left]["family_id"]).intersection(output[right]["family_id"]):
            raise ValueError(f"Prepared cohort has family overlap between {left} and {right}.")
    return output, summary


def _cohort_caps(config: dict[str, Any]) -> dict[str, int | None]:
    cohort = config.get("cohort", {})
    shared = cohort.get("max_families_per_split")
    result: dict[str, int | None] = {}
    for split in ("train", "validation", "test"):
        value = cohort.get(f"max_{split}_families", shared)
        result[split] = None if value in (None, 0) else int(value)
    return result


def _cohort_row_caps(config: dict[str, Any]) -> dict[str, int | None]:
    cohort = config.get("cohort", {})
    shared = cohort.get("max_rows_per_split")
    result: dict[str, int | None] = {}
    for split in ("train", "validation", "test"):
        value = cohort.get(f"max_{split}_rows", shared)
        result[split] = None if value in (None, 0) else int(value)
    return result


def prepare(config: dict[str, Any], *, source_path: str | Path | None = None) -> dict[str, Any]:
    from .data import prepare_or_reuse_dataset

    prepared = copy.deepcopy(config)
    if source_path:
        prepared["source"]["archive"] = str(Path(source_path).expanduser().resolve())
    return prepare_or_reuse_dataset(prepared)


def _new_run_dir(config: dict[str, Any], explicit: str | Path | None = None) -> Path:
    if explicit:
        root = Path(explicit).expanduser().resolve()
        if root.exists() and any(root.iterdir()):
            raise FileExistsError(f"Run directory is nonempty: {root}")
    else:
        root = Path(config["project_root"]) / "runs" / f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _persist_run_cohort(config: dict[str, Any], run_root: Path, cohorts: dict[str, dict[str, np.ndarray]]) -> tuple[Path, dict[str, Any]]:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    source_root = Path(config["output"]["root"]).resolve()
    source_subset = source_root / "subset.parquet"
    table = pq.read_table(source_subset, columns=["asin", "title", "normalized_title", "category_id", "family_id", "split", "selected"])
    selected_ids = np.concatenate([cohorts[split]["asin"].astype(str) for split in ("train", "validation", "test")])
    filtered = table.filter(pc.is_in(table["asin"], value_set=pa.array(selected_ids.tolist(), type=pa.string())))
    if filtered.num_rows != len(selected_ids):
        raise RuntimeError(f"Frozen run cohort contains {len(selected_ids)} products, but {filtered.num_rows} were found in the prepared subset.")
    cohort_root = run_root / "prepared"
    cohort_root.mkdir(parents=True, exist_ok=True)
    frozen_subset = cohort_root / "subset.parquet"
    metadata_ids = np.asarray(filtered["asin"].to_pylist(), dtype=str)
    metadata_splits = np.asarray(filtered["split"].to_pylist(), dtype=str)
    training_labels = {
        str(identifier): int(label)
        for split in ("train", "validation")
        for identifier, label in zip(cohorts[split]["asin"], cohorts[split]["label"])
    }
    run_labels = [
        training_labels.get(str(identifier)) if split != "test" else None
        for identifier, split in zip(metadata_ids, metadata_splits)
    ]
    filtered = filtered.append_column("label", pa.array(run_labels, type=pa.int8()))
    pq.write_table(filtered, frozen_subset, compression="zstd")
    for name in ("prepare_audit.json", "group_rules.json"):
        source = source_root / name
        if source.is_file():
            shutil.copy2(source, cohort_root / name)
    audit_path = source_root / "prepare_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.is_file() else {}
    lineage = {
        "prepared_data_root": str(cohort_root.resolve()),
        "source_prepared_data_root": str(source_root),
        "source_archive_sha256": audit.get("source_archive_sha256"),
        "preparation_identity_sha256": audit.get("preparation_identity_sha256"),
        "original_subset_sha256": _sha256_path(source_subset),
        "frozen_subset_sha256": _sha256_path(frozen_subset),
        "rows": int(filtered.num_rows),
        "path": str(frozen_subset.resolve()),
    }
    return frozen_subset, lineage


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _trainable_specs(config: dict[str, Any]) -> list[dict[str, Any]]:
    names = config.get("training", {}).get("model_names")
    specs = list(config["models"]["models"])
    if names:
        unknown = set(map(str, names)) - {str(spec["name"]) for spec in specs}
        if unknown:
            raise ValueError(f"training.model_names contains unknown models: {sorted(unknown)}")
        specs = [spec for spec in specs if spec["name"] in names]
    if not specs:
        raise ValueError("At least one training model must be selected.")
    for spec in specs:
        spec["max_seq_length"] = int(config.get("training", {}).get("max_seq_length", 96))
        spec["preprocessing_version"] = "sentence-transformers-preprocess-v1"
    return specs


def _subset_column(path: Path, name: str) -> np.ndarray:
    import pyarrow.parquet as pq

    return np.asarray(pq.read_table(path, columns=[name])[name].to_pylist(), dtype=str)


def _frozen_cache(config: dict[str, Any], model_spec: dict[str, Any], subset_path: Path, deadline: float | None) -> np.ndarray:
    from .embeddings import embed_parquet

    cache = embed_parquet(config, model_spec, subset_path, deadline_monotonic=deadline)
    return np.load(cache, mmap_mode="r")


def train(
    config: dict[str, Any], *, run_dir: str | Path | None = None,
    resume: bool = False, method: str | None = None,
    overrides: dict[str, Any] | None = None,
    deadline_monotonic: float | None = None,
    evaluation_reserve_seconds: float | None = None,
) -> dict[str, Any]:
    import torch

    from .budget import calibrate_runtime
    from .embeddings import embed_all
    from .training import attach_lora_adapter, enable_gradient_checkpointing, load_lora_adapter, train_bce_head

    effective = copy.deepcopy(config)
    effective["training"] = _deep_merge(effective.get("training", {}), overrides or {})
    training_config = effective["training"]
    selected_method = str(method or training_config.get("method", "lora_bce"))
    if selected_method not in {"lora_bce", "linear_probe"}:
        raise ValueError("Training method must be 'lora_bce' or 'linear_probe'.")
    previous_training_elapsed_seconds = 0.0
    if bool(effective.get("requires_cuda", False)) and not torch.cuda.is_available() and not bool(effective.get("run", {}).get("allow_cpu", False)):
        raise RuntimeError("This preset requires CUDA. Use the smoke preset for CPU technical checks, or explicitly set run.allow_cpu=true.")
    if resume:
        if not run_dir:
            raise ValueError("--resume requires --run-dir pointing to an existing run.")
        run_root = Path(run_dir).expanduser().resolve()
        if not (run_root / "run_config.json").is_file():
            raise FileNotFoundError(f"Run configuration not found in {run_root}.")
        saved_config = json.loads((run_root / "run_config.json").read_text(encoding="utf-8"))
        if saved_config["training"].get("method") != selected_method:
            raise ValueError("Resume method differs from the saved training run.")
        saved_metadata_path = run_root / "run_metadata.json"
        saved_metadata = json.loads(saved_metadata_path.read_text(encoding="utf-8")) if saved_metadata_path.is_file() else {}
        previous_training_elapsed_seconds = max(0.0, float(saved_metadata.get("training_elapsed_seconds", 0.0)))
        frozen_root = saved_metadata.get("prepared_data_root")
        if not frozen_root or not (Path(frozen_root) / "subset.parquet").is_file():
            raise FileNotFoundError("Resume requires the exact frozen per-run cohort subset.")
    else:
        run_root = _new_run_dir(effective, run_dir)
    run_root.mkdir(parents=True, exist_ok=True)
    effective["training"]["method"] = selected_method
    if overrides:
        effective["training"].update(overrides)
    _model_environment(effective)
    train_started = time.monotonic()
    total_deadline = deadline_monotonic if evaluation_reserve_seconds is not None else None
    configured_reserve = max(0.0, float(evaluation_reserve_seconds or 0.0))
    training_deadline = (
        total_deadline - configured_reserve if total_deadline is not None else deadline_monotonic
    )
    seed = int(training_config.get("seed", effective["experiment"]["seed"]))
    _set_seed(seed)
    if resume:
        cohort_config = copy.deepcopy(effective)
        cohort_config["output"]["root"] = str(Path(frozen_root).resolve())
        cohort, cohort_summary = _cohort(cohort_config)
        cohort_path = Path(frozen_root) / "subset.parquet"
        lineage = saved_metadata.get("cohort_lineage", {})
    else:
        cohort, cohort_summary = _cohort(effective, max_families=_cohort_caps(effective), max_rows=_cohort_row_caps(effective))
        cohort_path, lineage = _persist_run_cohort(effective, run_root, cohort)
    model_specs = _trainable_specs(effective)
    effective["models"]["models"] = copy.deepcopy(model_specs)
    source_subset = cohort_path
    if selected_method == "linear_probe":
        embed_all(effective, deadline_monotonic=training_deadline)
    summaries: dict[str, Any] = {}
    calibrations: list[dict[str, Any]] = []
    model_profiles: dict[str, Any] = {}
    run_meta: dict[str, Any] = {
        "schema_version": 1, "method": selected_method, "run_dir": str(run_root),
        "prepared_data_root": str(Path(frozen_root if resume else lineage["prepared_data_root"]).resolve()),
        "source_prepared_data_root": str(Path(effective["output"]["root"]).resolve()),
        "cohort_lineage": lineage,
        "training_seed": seed,
        "preset": effective.get("_preset_name"), "model_names": [spec["name"] for spec in model_specs],
        "cohort": cohort_summary, "base_model_specs": model_specs,
    }
    atomic_write_json(run_root / "run_config.json", effective)
    for base_spec in model_specs:
        if training_deadline is not None and time.monotonic() >= training_deadline:
            summaries[base_spec["name"]] = {"status": "not_started_budget_exhausted"}
            break
        model_run = run_root / "models" / str(base_spec["name"])
        model_run.mkdir(parents=True, exist_ok=True)
        _set_seed(seed)
        spec = copy.deepcopy(base_spec)
        spec["max_seq_length"] = int(training_config.get("max_seq_length", 96))
        spec["preprocessing_version"] = "sentence-transformers-preprocess-v1"
        if selected_method == "lora_bce":
            from .embeddings import _load_sentence_transformer

            encoder = _load_sentence_transformer(spec, effective)
            encoder.max_seq_length = int(spec["max_seq_length"])
            if resume:
                load_lora_adapter(encoder, model_run / "checkpoints" / "latest" / "adapter", is_trainable=True)
                adapter_summary = None
            else:
                adapter_summary = attach_lora_adapter(
                    encoder, rank=int(training_config.get("lora_rank", 8)),
                    alpha=int(training_config.get("lora_alpha", int(training_config.get("lora_rank", 8)) * 2)),
                    dropout=float(training_config.get("lora_dropout", 0.05)),
                )
            gradient_checkpointing_enabled = (
                enable_gradient_checkpointing(encoder)
                if bool(training_config.get("gradient_checkpointing", True))
                else False
            )
            if adapter_summary is not None:
                adapter_summary["gradient_checkpointing"] = gradient_checkpointing_enabled
                atomic_write_json(model_run / "adapter_summary.json", adapter_summary)
            model_device = next(encoder.parameters()).device
        else:
            encoder = None
            model_device = "cuda" if torch.cuda.is_available() and effective["models"].get("device") != "cpu" else "cpu"
        head = torch.nn.Linear(int(spec["dimension"]), 1, dtype=torch.float32, device=model_device)
        train_data, validation_data = cohort["train"], cohort["validation"]
        train_vectors = validation_vectors = teacher_vectors = None
        if selected_method == "linear_probe" or float(training_config.get("representation_preservation_lambda", 0.0)) > 0:
            frozen_vectors = _frozen_cache(effective, base_spec, source_subset, training_deadline)
            subset_ids = _subset_column(source_subset, "asin")
            train_indices = np.flatnonzero(np.isin(subset_ids, train_data["asin"]))
            validation_indices = np.flatnonzero(np.isin(subset_ids, validation_data["asin"]))
            if selected_method == "linear_probe":
                train_vectors = np.asarray(frozen_vectors[train_indices], dtype=np.float32)
                validation_vectors = np.asarray(frozen_vectors[validation_indices], dtype=np.float32)
            else:
                teacher_vectors = np.asarray(frozen_vectors[train_indices], dtype=np.float32)
        if not calibrations:
            measured = calibrate_runtime(
                encoder=encoder, head=head,
                train_texts=train_data["title"], train_labels=train_data["label"], train_vectors=train_vectors,
                model_spec=spec, training_config=training_config, evaluation_config=effective["evaluation"],
                cohort_rows=sum(len(cohort[name]["asin"]) for name in ("train", "validation", "test")),
                train_rows=len(train_data["asin"]), validation_rows=len(validation_data["asin"]),
                test_rows=len(cohort["test"]["asin"]),
                model_passes=(
                    max(0, len(model_specs) * 2 - int(float(training_config.get("representation_preservation_lambda", 0.0)) > 0))
                    if selected_method == "lora_bce" else 0
                ),
                model_engines=len(model_specs) * (2 if selected_method == "lora_bce" else 1),
                configured_reserve_seconds=configured_reserve,
            )
            measured["model"] = str(base_spec["name"])
            measured["method"] = selected_method
            measured["evaluation_reserve_required"] = total_deadline is not None
            if total_deadline is not None:
                reserve = float(measured["evaluation_reserve_seconds"])
                training_deadline = min(training_deadline, total_deadline - reserve)
            accumulated_step_seconds = float(measured["train_update_seconds"]) * max(
                1, int(training_config.get("gradient_accumulation_steps", 1)),
            )
            measured["training_seconds_remaining_after_calibration"] = (
                max(0.0, training_deadline - time.monotonic()) if training_deadline is not None else None
            )
            measured["estimated_available_updates"] = (
                int(measured["training_seconds_remaining_after_calibration"] / max(accumulated_step_seconds, 1e-9))
                if training_deadline is not None else None
            )
            measured["configured_max_steps_unchanged"] = int(training_config.get("max_steps", 1))
            calibrations.append(measured)
            atomic_write_json(run_root / "calibration.json", {"calibrations": calibrations})
        if training_deadline is not None and time.monotonic() >= training_deadline:
            summaries[str(base_spec["name"])] = {
                "status": "not_started_budget_exhausted", "steps": 0,
                "reason": "Measured evaluation reserve left no safe training interval.",
            }
            del encoder, head
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            break
        adapter_summary_path = model_run / "adapter_summary.json"
        adapter_summary = json.loads(adapter_summary_path.read_text(encoding="utf-8")) if adapter_summary_path.is_file() else {}
        result = train_bce_head(
            encoder=encoder, head=head,
            train_texts=train_data["title"], train_labels=train_data["label"], train_ids=train_data["asin"], train_families=train_data["family_id"],
            validation_texts=validation_data["title"], validation_labels=validation_data["label"], validation_ids=validation_data["asin"], validation_families=validation_data["family_id"],
            model_spec=spec, config=effective, run_dir=model_run,
            train_vectors=train_vectors, validation_vectors=validation_vectors, teacher_vectors=teacher_vectors,
            resume=resume, deadline_monotonic=training_deadline,
        )
        summaries[str(base_spec["name"])] = result
        if not int(adapter_summary.get("total_encoder_parameters", 0)):
            from .doctor import BASE_TEXT_PARAMETERS

            frozen_encoder_parameters = int(BASE_TEXT_PARAMETERS)
        else:
            frozen_encoder_parameters = int(adapter_summary["total_encoder_parameters"])
        total_parameters = frozen_encoder_parameters + int(spec["dimension"]) + 1
        trainable_parameters = int(adapter_summary.get("trainable_adapter_parameters", 0)) + int(spec["dimension"]) + 1
        model_profiles[str(base_spec["name"])] = {
            "target_modules": adapter_summary.get("target_modules", []),
            "matched_module_names": adapter_summary.get("matched_module_names", []),
            "total_encoder_parameters": frozen_encoder_parameters,
            "trainable_adapter_parameters": adapter_summary.get("trainable_adapter_parameters", 0),
            "head_parameters": int(spec["dimension"]) + 1,
            "total_parameters": total_parameters,
            "trainable_parameters": trainable_parameters,
            "trainable_percent": 100.0 * trainable_parameters / total_parameters if total_parameters else None,
            "adapter_learning_rate": float(training_config.get("adapter_learning_rate", 1e-4)),
            "head_learning_rate": float(training_config.get("head_learning_rate", 3e-4)),
            "micro_batch_size": int(training_config.get("micro_batch_size", 4)),
            "gradient_accumulation_steps": int(training_config.get("gradient_accumulation_steps", 8)),
            "positive_weight": result.get("positive_weight"),
            "device": result.get("device", str(model_device)),
            "peak_cuda_memory_allocated_bytes": result.get("peak_cuda_memory_allocated_bytes", 0),
            "peak_cuda_memory_reserved_bytes": result.get("peak_cuda_memory_reserved_bytes", 0),
        }
        if encoder is not None:
            del encoder
        del head
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    run_meta["models"] = summaries
    run_meta["model_profiles"] = model_profiles
    missing_checkpoints = _missing_required_checkpoints(run_root, run_meta)
    run_meta["missing_required_checkpoints"] = missing_checkpoints
    run_meta["calibrations"] = calibrations
    run_meta["source_and_cohort_hashes"] = {
        "source_archive_sha256": lineage.get("source_archive_sha256"),
        "original_subset_sha256": lineage.get("original_subset_sha256"),
        "frozen_subset_sha256": lineage.get("frozen_subset_sha256"),
        "training_code_sha256": {
            name: _sha256_path(Path(__file__).with_name(name))
            for name in ("training.py", "workflow.py", "budget.py")
        },
    }
    run_meta["training_elapsed_seconds"] = previous_training_elapsed_seconds + time.monotonic() - train_started
    run_meta["training_settings"] = {
        key: training_config.get(key)
        for key in (
            "method", "seed", "max_steps", "max_epochs", "max_seq_length", "lora_rank", "lora_alpha",
            "lora_dropout", "adapter_learning_rate", "head_learning_rate", "micro_batch_size",
            "gradient_accumulation_steps", "positive_weight", "positive_weight_cap", "warmup_fraction",
            "weight_decay", "gradient_clip_norm", "selection_metric",
        )
    }
    from .doctor import hardware_preflight

    run_meta["environment"] = hardware_preflight(effective, effective)
    run_meta["status"] = "completed" if summaries and all(value.get("status") in {"completed", "early_stopped"} for value in summaries.values()) and not missing_checkpoints else "partial"
    run_meta["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    atomic_write_json(run_root / "run_metadata.json", run_meta)
    return {**run_meta, "run_dir": str(run_root)}


def evaluation_config_for_run(run_dir: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    run_root = Path(run_dir).expanduser().resolve()
    metadata_path = run_root / "run_metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Training run metadata is missing: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    base_config = json.loads((run_root / "run_config.json").read_text(encoding="utf-8"))
    config = load_config_from_saved(base_config)
    config["prepared_data_root"] = str(Path(metadata["prepared_data_root"]).resolve())
    config["source_prepared_data_root"] = str(Path(metadata.get("source_prepared_data_root", metadata["prepared_data_root"])).resolve())
    config["test_label_source_path"] = str((Path(config["source_prepared_data_root"]) / "subset.parquet").resolve())
    config["output"]["root"] = str((run_root / "evaluation").resolve())
    config["evaluation"]["save_all_train_references"] = True
    model_specs = [copy.deepcopy(spec) for spec in metadata["base_model_specs"]]
    heads: dict[str, Any] = {}
    trained_method = str(metadata["method"])
    for name in metadata["model_names"]:
        best = run_root / "models" / name / "checkpoints" / "best"
        if not best.is_dir():
            continue
        if trained_method == "lora_bce":
            original = next(spec for spec in model_specs if spec["name"] == name)
            adapted = copy.deepcopy(original)
            adapted["name"] = f"{name}_lora"
            adapted["max_seq_length"] = int(base_config["training"].get("max_seq_length", 96))
            adapted["preprocessing_version"] = "sentence-transformers-preprocess-v1"
            adapted["adapter_path"] = str((best / "adapter").resolve())
            from .training import adapter_sha256

            adapted["adapter_sha256"] = adapter_sha256(adapted["adapter_path"])
            model_specs.append(adapted)
            head_model_name = adapted["name"]
        else:
            head_model_name = name
        head_path = (best / "head.safetensors").resolve()
        heads[head_model_name] = {
            "path": str(head_path), "family": "supervised_head",
            "head_sha256": _sha256_path(head_path),
        }
    config["models"]["models"] = model_specs
    config["evaluation"]["supervised_heads"] = heads
    saved_eval_path = run_root / "evaluation_config.json"
    if saved_eval_path.is_file():
        saved_eval = json.loads(saved_eval_path.read_text(encoding="utf-8"))
        if saved_eval != config:
            raise ValueError("This run's evaluation configuration is already locked; use a new run directory for changed scoring or cohort settings.")
    else:
        atomic_write_json(saved_eval_path, config)
    return config, metadata


def _evaluation_identity(config: dict[str, Any], metadata: dict[str, Any]) -> dict[str, Any]:
    run_root = Path(metadata["run_dir"]).resolve()
    cohort_path = Path(config["prepared_data_root"]) / "subset.parquet"
    source_paths = [Path(__file__).with_name(name) for name in ("evaluation.py", "modeling.py", "embeddings.py")]
    return {
        "schema_version": 1,
        "frozen_cohort_sha256": _sha256_path(cohort_path),
        "source_subset_sha256": metadata.get("cohort_lineage", {}).get("original_subset_sha256"),
        "base_models": [
            {
                "name": spec.get("name"), "model_id": spec.get("model_id"),
                "revision": spec.get("revision"), "dimension": spec.get("dimension"),
                "adapter_sha256": spec.get("adapter_sha256"),
            }
            for spec in config["models"]["models"]
        ],
        "heads": {
            name: {"sha256": value.get("head_sha256"), "family": value.get("family")}
            for name, value in config["evaluation"].get("supervised_heads", {}).items()
        },
        "evaluation_settings": config["evaluation"],
        "source_code_sha256": {path.name: _sha256_path(path) for path in source_paths},
    }


def _assert_evaluation_identity(run_dir: str | Path, config: dict[str, Any], metadata: dict[str, Any]) -> None:
    identity = _evaluation_identity(config, metadata)
    identity_path = Path(run_dir).resolve() / "evaluation_identity.json"
    if identity_path.exists():
        existing = json.loads(identity_path.read_text(encoding="utf-8"))
        if existing != identity:
            evaluation_root = Path(config["output"]["root"])
            locked_outputs = (evaluation_root / "selection_lock.json", evaluation_root / "test_metrics.json")
            if any(path.exists() for path in locked_outputs):
                raise ValueError(
                    "This run's checkpoint, frozen cohort, scoring configuration, or evaluation code changed after evaluation was locked. "
                    "Use a new run directory to produce new metrics."
                )
            # A failure before validation lock creation has produced no selectable or test result.
            atomic_write_json(identity_path, identity)
        return
    atomic_write_json(identity_path, identity)


def load_config_from_saved(saved: dict[str, Any]) -> dict[str, Any]:
    """Reload a normalized run config without reinterpreting its absolute paths."""
    config = copy.deepcopy(saved)
    config["project_root"] = str(Path(config["project_root"]).resolve())
    for section, key in (("source", "archive"), ("output", "root"), ("models", "cache_dir"), ("models", "hf_home")):
        if config.get(section, {}).get(key):
            config[section][key] = str(Path(config[section][key]).resolve())
    config["_config_path"] = str(Path(config.get("_config_path", config["project_root"])).resolve())
    return config


def _write_run_report(run_dir: str | Path, evaluation: dict[str, Any] | None = None) -> Path:
    run_root = Path(run_dir).resolve()
    metadata_path = run_root / "run_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
    lines = [
        f"# Training run: {metadata.get('preset') or run_root.name}",
        "",
        f"Run status: {metadata.get('status', 'training_only')}.",
        f"Training method: {metadata.get('method', 'unknown')}.",
        "",
        "## Training",
        "",
        "| Model | Status | Steps | Best step | Train positives | Validation positives | Best validation AP | Examples seen | Steps/s | Examples/s | Peak GPU memory (GB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, result in metadata.get("models", {}).items():
        ap = result.get("best_validation_ap")
        ap_text = "" if ap is None else f"{float(ap):.6f}"
        lines.append(
            f"| {name} | {result.get('status')} | {result.get('steps', 0)} | {result.get('best_step', 0)} "
            f"| {result.get('train_positives', 0)} | {result.get('validation_positives', 0)} "
            f"| {ap_text} | {result.get('examples_seen', 0)} | {result.get('optimizer_steps_per_second', '')} "
            f"| {result.get('examples_per_second', '')} | {result.get('peak_cuda_memory_allocated_bytes', 0) / (1024 ** 3):.3f} |"
        )
    if metadata.get("calibrations"):
        lines.extend([
            "", "## Runtime calibration", "",
            "| Model | Calibration seconds | Measured eval reserve (s) | Estimate (s) | Estimated train updates | Encode rows/s | FAISS build/query sample (s) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for calibration in metadata["calibrations"]:
            lines.append(
                f"| {calibration.get('model', '')} | {calibration.get('calibration_seconds', '')} "
                f"| {calibration.get('evaluation_reserve_seconds', '')} | {calibration.get('raw_evaluation_estimate_seconds', '')} "
                f"| {calibration.get('estimated_available_updates', '')} | {calibration.get('encoder_rows_per_second', '')} "
                f"| {calibration.get('faiss_sample_build_seconds', '')}/{calibration.get('faiss_sample_search_seconds', '')} |"
            )
    environment = metadata.get("environment", {})
    if environment:
        gpu = environment.get("gpu") or {}
        lines.extend([
            "", "## Environment", "",
            f"Python {environment.get('python', '')}; platform {environment.get('platform', '')}; "
            f"CUDA available: {environment.get('cuda_available', '')}; GPU: {gpu.get('name', 'none')}; "
            f"Git commit: {environment.get('git_commit', 'unknown')}.",
        ])
    summary_path = run_root / "evaluation" / "evaluation_summary.json"
    metrics_path = run_root / "evaluation" / "test_metrics.json"
    if evaluation and summary_path.is_file() and metrics_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        test = json.loads(metrics_path.read_text(encoding="utf-8")).get("metrics", {})
        winner_id = summary.get("winner", {}).get("candidate_id")
        lines.extend([
            "",
            "## Held-out evaluation",
            "",
            f"Validation lock winner: {winner_id}.",
            "",
            "| Candidate | Family | Model | Test rows | Positives | AP | ROC AUC | P@500 | Lift@500 | Recall@500 | NDCG@500 | Brier |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for candidate_id, candidate in sorted(test.items()):
            candidate_metrics = candidate.get("metrics", {})
            lines.append(
                f"| {candidate_id} | {candidate.get('family', '')} | {candidate.get('model', '')} "
                f"| {candidate_metrics.get('n', '')} | {candidate_metrics.get('positives', '')} "
                f"| {candidate_metrics.get('average_precision', '')} | {candidate_metrics.get('roc_auc', '')} "
                f"| {candidate_metrics.get('precision_at_500', '')} | {candidate_metrics.get('lift_at_500', '')} "
                f"| {candidate_metrics.get('recall_at_500', '')} | {candidate_metrics.get('ndcg_at_500', '')} "
                f"| {candidate_metrics.get('brier_score', '')} |"
            )
        lines.extend(["", "All reported candidates were selected using validation data before test labels were loaded."])
    else:
        state = (evaluation or {}).get("status", "not_evaluated")
        lines.extend(["", "## Held-out evaluation", "", f"No held-out metrics are available; evaluation status: {state}."])
    workflow_path = run_root / "workflow_summary.json"
    if workflow_path.is_file():
        workflow_summary = json.loads(workflow_path.read_text(encoding="utf-8"))
        lines.extend(["", f"Actual total workflow elapsed time: {workflow_summary.get('elapsed_seconds', '')} seconds."])
    if metadata.get("preset") == "smoke":
        lines.extend(["", "This is a synthetic technical smoke run; its metrics are not scientific results."])
    lines.append("")
    destination = run_root / "REPORT.md"
    destination.write_text("\n".join(lines), encoding="utf-8")
    return destination


def _missing_required_checkpoints(run_dir: str | Path, metadata: dict[str, Any]) -> list[str]:
    root = Path(run_dir)
    missing: list[str] = []
    for name in metadata.get("model_names", []):
        best = root / "models" / str(name) / "checkpoints" / "best"
        required = [best / "head.safetensors"]
        if metadata.get("method") == "lora_bce":
            required.extend([best / "adapter" / "adapter_config.json", best / "adapter" / "adapter_model.safetensors"])
        if any(not path.is_file() for path in required):
            missing.append(str(name))
    return missing


def evaluate_run(run_dir: str | Path, *, deadline_monotonic: float | None = None) -> dict[str, Any]:
    from .embeddings import embed_all
    from .evaluation import evaluate as evaluate_candidates

    config, metadata = evaluation_config_for_run(run_dir)
    _assert_evaluation_identity(run_dir, config, metadata)
    _model_environment(config)
    eval_root = Path(config["output"]["root"])
    completed_metrics = eval_root / "test_metrics.json"
    completed_summary = eval_root / "evaluation_summary.json"
    if completed_metrics.is_file() and completed_summary.is_file():
        summary = json.loads(completed_summary.read_text(encoding="utf-8"))
        missing = _missing_required_checkpoints(run_dir, metadata)
        summary["status"] = "completed" if not missing and metadata.get("status") == "completed" else "partial"
        if missing:
            summary["reason"] = f"Required trained checkpoints are missing for: {', '.join(missing)}."
        elif metadata.get("status") != "completed":
            summary["reason"] = "Evaluation completed, but training did not complete all requested model checkpoints."
        _write_run_report(run_dir, summary)
        return summary
    partial_outputs = [eval_root / name for name in ("test_metrics.json", "test_scores.parquet", "top500_demo.csv")]
    if any(path.exists() for path in partial_outputs):
        raise FileExistsError(f"Evaluation has partial held-out outputs in {eval_root}; refusing to overwrite them.")
    try:
        embed_all(config, deadline_monotonic=deadline_monotonic)
    except TimeoutError as exc:
        partial = {"status": "budget_exhausted_during_embedding", "reason": str(exc), "run_dir": str(Path(run_dir).resolve())}
        _write_run_report(run_dir, partial)
        return partial
    if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
        partial = {"status": "budget_exhausted_before_evaluation", "run_dir": str(Path(run_dir).resolve())}
        _write_run_report(run_dir, partial)
        return partial
    result = evaluate_candidates(config, run_business=False, deadline_monotonic=deadline_monotonic)
    missing = _missing_required_checkpoints(run_dir, metadata)
    training_complete = metadata.get("status") == "completed" and not missing
    result["status"] = "completed" if result.get("test_rows") and training_complete else "partial"
    if missing:
        result["reason"] = f"Required trained checkpoints are missing for: {', '.join(missing)}."
    elif not training_complete:
        result["reason"] = "Evaluation completed, but training did not complete all requested model checkpoints."
    _write_run_report(run_dir, result)
    return result


def _select_prediction_candidate(lock: dict[str, Any], candidates: list[dict[str, Any]], scoring: str, metadata: dict[str, Any]) -> dict[str, Any]:
    if scoring not in {"head", "adapted_knn", "adapted_positive", "frozen_knn"}:
        raise ValueError("scoring must be head, adapted_knn, adapted_positive, or frozen_knn.")
    name = str(metadata["model_names"][0])
    method = metadata["method"]
    if scoring.startswith("adapted_"):
        if method != "lora_bce":
            raise ValueError(f"{scoring} requires a LoRA-trained run.")
        name = f"{name}_lora"
    if scoring == "head":
        family_names = {"supervised_head"}
        if method == "lora_bce":
            name = f"{name}_lora"
    elif scoring == "adapted_positive":
        family_names = {"positive_only", "positive_category_restricted", "positive_category_standardized"}
    else:
        family_names = {"neighbor_prevalence", "neighbor_softmax", "neighbor_weighted_prior_smoothed"}
    selected_ids = {record["candidate_id"] for record in lock.get("selected_by_model_family", [])}
    options = [row for row in candidates if row.get("model") == name and row.get("family") in family_names and row["candidate_id"] in selected_ids]
    if scoring == "head":
        options = [row for row in options if row.get("family") == "supervised_head"]
    if not options:
        raise ValueError(f"The validation lock contains no candidate for scoring={scoring!r}, model={name!r}.")
    return min(options, key=lambda row: (-(row.get("metrics", {}).get("average_precision") if row.get("metrics", {}).get("average_precision") is not None else -1), row["candidate_id"]))


def predict_supplier(
    run_dir: str | Path, input_path: str | Path, output_path: str | Path,
    *, scoring: str = "head", top_k: int | None = None, neighbors: int = 3,
) -> dict[str, Any]:
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    from safetensors.numpy import load_file

    from .data import prepare_supplier_rows
    from .embeddings import embed_parquet
    from .modeling import EmbeddingCandidateEngine
    from .metrics import deterministic_order

    run_root = Path(run_dir).expanduser().resolve()
    config, run_metadata = evaluation_config_for_run(run_root)
    _assert_evaluation_identity(run_root, config, run_metadata)
    eval_root = Path(config["output"]["root"])
    lock_path = eval_root / "selection_lock.json"
    candidate_path = eval_root / "validation_candidates.json"
    references = eval_root / "selection" / "train_references"
    for required in (lock_path, candidate_path, references / "train_products.parquet"):
        if not required.is_file():
            raise FileNotFoundError(f"Run is not fully evaluated; missing {required}.")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    candidates = json.loads(candidate_path.read_text(encoding="utf-8"))["candidates"]
    selected = _select_prediction_candidate(lock, candidates, scoring, run_metadata)
    model_name = str(selected["model"])
    spec = next((item for item in config["models"]["models"] if item["name"] == model_name), None)
    if spec is None:
        raise ValueError(f"Selected candidate refers to missing model spec {model_name!r}.")
    product_table = pq.read_table(references / "train_products.parquet")
    train_products = {name: np.asarray(product_table[name].to_pylist()) for name in product_table.column_names}
    train_labels = train_products["label"].astype(np.int8)
    train_vectors_path = references / f"{model_name}_vectors.npy"
    if not train_vectors_path.is_file():
        raise FileNotFoundError(f"Selected model's saved training vectors are missing: {train_vectors_path}.")
    train_vectors = np.load(train_vectors_path, mmap_mode="r")
    source_frame = pd.read_csv(input_path, dtype=str, keep_default_na=False)
    audit_path = Path(run_metadata.get("source_prepared_data_root", run_metadata["prepared_data_root"])) / "prepare_audit.json"
    category_map = json.loads(audit_path.read_text(encoding="utf-8")).get("category_map", {}) if audit_path.is_file() else {}
    products = prepare_supplier_rows(source_frame, category_map)
    if not products:
        raise ValueError("Supplier input contains no products.")
    product_ids = np.asarray([item["product_id"] for item in products], dtype=str)
    titles = np.asarray([item["title"] for item in products], dtype=str)
    categories = np.asarray([item["category_id"] for item in products], dtype=str)
    query_path = eval_root / "prediction" / f"supplier-{uuid.uuid4().hex}.parquet"
    query_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"asin": product_ids, "title": titles}), query_path, compression="zstd")
    _model_environment(config)
    query_vectors_path = embed_parquet(config, spec, query_path)
    query_vectors = np.load(query_vectors_path, mmap_mode="r")
    engine = EmbeddingCandidateEngine(
        model_name, train_vectors, train_labels, train_products["category_id"].astype(str),
        train_products["family_id"].astype(str), train_products["asin"].astype(str),
        train_products["title"].astype(str), config["evaluation"], int(config["experiment"]["seed"]),
    )
    if selected["family"] == "supervised_head":
        head_path = Path(config["evaluation"]["supervised_heads"][model_name]["path"])
        state = load_file(str(head_path))
        engine.add_supervised_head("supervised_head", state["weight"], state["bias"])
    scored, _ = engine.predict_candidates(query_vectors, categories)
    candidate_id = str(selected["candidate_id"])
    if candidate_id not in scored:
        raise RuntimeError(f"Validation-selected candidate {candidate_id} is not reproducible for supplier queries.")
    scores = np.asarray(scored[candidate_id], dtype=np.float64)
    order = deterministic_order(product_ids, scores)
    recommendation_limit = int(top_k if top_k is not None else config["evaluation"].get("rank_top_k", 500))
    if recommendation_limit < 0 or neighbors < 1:
        raise ValueError("top_k must be nonnegative and neighbors must be positive.")
    if engine.positive_search is not None and engine.positive_search.size:
        evidence_scores, evidence_rows = engine.positive_search.search(query_vectors, int(neighbors))
    else:
        evidence_scores = np.empty((len(query_vectors), 0))
        evidence_rows = np.empty((len(query_vectors), 0), dtype=np.int64)
    nearest_ids: list[str] = []
    nearest_titles: list[str] = []
    nearest_sims: list[str] = []
    for sims, refs in zip(evidence_scores, evidence_rows):
        ids, ref_titles, similarity_values = [], [], []
        for similarity, reference in zip(sims, refs):
            if reference < 0:
                continue
            row = int(engine.positive_rows[int(reference)])
            ids.append(str(train_products["asin"][row]))
            ref_titles.append(str(train_products["title"][row]))
            similarity_values.append(f"{float(similarity):.6f}")
        nearest_ids.append(" | ".join(ids))
        nearest_titles.append(json.dumps(ref_titles, ensure_ascii=False))
        nearest_sims.append(" | ".join(similarity_values))
    recommended = np.zeros(len(product_ids), dtype=bool)
    recommended[order[:recommendation_limit]] = True
    retained = [column for column in source_frame if column.casefold() in {"product_id", "title", "category_id", "categoryname", "price"}]
    frame = source_frame[retained].copy()
    frame["cleaned_title"] = titles
    frame["category_id_used"] = categories
    frame["discovery_score"] = scores
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(1, len(order) + 1)
    frame["rank"] = rank
    frame["recommended_top_k"] = recommended
    frame["validation_selected_candidate_id"] = candidate_id
    frame["scoring"] = scoring
    frame["reliability_note"] = "Validation-selected score; query labels are not read."
    frame["nearest_bestseller_ids"] = nearest_ids
    frame["nearest_bestseller_titles"] = nearest_titles
    frame["nearest_bestseller_similarities"] = nearest_sims
    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.sort_values("rank", kind="stable").to_csv(destination, index=False, encoding="utf-8-sig")
    query_path.unlink(missing_ok=True)
    return {"rows": len(frame), "recommended_rows": int(recommended.sum()), "candidate_id": candidate_id, "scoring": scoring, "output": str(destination)}


def execute_run(
    config: dict[str, Any], *, source_path: str | Path | None = None,
    run_dir: str | Path | None = None, method: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    budget = config.get("run", {})
    total_seconds = float(budget.get("max_runtime_seconds", 7200))
    reserve = max(0.0, float(budget.get("evaluation_reserve_seconds", 900)))
    import torch

    if bool(config.get("requires_cuda", False)) and not torch.cuda.is_available() and not bool(budget.get("allow_cpu", False)):
        raise RuntimeError("This preset requires CUDA. CUDA availability is checked before dataset preparation.")
    started = time.monotonic()
    deadline = started + total_seconds
    prep = prepare(config, source_path=source_path)
    trained = train(
        config, run_dir=run_dir, method=method, overrides=overrides,
        deadline_monotonic=deadline, evaluation_reserve_seconds=reserve,
    )
    try:
        evaluation_result = evaluate_run(trained["run_dir"], deadline_monotonic=deadline) if time.monotonic() < deadline else {"status": "budget_exhausted_before_evaluation"}
    except TimeoutError as exc:
        evaluation_result = {"status": "budget_exhausted_during_evaluation", "reason": str(exc)}
    elapsed_seconds = time.monotonic() - started
    result = {
        "status": "completed" if evaluation_result.get("status") == "completed" and trained.get("status") == "completed" else "partial",
        "prepared": prep, "training": trained, "evaluation": evaluation_result,
        "elapsed_seconds": elapsed_seconds, "deadline_seconds": total_seconds,
    }
    run_root = Path(trained["run_dir"])
    atomic_write_json(run_root / "workflow_summary.json", result)
    run_metadata_path = run_root / "run_metadata.json"
    if run_metadata_path.is_file():
        run_metadata = json.loads(run_metadata_path.read_text(encoding="utf-8"))
        run_metadata["workflow_elapsed_seconds"] = elapsed_seconds
        run_metadata["workflow_status"] = result["status"]
        atomic_write_json(run_metadata_path, run_metadata)
    _write_run_report(run_root, evaluation_result)
    return result
