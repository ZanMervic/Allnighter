"""Small, resumable LoRA and frozen-head binary-classification training helpers."""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .io_utils import atomic_write_json
from .metrics import compute_metrics


ADAPTER_TARGETS = ("q_proj", "v_proj")
TRAINING_FORMAT_VERSION = 1


def adapter_sha256(adapter_path: str | Path) -> str:
    """Hash adapter contents (including config), not its path or modification time."""
    root = Path(adapter_path)
    if not root.is_dir():
        raise FileNotFoundError(f"Adapter directory does not exist: {root}")
    files = sorted(path for path in root.rglob("*") if path.is_file())
    if not files:
        raise ValueError(f"Adapter directory is empty: {root}")
    digest = hashlib.sha256()
    for path in files:
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "little"))
        digest.update(relative)
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest()


def _transformer_module(model: Any) -> Any:
    """Find the text transformer wrapped by SentenceTransformer's first module."""
    first = model[0] if hasattr(model, "__getitem__") else model
    for name in ("transformers_model", "auto_model", "model"):
        candidate = getattr(first, name, None)
        if candidate is not None and hasattr(candidate, "save_pretrained"):
            return candidate
    return first


def _module_names(model: Any) -> list[str]:
    return [name for name, _ in model.named_modules()]


def attach_lora_adapter(
    model: Any,
    *,
    rank: int = 8,
    alpha: int | None = None,
    dropout: float = 0.05,
    target_modules: tuple[str, ...] = ADAPTER_TARGETS,
) -> dict[str, Any]:
    """Attach verified PEFT adapters and freeze every non-adapter encoder weight."""
    import torch
    from peft import LoraConfig, TaskType

    if rank < 1 or dropout < 0 or dropout >= 1:
        raise ValueError("LoRA rank must be positive and dropout must be in [0, 1).")
    names = _module_names(model)
    matched = sorted(name for name in names if name.rsplit(".", 1)[-1] in set(target_modules))
    if not matched:
        raise ValueError(f"No requested LoRA target modules were found: {list(target_modules)}")
    module = _transformer_module(model)
    if not callable(getattr(model, "add_adapter", None)):
        raise TypeError("The encoder does not expose SentenceTransformer.add_adapter().")
    if hasattr(module, "peft_config") and getattr(module, "peft_config"):
        raise ValueError("The encoder already has a PEFT adapter attached.")
    model.add_adapter(LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        target_modules=list(target_modules),
        r=int(rank),
        lora_alpha=int(alpha if alpha is not None else rank * 2),
        lora_dropout=float(dropout),
    ))
    adapter_parameters: list[tuple[str, Any]] = []
    for name, parameter in model.named_parameters():
        is_adapter = "lora_" in name.casefold()
        parameter.requires_grad_(is_adapter)
        if is_adapter:
            adapter_parameters.append((name, parameter))
    if not adapter_parameters:
        raise RuntimeError("PEFT attached no trainable LoRA parameters.")
    frozen = [name for name, parameter in model.named_parameters() if parameter.requires_grad and "lora_" not in name.casefold()]
    if frozen:
        raise RuntimeError(f"Non-adapter encoder parameters remained trainable: {frozen[:5]}")
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for _, parameter in adapter_parameters)
    return {
        "rank": int(rank),
        "alpha": int(alpha if alpha is not None else rank * 2),
        "dropout": float(dropout),
        "target_modules": list(target_modules),
        "matched_module_names": matched,
        "matched_module_count": len(matched),
        "total_encoder_parameters": int(total),
        "trainable_adapter_parameters": int(trainable),
    }


def enable_gradient_checkpointing(model: Any) -> bool:
    """Enable transformer checkpointing with a frozen-input gradient hook when available."""
    base = _transformer_module(model)
    enable = getattr(base, "gradient_checkpointing_enable", None)
    if not callable(enable):
        return False
    enable()
    input_grads = getattr(base, "enable_input_require_grads", None)
    if callable(input_grads):
        input_grads()
    return True


def _model_device(model: Any) -> Any:
    import torch

    device = getattr(model, "device", None)
    if device is not None:
        return torch.device(device)
    try:
        return next(model.parameters()).device
    except (StopIteration, AttributeError):
        return torch.device("cpu")


def _to_device(value: Any, device: Any) -> Any:
    import torch

    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_device(item, device) for item in value)
    return value


def _normalized_tensor(embeddings: Any, dimension: int) -> Any:
    import torch
    import torch.nn.functional as functional

    if not isinstance(embeddings, torch.Tensor) or embeddings.ndim != 2 or embeddings.shape[1] < dimension:
        shape = tuple(embeddings.shape) if hasattr(embeddings, "shape") else type(embeddings).__name__
        raise ValueError(f"Encoder returned incompatible sentence embeddings: {shape}; requested {dimension} dimensions.")
    values = embeddings[:, :dimension].float()
    if not torch.isfinite(values).all():
        raise ValueError("Encoder returned NaN or infinite vectors.")
    norms = torch.linalg.vector_norm(values, ord=2, dim=-1, keepdim=True)
    if torch.any(~torch.isfinite(norms) | (norms <= 1e-12)):
        raise ValueError("Encoder returned a zero or invalid vector.")
    return functional.normalize(values, p=2, dim=-1)


def encode_text_batch(
    model: Any,
    titles: list[str],
    *,
    prompt_text: str = "",
    dimension: int,
    max_seq_length: int,
) -> Any:
    """Differentiable SentenceTransformer forward pass with the shared prompt path."""
    if max_seq_length < 1:
        raise ValueError("max_seq_length must be positive.")
    if hasattr(model, "max_seq_length"):
        model.max_seq_length = int(max_seq_length)
    device = _model_device(model)
    preprocess = getattr(model, "preprocess", None)
    if callable(preprocess):
        features = preprocess(titles, prompt=prompt_text or None)
    else:
        # Compatibility for a small offline test model; installed ST 6.1 uses preprocess.
        tokenize = getattr(model, "tokenize", None)
        if not callable(tokenize):
            raise TypeError("Encoder must provide SentenceTransformer.preprocess().")
        inputs = [f"{prompt_text}{title}" for title in titles]
        features = tokenize(inputs)
    output = model(_to_device(features, device))
    if isinstance(output, dict):
        embeddings = output.get("sentence_embedding")
    else:
        embeddings = getattr(output, "sentence_embedding", None)
    if embeddings is None:
        raise ValueError("Encoder forward pass did not return sentence_embedding.")
    return _normalized_tensor(embeddings, int(dimension))


def encode_texts(
    model: Any,
    titles: list[str] | np.ndarray,
    *,
    prompt_text: str = "",
    dimension: int,
    max_seq_length: int,
    batch_size: int = 64,
) -> np.ndarray:
    """Encode titles in bounded inference batches and return normalized float32 vectors."""
    import torch

    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    values = [str(title) for title in titles]
    chunks: list[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(values), batch_size):
            tensor = encode_text_batch(
                model, values[start : start + batch_size], prompt_text=prompt_text,
                dimension=dimension, max_seq_length=max_seq_length,
            )
            chunks.append(tensor.detach().cpu().numpy().astype(np.float32, copy=False))
    if not chunks:
        return np.empty((0, int(dimension)), dtype=np.float32)
    return np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)


def _python_rng_payload() -> dict[str, Any]:
    version, state, gaussian = random.getstate()
    return {"version": version, "state": list(state), "gaussian": gaussian}


def _restore_python_rng(payload: dict[str, Any]) -> None:
    random.setstate((int(payload["version"]), tuple(int(item) for item in payload["state"]), payload.get("gaussian")))


def _numpy_rng_payload() -> dict[str, Any]:
    name, state, position, has_gauss, cached = np.random.get_state()
    return {"name": name, "state": state.tolist(), "position": int(position), "has_gauss": int(has_gauss), "cached": float(cached)}


def _restore_numpy_rng(payload: dict[str, Any]) -> None:
    np.random.set_state((
        str(payload["name"]), np.asarray(payload["state"], dtype=np.uint32), int(payload["position"]),
        int(payload["has_gauss"]), float(payload["cached"]),
    ))


def _adapter_save_root(model: Any) -> Any:
    base = _transformer_module(model)
    if not callable(getattr(base, "save_pretrained", None)):
        raise TypeError("Underlying transformer does not expose save_pretrained().")
    return base


def load_lora_adapter(model: Any, adapter_path: str | Path, *, is_trainable: bool = True) -> None:
    """Load an adapter-only checkpoint onto an already-loaded pinned base model."""
    path = Path(adapter_path)
    if not path.is_dir() or not (path / "adapter_config.json").is_file() or not (path / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"Incomplete PEFT adapter directory: {path}")
    loader = getattr(model, "load_adapter", None)
    if not callable(loader):
        raise TypeError("SentenceTransformer encoder does not expose load_adapter().")
    loader(str(path), is_trainable=is_trainable)


def _save_adapter(model: Any, destination: Path) -> None:
    base = _adapter_save_root(model)
    destination.mkdir(parents=True, exist_ok=True)
    base.save_pretrained(str(destination), safe_serialization=True)
    config_path = destination / "adapter_config.json"
    weight_path = destination / "adapter_model.safetensors"
    if not config_path.is_file() or not weight_path.is_file():
        found = [path.name for path in destination.iterdir() if path.is_file()]
        raise RuntimeError(f"Adapter save did not produce PEFT adapter files: {found}")
    total_bytes = sum(path.stat().st_size for path in destination.iterdir() if path.is_file())
    if total_bytes > 64 * 1024 * 1024:
        raise RuntimeError(f"Adapter checkpoint unexpectedly contains {total_bytes:,} bytes; refusing to keep a full base model copy.")


def _atomic_replace_directory(stage: Path, destination: Path) -> None:
    backup = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.old")
    moved_old = False
    try:
        if destination.exists():
            os.replace(destination, backup)
            moved_old = True
        os.replace(stage, destination)
    except Exception:
        if moved_old and not destination.exists() and backup.exists():
            os.replace(backup, destination)
        raise
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
    if backup.exists():
        shutil.rmtree(backup, ignore_errors=True)


def _save_checkpoint(
    destination: Path,
    *,
    encoder: Any | None,
    head: Any,
    state: dict[str, Any],
    optimizer: Any | None = None,
    scheduler: Any | None = None,
    include_optimizer: bool = False,
) -> None:
    import torch
    from safetensors.torch import save_file

    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    stage.mkdir(parents=False, exist_ok=False)
    try:
        if encoder is not None:
            _save_adapter(encoder, stage / "adapter")
            checkpoint_state = {**state, "adapter_sha256": adapter_sha256(stage / "adapter")}
        else:
            checkpoint_state = dict(state)
        save_file({key: value.detach().to(device="cpu", dtype=torch.float32).contiguous() for key, value in head.state_dict().items()}, str(stage / "head.safetensors"))
        payload: dict[str, Any] = {"torch_rng_state": torch.get_rng_state().cpu()}
        if torch.cuda.is_available():
            payload["cuda_rng_states"] = [item.cpu() for item in torch.cuda.get_rng_state_all()]
        if include_optimizer:
            payload["optimizer_state"] = _checkpoint_safe_value(optimizer.state_dict()) if optimizer is not None else None
            payload["scheduler_state"] = _checkpoint_safe_value(scheduler.state_dict()) if scheduler is not None else None
        torch.save(payload, stage / "training_state.pt")
        atomic_write_json(stage / "metadata.json", {
            **checkpoint_state,
            "format_version": TRAINING_FORMAT_VERSION,
            "python_rng_state": _python_rng_payload(),
            "numpy_rng_state": _numpy_rng_payload(),
            "optimizer_saved": bool(include_optimizer),
        })
        _atomic_replace_directory(stage, destination)
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)


def _checkpoint_safe_value(value: Any) -> Any:
    """Convert NumPy scalars in optimizer/scheduler state to weights_only-safe Python values."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _checkpoint_safe_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_checkpoint_safe_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_checkpoint_safe_value(item) for item in value)
    return value


def _load_torch_checkpoint(path: Path, map_location: Any) -> dict[str, Any]:
    import torch

    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except Exception as exc:
        raise ValueError(f"Safe checkpoint loading failed for {path}; refusing unsafe deserialization: {exc}") from exc


def load_head_state(path: str | Path, head: Any, *, device: Any = "cpu") -> None:
    from safetensors.torch import load_file

    state = load_file(str(path), device=str(device))
    head.load_state_dict(state, strict=True)


def training_identity(
    *,
    model_spec: dict[str, Any],
    config: dict[str, Any],
    train_ids: list[str] | np.ndarray,
    train_titles: list[str] | np.ndarray,
    train_labels: Any,
    train_families: list[str] | np.ndarray,
    validation_ids: list[str] | np.ndarray,
    validation_labels: Any,
    validation_families: list[str] | np.ndarray,
) -> str:
    digest = hashlib.sha256()
    payload = json.dumps({"model": model_spec, "config": config}, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")
    digest.update(payload)
    for block in (train_ids, train_titles, np.asarray(train_labels).astype(int), train_families,
                  validation_ids, np.asarray(validation_labels).astype(int), validation_families):
        for value in np.asarray(block).astype(str).tolist():
            encoded = value.encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "little"))
            digest.update(encoded)
    return digest.hexdigest()


def _load_resume_state(path: Path, expected_identity: str, device: Any, head: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    from safetensors.torch import load_file

    metadata_path = path / "metadata.json"
    state_path = path / "training_state.pt"
    if not metadata_path.is_file() or not state_path.is_file():
        raise ValueError(f"Incomplete training checkpoint: {path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("format_version") != TRAINING_FORMAT_VERSION or metadata.get("identity") != expected_identity:
        raise ValueError("Resume checkpoint does not match this run's model, configuration, or frozen cohort.")
    head.load_state_dict(load_file(str(path / "head.safetensors"), device=str(device)), strict=True)
    return metadata, _load_torch_checkpoint(state_path, device)


def _write_metric_line(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _validation_embeddings(
    encoder: Any | None,
    texts: list[str],
    features: np.ndarray | None,
    *,
    prompt_text: str,
    dimension: int,
    max_seq_length: int,
    batch_size: int,
    device: Any,
) -> np.ndarray:
    if features is not None:
        result = np.asarray(features, dtype=np.float32)
        if result.ndim != 2 or result.shape[0] != len(texts) or result.shape[1] != dimension:
            raise ValueError("Frozen validation vectors are not aligned with validation titles.")
        if not np.isfinite(result).all() or not np.allclose(np.linalg.norm(result, axis=1), 1.0, atol=2e-3):
            raise ValueError("Frozen validation vectors must be finite and unit normalized.")
        return result
    if encoder is None:
        raise ValueError("An encoder or frozen validation vectors are required.")
    return encode_texts(
        encoder, texts, prompt_text=prompt_text, dimension=dimension,
        max_seq_length=max_seq_length, batch_size=batch_size,
    )


def train_bce_head(
    *,
    encoder: Any | None,
    head: Any,
    train_texts: list[str] | np.ndarray,
    train_labels: Any,
    train_ids: list[str] | np.ndarray,
    train_families: list[str] | np.ndarray,
    validation_texts: list[str] | np.ndarray,
    validation_labels: Any,
    validation_ids: list[str] | np.ndarray,
    validation_families: list[str] | np.ndarray,
    model_spec: dict[str, Any],
    config: dict[str, Any],
    run_dir: str | Path,
    train_vectors: Any | None = None,
    validation_vectors: Any | None = None,
    teacher_vectors: Any | None = None,
    resume: bool = False,
    deadline_monotonic: float | None = None,
) -> dict[str, Any]:
    """Train an FP32 BCE head, optionally with trainable LoRA adapters, saving exact-resume state."""
    import torch
    import torch.nn.functional as functional

    training_config = config["training"]
    texts = [str(value) for value in train_texts]
    val_texts = [str(value) for value in validation_texts]
    y_train = np.asarray(train_labels, dtype=np.float32)
    y_validation = np.asarray(validation_labels, dtype=np.int8)
    train_identifiers = np.asarray(train_ids).astype(str)
    val_identifiers = np.asarray(validation_ids).astype(str)
    train_group_ids = np.asarray(train_families).astype(str)
    val_group_ids = np.asarray(validation_families).astype(str)
    if not (len(texts) == len(y_train) == len(train_identifiers) == len(train_group_ids)):
        raise ValueError("Training titles, labels, product IDs and family IDs must align.")
    if not (len(val_texts) == len(y_validation) == len(val_identifiers) == len(val_group_ids)):
        raise ValueError("Validation titles, labels, product IDs and family IDs must align.")
    if not np.isin(y_train, (0, 1)).all() or not np.isin(y_validation, (0, 1)).all():
        raise ValueError("Training and validation labels must be binary.")
    overlap = set(train_group_ids).intersection(val_group_ids)
    if overlap:
        raise ValueError(f"Train and validation families overlap: {sorted(overlap)[:3]}")
    if not len(texts) or not len(val_texts):
        raise ValueError("Training and validation cohorts must be nonempty.")
    if not np.any(y_train == 1) or not np.any(y_train == 0):
        raise ValueError("BCE training requires positive and negative training examples.")
    if (not np.any(y_validation == 1) or not np.any(y_validation == 0)) and not training_config.get("allow_degenerate_validation", False):
        raise ValueError("Validation AP selection requires positive and negative validation examples.")

    seed = int(training_config.get("seed", config["experiment"]["seed"]))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = next(head.parameters()).device
    dimension = int(model_spec["dimension"])
    if head.in_features != dimension or head.out_features != 1:
        raise ValueError(f"BCE head must have shape ({dimension}, 1), got ({head.in_features}, {head.out_features}).")
    if encoder is None:
        if train_vectors is None or validation_vectors is None:
            raise ValueError("Frozen-head training requires train_vectors and validation_vectors.")
        x_train = np.asarray(train_vectors, dtype=np.float32)
        x_validation = np.asarray(validation_vectors, dtype=np.float32)
        for name, vectors, expected_rows in (("train", x_train, len(texts)), ("validation", x_validation, len(val_texts))):
            if vectors.shape != (expected_rows, dimension) or not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=2e-3):
                raise ValueError(f"Frozen {name} vectors must be aligned, finite, unit-normalized, and dimension {dimension}.")
    else:
        x_train = None
        x_validation = None
    teacher = None if teacher_vectors is None else np.asarray(teacher_vectors, dtype=np.float32)
    if teacher is not None and (teacher.shape != (len(texts), dimension) or not np.isfinite(teacher).all()):
        raise ValueError("Teacher vectors must align with training examples and requested embedding dimension.")

    trainable_encoder = [parameter for name, parameter in encoder.named_parameters() if parameter.requires_grad] if encoder is not None else []
    trainable_encoder_ids = {id(parameter) for parameter in trainable_encoder}
    if encoder is not None:
        if not trainable_encoder or any("lora_" not in name.casefold() for name, parameter in encoder.named_parameters() if parameter.requires_grad):
            raise ValueError("The encoder must have only LoRA adapter parameters trainable before training.")
    adapter_lr = float(training_config.get("adapter_learning_rate", 1e-4))
    head_lr = float(training_config.get("head_learning_rate", 3e-4))
    groups: list[dict[str, Any]] = []
    if trainable_encoder:
        groups.append({"params": trainable_encoder, "lr": adapter_lr, "name": "adapter"})
    groups.append({"params": list(head.parameters()), "lr": head_lr, "name": "head"})
    optimizer = torch.optim.AdamW(groups, weight_decay=float(training_config.get("weight_decay", 0.01)))
    max_steps = int(training_config.get("max_steps", 1))
    if max_steps < 1:
        raise ValueError("training.max_steps must be positive.")
    warmup_steps = max(0, min(max_steps - 1, round(max_steps * float(training_config.get("warmup_fraction", 0.05)))))

    def schedule(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return max(1e-8, float(step + 1) / warmup_steps)
        remaining = max(1, max_steps - warmup_steps)
        progress = min(1.0, max(0.0, (step - warmup_steps) / remaining))
        return float(max(0.0, 0.5 * (1.0 + np.cos(np.pi * progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    run_root = Path(run_dir)
    checkpoint_root = run_root / "checkpoints"
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    identity_config = {
        "training": training_config,
        "seed": seed,
    }
    identity = training_identity(
        model_spec=model_spec, config=identity_config,
        train_ids=train_identifiers, train_titles=texts, train_labels=y_train,
        train_families=train_group_ids, validation_ids=val_identifiers,
        validation_labels=y_validation, validation_families=val_group_ids,
    )
    prompt_text = str(model_spec.get("prompt_text", ""))
    max_sequence_length = int(training_config.get("max_seq_length", 96))
    batch_size = int(training_config.get("micro_batch_size", 4))
    accumulation = int(training_config.get("gradient_accumulation_steps", 8))
    if batch_size < 1 or accumulation < 1:
        raise ValueError("Microbatch size and gradient accumulation must be positive.")
    positive_weight_cfg = training_config.get("positive_weight", "sqrt")
    if positive_weight_cfg == "sqrt":
        positive_weight = min(float(training_config.get("positive_weight_cap", 20.0)), float(np.sqrt((len(y_train) - y_train.sum()) / max(1.0, y_train.sum()))))
    else:
        positive_weight = float(positive_weight_cfg)
    if positive_weight < 1.0 or not np.isfinite(positive_weight):
        raise ValueError("training.positive_weight must be 'sqrt' or a finite value at least 1.")
    pos_weight = torch.tensor([positive_weight], dtype=torch.float32, device=device)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    eval_batch_size = int(training_config.get("evaluation_batch_size", max(batch_size, 16)))
    eval_interval = max(1, int(training_config.get("validation_interval_steps", 25)))
    checkpoint_interval = max(1, int(training_config.get("checkpoint_interval_steps", eval_interval)))
    patience_limit = max(1, int(training_config.get("early_stopping_patience", 10)))
    min_delta = float(training_config.get("minimum_ap_improvement", 1e-6))
    max_epochs = int(training_config.get("max_epochs", 1000000))
    representation_lambda = float(training_config.get("representation_preservation_lambda", 0.0))
    if representation_lambda < 0:
        raise ValueError("Representation preservation weight cannot be negative.")
    latest = checkpoint_root / "latest"
    best = checkpoint_root / "best"
    start_step = 0
    epoch = 0
    cursor = 0
    best_ap = -float("inf")
    best_step = 0
    patience_count = 0
    history_path = run_root / "training_metrics.jsonl"
    resumed = False
    elapsed_before_resume = 0.0

    if resume:
        if not latest.is_dir():
            raise FileNotFoundError(f"Resume requested but latest checkpoint is missing: {latest}")
        metadata, saved = _load_resume_state(latest, identity, device, head)
        if encoder is not None:
            # The encoder is expected to have loaded this checkpoint's adapter before calling this function.
            adapter_hash = adapter_sha256(latest / "adapter")
            if adapter_hash != metadata.get("adapter_sha256"):
                raise ValueError("Latest LoRA adapter files do not match checkpoint metadata.")
        start_step = int(metadata["step"])
        epoch = int(metadata["epoch"])
        cursor = int(metadata["cursor"])
        best_ap = float(metadata["best_validation_ap"])
        best_step = int(metadata["best_step"])
        patience_count = int(metadata["patience_count"])
        examples_seen = int(metadata.get("examples_seen", 0))
        positives_seen = int(metadata.get("positives_seen", 0))
        elapsed_before_resume = max(
            0.0, float(metadata.get("cumulative_elapsed_seconds", metadata.get("elapsed_seconds", 0.0))),
        )
        optimizer_state = saved.get("optimizer_state")
        scheduler_state = saved.get("scheduler_state")
        if optimizer_state is None or scheduler_state is None:
            raise ValueError("Latest checkpoint lacks exact-resume optimizer or scheduler state.")
        optimizer.load_state_dict(optimizer_state)
        scheduler.load_state_dict(scheduler_state)
        torch.set_rng_state(saved["torch_rng_state"].cpu())
        if torch.cuda.is_available() and saved.get("cuda_rng_states"):
            torch.cuda.set_rng_state_all([state.cpu() for state in saved["cuda_rng_states"]])
        _restore_python_rng(metadata["python_rng_state"])
        _restore_numpy_rng(metadata["numpy_rng_state"])
        resumed = True
    else:
        examples_seen = 0
        positives_seen = 0

    def vectors_for(indices: np.ndarray, *, training: bool) -> Any:
        if encoder is None:
            source = x_train if training else x_validation
            return torch.as_tensor(source[indices], dtype=torch.float32, device=device)
        source_texts = texts if training else val_texts
        pieces = [
            encode_text_batch(encoder, [source_texts[int(index)] for index in indices[start : start + batch_size]],
                              prompt_text=prompt_text, dimension=dimension, max_seq_length=max_sequence_length)
            for start in range(0, len(indices), batch_size)
        ]
        return torch.cat(pieces, dim=0)

    def validation_ap() -> tuple[float | None, dict[str, Any]]:
        if encoder is not None:
            encoder.eval()
        head.eval()
        predictions: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(val_texts), eval_batch_size):
                indices = np.arange(start, min(start + eval_batch_size, len(val_texts)), dtype=np.int64)
                vectors = vectors_for(indices, training=False)
                logits = head(vectors.float()).reshape(-1)
                if not torch.isfinite(logits).all():
                    raise FloatingPointError("Validation produced non-finite logits.")
                predictions.append(torch.sigmoid(logits).cpu().numpy().astype(np.float64, copy=False))
        scores = np.concatenate(predictions) if predictions else np.empty(0, dtype=np.float64)
        metrics = compute_metrics(val_identifiers, y_validation, scores, ks=(100, 500, 1000))
        if encoder is not None:
            encoder.train()
        head.train()
        ap = metrics.get("average_precision")
        return (None if ap is None else float(ap)), metrics

    if encoder is not None:
        encoder.train()
    head.train()
    start_time = time.perf_counter()
    resume_start_step = start_step
    resume_start_examples_seen = examples_seen

    def total_elapsed_seconds() -> float:
        return elapsed_before_resume + max(0.0, time.perf_counter() - start_time)

    best_metadata = {
        "identity": identity,
        "step": start_step,
        "epoch": epoch,
        "cursor": cursor,
        "best_validation_ap": best_ap,
        "best_step": best_step,
        "patience_count": patience_count,
        "model_spec": model_spec,
        "cumulative_elapsed_seconds": total_elapsed_seconds(),
    }
    if not best.exists() and bool(training_config.get("include_initial_checkpoint", True)):
        initial_ap, initial_metrics = validation_ap()
        if initial_ap is not None:
            best_ap = initial_ap
            best_step = start_step
            best_metadata.update(best_validation_ap=best_ap, best_step=best_step, validation_metrics=initial_metrics)
            _save_checkpoint(best, encoder=encoder, head=head, state=best_metadata)
        if encoder is not None:
            encoder.train()
        head.train()

    status = "completed"
    while start_step < max_steps and epoch < max_epochs and patience_count < patience_limit:
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            status = "budget_exhausted"
            break
        if cursor >= len(texts):
            epoch += 1
            cursor = 0
            continue
        permutation = np.random.default_rng(seed + epoch).permutation(len(texts))
        micro_batches: list[np.ndarray] = []
        for _ in range(accumulation):
            if cursor >= len(texts):
                break
            end = min(cursor + batch_size, len(texts))
            micro_batches.append(permutation[cursor:end])
            cursor = end
        if not micro_batches:
            continue
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)
        update_started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        batch_losses: list[float] = []
        adapter_gradient_seen = False
        accumulated_rows = sum(len(batch_indices) for batch_indices in micro_batches)
        update_positives = 0
        for batch_indices in micro_batches:
            vectors = vectors_for(batch_indices, training=True).float()
            labels_tensor = torch.as_tensor(y_train[batch_indices], dtype=torch.float32, device=device)
            update_positives += int(np.asarray(y_train[batch_indices]).sum())
            logits = head(vectors).reshape(-1).float()
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Training produced non-finite logits.")
            loss = criterion(logits, labels_tensor)
            if representation_lambda > 0:
                if teacher is None:
                    raise ValueError("representation_preservation_lambda requires teacher_vectors.")
                teacher_batch = torch.as_tensor(teacher[batch_indices], dtype=torch.float32, device=device)
                cosine = functional.cosine_similarity(vectors, teacher_batch, dim=-1)
                loss = loss + representation_lambda * torch.mean(1.0 - cosine)
            if not torch.isfinite(loss):
                raise FloatingPointError("Training loss is non-finite.")
            (loss * (len(batch_indices) / accumulated_rows)).backward()
            batch_losses.append(float(loss.detach().cpu()))
        all_trainable = trainable_encoder + list(head.parameters())
        for parameter in all_trainable:
            if parameter.grad is not None:
                if not torch.isfinite(parameter.grad).all():
                    raise FloatingPointError("Training gradients contain NaN or infinity.")
                if parameter.grad.abs().sum().item() > 0:
                    if id(parameter) in trainable_encoder_ids:
                        adapter_gradient_seen = True
        if encoder is not None and not adapter_gradient_seen:
            raise RuntimeError("LoRA adapter received no nonzero gradient in an optimizer update.")
        head_gradient = [parameter.grad for parameter in head.parameters() if parameter.grad is not None]
        if not head_gradient or not any(float(gradient.abs().sum()) > 0 for gradient in head_gradient):
            raise RuntimeError("BCE head received no nonzero gradient in an optimizer update.")
        max_norm = float(training_config.get("gradient_clip_norm", 1.0))
        if max_norm > 0:
            torch.nn.utils.clip_grad_norm_(all_trainable, max_norm)
        optimizer.step()
        scheduler.step()
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
        update_seconds = max(1e-9, time.perf_counter() - update_started)
        start_step += 1
        examples_seen += accumulated_rows
        positives_seen += update_positives
        loss_value = float(np.mean(batch_losses))
        session_elapsed = max(0.0, time.perf_counter() - start_time)
        cumulative_elapsed = elapsed_before_resume + session_elapsed
        record: dict[str, Any] = {
            "step": start_step,
            "epoch": epoch,
            "cursor": cursor,
            "train_loss": loss_value,
            "positive_weight": positive_weight,
            "learning_rates": {group.get("name", str(index)): float(group["lr"]) for index, group in enumerate(optimizer.param_groups)},
            "elapsed_seconds": cumulative_elapsed,
            "session_elapsed_seconds": session_elapsed,
            "device": str(device),
            "train_rows": len(texts),
            "train_positives": int(y_train.sum()),
            "examples_seen": examples_seen,
            "positives_seen": positives_seen,
            "optimizer_update_seconds": update_seconds,
            "optimizer_steps_per_second": start_step / max(1e-9, cumulative_elapsed),
            "examples_per_second": examples_seen / max(1e-9, cumulative_elapsed),
            "optimizer_update_examples_per_second": accumulated_rows / update_seconds,
            "cuda_peak_memory_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" and torch.cuda.is_available() else 0,
            "cuda_peak_memory_reserved_bytes": int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" and torch.cuda.is_available() else 0,
        }
        validation_record: dict[str, Any] | None = None
        if start_step % eval_interval == 0 or start_step >= max_steps or cursor >= len(texts):
            ap, validation_metrics = validation_ap()
            validation_record = {"validation_ap": ap, "validation_metrics": validation_metrics}
            record.update(validation_record)
            if ap is not None and (ap > best_ap + min_delta or not best.exists()):
                best_ap = ap
                best_step = start_step
                patience_count = 0
                best_metadata = {
                    "identity": identity, "step": start_step, "epoch": epoch, "cursor": cursor,
                    "best_validation_ap": best_ap, "best_step": best_step, "patience_count": patience_count,
                    "model_spec": model_spec, "validation_metrics": validation_metrics,
                    "cumulative_elapsed_seconds": cumulative_elapsed,
                }
                _save_checkpoint(best, encoder=encoder, head=head, state=best_metadata)
            else:
                patience_count += 1
        _write_metric_line(history_path, record)
        current_state = {
            "identity": identity, "step": start_step, "epoch": epoch, "cursor": cursor,
            "best_validation_ap": best_ap, "best_step": best_step, "patience_count": patience_count,
            "model_spec": model_spec, "last_train_loss": loss_value,
            "examples_seen": examples_seen, "positives_seen": positives_seen,
            "cumulative_elapsed_seconds": cumulative_elapsed,
        }
        if validation_record is not None or start_step % checkpoint_interval == 0 or start_step >= max_steps:
            _save_checkpoint(latest, encoder=encoder, head=head, state=current_state,
                             optimizer=optimizer, scheduler=scheduler, include_optimizer=True)
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            status = "budget_exhausted"
            break
    if status == "completed" and start_step < max_steps and (epoch >= max_epochs or patience_count >= patience_limit):
        status = "early_stopped"
    final_session_elapsed = max(0.0, time.perf_counter() - start_time)
    final_elapsed = elapsed_before_resume + final_session_elapsed
    current_state = {
        "identity": identity, "step": start_step, "epoch": epoch, "cursor": cursor,
        "best_validation_ap": best_ap, "best_step": best_step, "patience_count": patience_count,
        "model_spec": model_spec, "examples_seen": examples_seen, "positives_seen": positives_seen,
        "cumulative_elapsed_seconds": final_elapsed,
    }
    _save_checkpoint(latest, encoder=encoder, head=head, state=current_state,
                     optimizer=optimizer, scheduler=scheduler, include_optimizer=True)
    return {
        "status": status,
        "steps": start_step,
        "best_step": best_step,
        "best_validation_ap": None if not np.isfinite(best_ap) else float(best_ap),
        "train_rows": len(texts),
        "train_positives": int(y_train.sum()),
        "examples_seen": examples_seen,
        "positives_seen": positives_seen,
        "validation_rows": len(val_texts),
        "validation_positives": int(y_validation.sum()),
        "positive_weight": positive_weight,
        "resumed": resumed,
        "checkpoint_latest": str(latest.resolve()),
        "checkpoint_best": str(best.resolve()),
        "elapsed_seconds": final_elapsed,
        "session_elapsed_seconds": final_session_elapsed,
        "optimizer_steps_per_second": start_step / max(1e-9, final_elapsed),
        "examples_per_second": examples_seen / max(1e-9, final_elapsed),
        "session_optimizer_steps_per_second": (start_step - resume_start_step) / max(1e-9, final_session_elapsed),
        "session_examples_per_second": (examples_seen - resume_start_examples_seen) / max(1e-9, final_session_elapsed),
        "peak_cuda_memory_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" and torch.cuda.is_available() else 0,
        "peak_cuda_memory_reserved_bytes": int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" and torch.cuda.is_available() else 0,
        "device": str(device),
        "adapter_sha256": adapter_sha256(best / "adapter") if encoder is not None and (best / "adapter").is_dir() else None,
    }

