"""Installable CLI: python -m bestseller {doctor,prepare,train,evaluate,predict,run}."""

from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
import time
from pathlib import Path
from typing import Any

from bestseller_discovery.workflow import (
    _write_run_report,
    evaluate_run,
    execute_run,
    load_config_from_saved,
    load_experiment_config,
    predict_supplier,
    prepare,
    train,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _preset_path(value: str | None) -> Path | None:
    if not value:
        return None
    candidate = Path(value).expanduser()
    if candidate.is_file():
        return candidate.resolve()
    return (PROJECT_ROOT / "configs" / "presets" / f"{value}.json").resolve()


def _add_experiment_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default=None, help="Base experiment JSON; defaults to configs/default.json.")
    parser.add_argument("--preset", default=None, help="Preset name or JSON path (smoke, 2h, 5h, 24h).")
    parser.add_argument("--data", default=None, help="Source CSV or ZIP; overrides BESTSELLER_DATA and config source.")


def _add_training_overrides(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--method", choices=("lora_bce", "linear_probe"), default=None)
    parser.add_argument("--max-runtime-seconds", type=float, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--train-examples", type=int, default=None, help="Approximate label-independent row cap; complete families are retained.")
    parser.add_argument("--eval-examples", type=int, default=None, help="Approximate validation and test row cap; complete families are retained.")
    parser.add_argument("--micro-batch-size", type=int, default=None)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None, help="Set both adapter and classification-head learning rates.")
    parser.add_argument("--adapter-learning-rate", type=float, default=None)
    parser.add_argument("--head-learning-rate", type=float, default=None)
    parser.add_argument("--lora-rank", type=int, default=None)
    parser.add_argument("--dimension", type=int, default=None)
    parser.add_argument("--validation-interval-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--selection-metric", choices=("validation_ap",), default=None)
    parser.add_argument("--allow-cpu", action="store_true", help="Explicitly allow a CUDA-required long preset to run on CPU.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train and evaluate frozen or LoRA-adapted bestseller discovery models.")
    commands = parser.add_subparsers(dest="command", required=True)

    doctor = commands.add_parser("doctor", help="Report local data, dependency, memory and CUDA readiness.")
    _add_experiment_args(doctor)

    prepare_parser = commands.add_parser("prepare", help="Reuse or create the full family-grouped prepared dataset.")
    _add_experiment_args(prepare_parser)

    train_parser = commands.add_parser("train", help="Prepare/reuse data, train a frozen probe or LoRA encoder, and evaluate by default.")
    _add_experiment_args(train_parser)
    train_parser.add_argument("--run-dir", default=None)
    train_parser.add_argument("--resume", nargs="?", const="", default=None, metavar="RUN_DIR")
    train_parser.add_argument("--skip-evaluate", action="store_true")
    _add_training_overrides(train_parser)

    evaluate_parser = commands.add_parser("evaluate", help="Evaluate a saved run using its frozen train/validation/test cohorts.")
    evaluate_parser.add_argument("--run-dir", required=True)

    predict_parser = commands.add_parser("predict", help="Score a label-free supplier CSV with a validation-selected run method.")
    predict_parser.add_argument("--run-dir", required=True)
    predict_parser.add_argument("--input", required=True)
    predict_parser.add_argument("--output", default=None, help="Defaults to <run-dir>/predictions/<scoring>.csv.")
    predict_parser.add_argument("--scoring", choices=("head", "adapted_knn", "adapted_positive", "frozen_knn"), default="head")
    predict_parser.add_argument("--top-k", type=int, default=None, help="Number of supplier rows to mark recommended (default 500).")
    predict_parser.add_argument("--neighbors", type=int, default=3, help="Positive examples attached as evidence per supplier row.")

    run_parser = commands.add_parser("run", help="Run preflight, preparation, training, validation lock and held-out evaluation.")
    _add_experiment_args(run_parser)
    run_parser.add_argument("--run-dir", default=None)
    _add_training_overrides(run_parser)

    return parser


def _apply_overrides(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    training = config.setdefault("training", {})
    cohort = config.setdefault("cohort", {})
    run = config.setdefault("run", {})
    for arg_name, config_name in (
        ("max_steps", "max_steps"),
        ("micro_batch_size", "micro_batch_size"),
        ("gradient_accumulation_steps", "gradient_accumulation_steps"),
        ("lora_rank", "lora_rank"),
        ("validation_interval_steps", "validation_interval_steps"),
    ):
        value = getattr(args, arg_name, None)
        if value is not None:
            training[config_name] = value
    if getattr(args, "learning_rate", None) is not None:
        training["adapter_learning_rate"] = args.learning_rate
        training["head_learning_rate"] = args.learning_rate
    for arg_name in ("adapter_learning_rate", "head_learning_rate"):
        value = getattr(args, arg_name, None)
        if value is not None:
            training[arg_name] = value
    if getattr(args, "selection_metric", None):
        training["selection_metric"] = args.selection_metric
    if getattr(args, "train_examples", None) is not None:
        cohort["max_train_rows"] = args.train_examples
    if getattr(args, "eval_examples", None) is not None:
        cohort["max_validation_rows"] = args.eval_examples
        cohort["max_test_rows"] = args.eval_examples
    if getattr(args, "max_runtime_seconds", None) is not None:
        run["max_runtime_seconds"] = args.max_runtime_seconds
    if getattr(args, "allow_cpu", False):
        run["allow_cpu"] = True
    if getattr(args, "seed", None) is not None:
        config.setdefault("training", {})["seed"] = args.seed
    if getattr(args, "dimension", None) is not None:
        for spec in config["models"]["models"]:
            if not config.get("training", {}).get("model_names") or spec["name"] in config["training"]["model_names"]:
                spec["dimension"] = args.dimension
    return config


def _source_override(config: dict[str, Any], data: str | None) -> dict[str, Any]:
    if data:
        config["source"]["archive"] = str(Path(data).expanduser().resolve())
    return config


def _ensure_smoke_fixture(preset_file: Path | None) -> None:
    if preset_file is None:
        return
    preset = json.loads(preset_file.read_text(encoding="utf-8"))
    base = (preset_file.parent / preset.get("base_config", "")).resolve()
    if preset.get("name") != "smoke" or base.is_file():
        return
    fixture_script = PROJECT_ROOT / "scripts" / "create_smoke_fixture.py"
    if not fixture_script.is_file():
        raise FileNotFoundError(f"Synthetic smoke fixture generator is missing: {fixture_script}")
    previous = Path.cwd()
    try:
        os.chdir(PROJECT_ROOT)
        runpy.run_path(str(fixture_script), run_name="__main__")
    finally:
        os.chdir(previous)


def _check_cuda_requirement(config: dict[str, Any]) -> None:
    import torch

    if config.get("requires_cuda") and not torch.cuda.is_available() and not config.get("run", {}).get("allow_cpu", False):
        raise RuntimeError("This preset requires CUDA. Use --allow-cpu only when you explicitly accept the slower CPU run.")


def _print(value: Any) -> None:
    print(json.dumps(value, indent=2, default=str), flush=True)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command in {"evaluate", "predict"}:
        if args.command == "evaluate":
            _print(evaluate_run(args.run_dir))
        else:
            output = args.output or str(Path(args.run_dir) / "predictions" / f"{args.scoring}.csv")
            _print(predict_supplier(args.run_dir, args.input, output, scoring=args.scoring, top_k=args.top_k, neighbors=args.neighbors))
        return 0

    if args.command == "train" and args.resume is not None:
        resume_dir = Path(args.resume).expanduser() if args.resume else Path(args.run_dir).expanduser() if args.run_dir else None
        if resume_dir is None:
            raise ValueError("--resume requires a run directory, either as its value or through --run-dir.")
        if args.data:
            raise ValueError("--data cannot change the source while resuming; the original frozen run cohort is reused.")
        run_config_path = resume_dir.resolve() / "run_config.json"
        if not run_config_path.is_file():
            raise FileNotFoundError(f"Saved run configuration is missing: {run_config_path}")
        config = load_config_from_saved(json.loads(run_config_path.read_text(encoding="utf-8")))
        preset = {}
        args.run_dir = str(resume_dir.resolve())
        args.resume = True
    else:
        preset_file = _preset_path(args.preset)
        _ensure_smoke_fixture(preset_file)
        config, preset = load_experiment_config(args.config, preset_file)
        config = _source_override(config, args.data)

    if args.command == "doctor":
        from bestseller_discovery.doctor import hardware_preflight

        _print(hardware_preflight(config, preset))
        return 0
    config = _apply_overrides(config, args)

    if args.command == "prepare":
        _print(prepare(config, source_path=args.data))
        return 0
    if args.command == "run":
        _check_cuda_requirement(config)
        from bestseller_discovery.doctor import hardware_preflight

        _print({"preflight": hardware_preflight(config, preset)})
        _print(execute_run(config, source_path=args.data, run_dir=args.run_dir, method=args.method))
        return 0
    if args.command == "train":
        _check_cuda_requirement(config)
        total_seconds = float(config.get("run", {}).get("max_runtime_seconds", 7200))
        deadline = time.monotonic() + total_seconds
        prepared = {"status": "reusing_frozen_run_cohort"}
        if not args.resume:
            prepared = prepare(config, source_path=args.data)
        reserve = 0.0 if args.skip_evaluate else max(0.0, float(config.get("run", {}).get("evaluation_reserve_seconds", 900)))
        trained = train(
            config, run_dir=args.run_dir, resume=bool(args.resume), method=args.method,
            deadline_monotonic=deadline,
            evaluation_reserve_seconds=None if args.skip_evaluate else reserve,
        )
        if args.skip_evaluate:
            evaluation = {"status": "skipped_by_user"}
        else:
            try:
                evaluation = evaluate_run(trained["run_dir"], deadline_monotonic=deadline)
            except TimeoutError as exc:
                evaluation = {"status": "budget_exhausted_during_evaluation", "reason": str(exc)}
        _write_run_report(trained["run_dir"], evaluation)
        _print({"prepared": prepared, "training": trained, "evaluation": evaluation, "run_dir": trained["run_dir"]})
        return 0
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
