"""Configuration loading and path helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    config["_config_path"] = str(config_path)
    project_root_value = Path(config.get("project_root", "..")).expanduser()
    project_root = (project_root_value if project_root_value.is_absolute() else config_path.parent / project_root_value).resolve()
    config["project_root"] = str(project_root)
    for section, key in (("source", "archive"), ("output", "root"), ("models", "cache_dir"), ("models", "hf_home")):
        value = config.get(section, {}).get(key)
        if value is not None:
            candidate = Path(value).expanduser()
            config[section][key] = str(candidate if candidate.is_absolute() else project_root / candidate)
    source = config.get("source", {})
    source.setdefault("member", "amz_uk_processed_data.csv")
    source.setdefault("chunk_rows", 50000)
    source.setdefault("columns", {})
    for key, default in {
        "asin": "asin",
        "title": "title",
        "image": "imgUrl",
        "category": "categoryName",
        "label": "isBestSeller",
        "purchase": "boughtInLastMonth",
    }.items():
        source["columns"].setdefault(key, default)
    return config


def require_config(config: dict[str, Any], *path: str) -> Any:
    value: Any = config
    for part in path:
        if not isinstance(value, dict) or part not in value:
            raise ValueError(f"Missing required config value: {'.'.join(path)}")
        value = value[part]
    return value

