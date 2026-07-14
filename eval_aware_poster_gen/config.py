"""Configuration helpers for EvalAwarePosterGen CLIs."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

import yaml
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = Path(__file__).resolve().parent


def load_env() -> None:
    """Load project/package .env files without overriding the process environment."""
    for env_path in (PROJECT_ROOT / ".env", PACKAGE_ROOT / ".env"):
        if env_path.exists():
            load_dotenv(env_path, override=False)


def load_yaml(path: str | Path) -> Dict[str, Any]:
    config_path = Path(path)
    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    data["_config_path"] = str(config_path.resolve())
    data["_config_dir"] = str(config_path.resolve().parent)
    return data


def resolve_path(value: str | Path | None, base_dir: str | Path | None = None) -> Path | None:
    if value is None:
        return None
    path = Path(value)
    if path.is_absolute():
        return path
    base = Path(base_dir) if base_dir else PROJECT_ROOT
    return (base / path).resolve()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def configured_model(config: Dict[str, Any], section: str, default: str) -> str:
    models = config.get("models") or {}
    return str(models.get(section) or default)
