"""Sequential dataset and artifact manifests."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List

from .config import ensure_dir


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: Any) -> None:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def copy_if_exists(src: Path | None, dst: Path) -> str | None:
    if not src or not src.exists():
        return None
    ensure_dir(dst.parent)
    shutil.copy2(src, dst)
    return str(dst)


def read_manifest(dataset_dir: Path) -> Dict[str, Any]:
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = read_json(manifest_path, default={})
    manifest["_root"] = str(dataset_dir.resolve())
    return manifest


def manifest_papers(manifest: Dict[str, Any], paper_ids: Iterable[str] | None = None) -> List[Dict[str, Any]]:
    wanted = {paper_id for paper_id in (paper_ids or []) if paper_id}
    papers = list(manifest.get("papers") or [])
    if wanted:
        papers = [paper for paper in papers if str(paper.get("paper_id")) in wanted]
    return sorted(papers, key=lambda paper: str(paper.get("paper_id")))


def paper_abs_path(root: Path, paper: Dict[str, Any], key: str) -> Path | None:
    value = paper.get(key)
    if not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else root / path


def split_csv(value: str | None) -> List[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def sequential_id(index: int) -> str:
    return f"{index:03d}"
