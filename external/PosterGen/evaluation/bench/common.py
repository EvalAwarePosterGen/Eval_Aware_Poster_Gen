"""Shared helpers for benchmark download, generation, evaluation, and aggregation."""

from __future__ import annotations

import csv
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


BENCH_DIR = Path(__file__).resolve().parent
EVALUATION_DIR = BENCH_DIR.parent
POSTERGEN_ROOT = EVALUATION_DIR.parent
PROJECT_ROOT = POSTERGEN_ROOT.parent
EVAL_RUNS_ROOT = POSTERGEN_ROOT / "eval_runs"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def run_root(run_id: str) -> Path:
    return ensure_dir(EVAL_RUNS_ROOT / run_id)


def dataset_root(run_id: str, dataset: str) -> Path:
    return ensure_dir(run_root(run_id) / "datasets" / dataset)


def methods_root(run_id: str) -> Path:
    return ensure_dir(run_root(run_id) / "methods")


def method_paper_dir(run_id: str, method: str, paper_id: str) -> Path:
    return ensure_dir(methods_root(run_id) / method / paper_id)


def safe_id(value: str, max_len: int = 140) -> str:
    cleaned = re.sub(r"[\\/:*?\"<>|\r\n\t]+", "_", value.strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ._")
    if not cleaned:
        cleaned = "paper"
    return cleaned[:max_len].rstrip(" ._")


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: Any):
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def append_jsonl(path: Path, row: Dict[str, Any]):
    ensure_dir(path.parent)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_csv(path: Path, rows: List[Dict[str, Any]]):
    ensure_dir(path.parent)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def copy_file(src: Path, dst: Path) -> Optional[Path]:
    if not src or not src.exists():
        return None
    ensure_dir(dst.parent)
    shutil.copy2(src, dst)
    return dst


def copy_tree(src: Path, dst: Path):
    if not src.exists():
        return
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def find_poster_png(output_dir: Path, poster_name: Optional[str] = None) -> Optional[Path]:
    if not output_dir.exists():
        return None
    if poster_name:
        expected = output_dir / f"{poster_name}.png"
        if expected.exists():
            return expected
    pngs = [
        path for path in output_dir.glob("*.png")
        if path.name.lower() not in {"qr_code.png"} and path.is_file()
    ]
    if not pngs:
        return None
    pngs.sort(key=lambda path: path.stat().st_size, reverse=True)
    return pngs[0]


def find_poster_pptx(output_dir: Path, poster_name: Optional[str] = None) -> Optional[Path]:
    if not output_dir.exists():
        return None
    if poster_name:
        expected = output_dir / f"{poster_name}.pptx"
        if expected.exists():
            return expected
    pptxs = [path for path in output_dir.glob("*.pptx") if path.is_file()]
    if not pptxs:
        return None
    pptxs.sort(key=lambda path: path.stat().st_size, reverse=True)
    return pptxs[0]


def normalize_score(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(score) or math.isinf(score):
        return None
    if score > 1.0 and score <= 10.0:
        score = score / 10.0
    elif score > 10.0 and score <= 100.0:
        score = score / 100.0
    return score


def to_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def flatten(prefix: str, data: Any) -> Dict[str, Any]:
    if isinstance(data, dict):
        result: Dict[str, Any] = {}
        for key, value in data.items():
            next_prefix = f"{prefix}.{key}" if prefix else str(key)
            result.update(flatten(next_prefix, value))
        return result
    if isinstance(data, list):
        return {f"{prefix}.count": len(data)}
    return {prefix: data}


def summarize_numeric(rows: List[Dict[str, Any]], group_keys: List[str]) -> List[Dict[str, Any]]:
    groups: Dict[tuple, List[Dict[str, Any]]] = {}
    for row in rows:
        key = tuple(row.get(group_key) for group_key in group_keys)
        groups.setdefault(key, []).append(row)

    summaries = []
    for key, group_rows in groups.items():
        out = {group_keys[i]: key[i] for i in range(len(group_keys))}
        out["n"] = len(group_rows)
        numeric_keys = sorted({
            field
            for row in group_rows
            for field, value in row.items()
            if field not in group_keys and to_float(value) is not None
        })
        for field in numeric_keys:
            values = [to_float(row.get(field)) for row in group_rows]
            values = [value for value in values if value is not None]
            if not values:
                continue
            mean = statistics.fmean(values)
            out[f"{field}.mean"] = mean
            out[f"{field}.std"] = statistics.stdev(values) if len(values) > 1 else 0.0
            out[f"{field}.ci95"] = 1.96 * out[f"{field}.std"] / math.sqrt(len(values)) if len(values) > 1 else 0.0
        summaries.append(out)
    return summaries


def run_command(
    command: List[str],
    cwd: Path,
    env: Optional[Dict[str, str]] = None,
    dry_run: bool = False,
) -> int:
    printable = " ".join(str(part) for part in command)
    print(f"[bench] cwd={cwd}")
    print(f"[bench] {printable}")
    if dry_run:
        return 0
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    completed = subprocess.run(command, cwd=str(cwd), env=merged_env)
    return int(completed.returncode)


def python_executable() -> str:
    return sys.executable or "python"
