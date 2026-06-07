"""Build a metric-centric JSON report from aggregate latex_tables.json.

Usage:
    python report.py eval_runs/final_postergen/aggregate/latex_tables.json report.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


SUMMARY_ID_KEYS = {"dataset", "method", "n"}
STAT_SUFFIXES = (".mean", ".std", ".ci95")


def _read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object at {path}")
    return data


def _write_json(path: Path, data: Dict[str, Any], indent: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)


def _method_key(row: Dict[str, Any], seen: Dict[str, int]) -> str:
    method = str(row.get("method") or "unknown_method")
    dataset = row.get("dataset")
    base = method if dataset in (None, "") else f"{method}"
    seen[base] = seen.get(base, 0) + 1
    if seen[base] == 1:
        return base
    suffix = dataset or f"row_{seen[base]}"
    return f"{base}::{suffix}"


def _collect_metric_names(summary_rows: Iterable[Dict[str, Any]]) -> List[str]:
    metrics = set()
    direct_numeric = set()
    for row in summary_rows:
        for key, value in row.items():
            if key in SUMMARY_ID_KEYS or key in {"n_valid", "n_failed"}:
                continue
            if key.endswith(".mean"):
                metrics.add(key[: -len(".mean")])
                continue
            if key.endswith(".std") or key.endswith(".ci95"):
                continue
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                direct_numeric.add(key)
    return sorted(metrics | direct_numeric)


def _metric_value(row: Dict[str, Any], metric: str) -> Dict[str, Any]:
    mean_key = f"{metric}.mean"
    std_key = f"{metric}.std"
    ci95_key = f"{metric}.ci95"
    if mean_key in row:
        return {
            "available": True,
            "mean": row.get(mean_key),
            "std": row.get(std_key),
            "ci95": row.get(ci95_key),
            "n": row.get("n"),
            "dataset": row.get("dataset"),
        }
    if metric in row and isinstance(row.get(metric), (int, float)) and not isinstance(row.get(metric), bool):
        return {
            "available": True,
            "mean": row.get(metric),
            "std": None,
            "ci95": None,
            "n": row.get("n"),
            "dataset": row.get("dataset"),
        }
    return {
        "available": False,
        "mean": None,
        "std": None,
        "ci95": None,
        "n": row.get("n"),
        "dataset": row.get("dataset"),
    }


def _metric_group(metric: str) -> str:
    parts = metric.split(".")
    if metric.startswith("internal.metrics.") and len(parts) >= 3:
        return ".".join(parts[:3])
    if metric.startswith("internal.vlm."):
        return "internal.vlm"
    if metric.startswith("paper2poster."):
        return ".".join(parts[:2])
    if metric.startswith("p2p."):
        return "p2p"
    if metric.startswith("internal."):
        return ".".join(parts[:2])
    return parts[0]


def _build_method_rows(summary_rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Tuple[str, Dict[str, Any]]]]:
    seen: Dict[str, int] = {}
    keyed_rows = []
    methods = []
    for row in summary_rows:
        key = _method_key(row, seen)
        keyed_rows.append((key, row))
        methods.append({
            "key": key,
            "method": row.get("method"),
            "dataset": row.get("dataset"),
            "n": row.get("n"),
        })
    return methods, keyed_rows


def build_report(input_data: Dict[str, Any], source: str) -> Dict[str, Any]:
    summary_rows = input_data.get("summary") or []
    if not isinstance(summary_rows, list):
        raise ValueError("Input JSON must contain a list field named 'summary'")

    methods, keyed_rows = _build_method_rows(summary_rows)
    metric_names = _collect_metric_names(summary_rows)
    metrics = []

    for metric in metric_names:
        method_scores = {
            method_key: _metric_value(row, metric)
            for method_key, row in keyed_rows
        }
        available_count = sum(1 for value in method_scores.values() if value["available"])
        metrics.append({
            "metric": metric,
            "group": _metric_group(metric),
            "available_method_count": available_count,
            "methods": method_scores,
        })

    return {
        "source": source,
        "run_status": input_data.get("run_status", {}),
        "method_count": len(methods),
        "metric_count": len(metrics),
        "methods": methods,
        "metrics": metrics,
        "pairwise_winrate": input_data.get("pairwise_winrate", []),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert aggregate latex_tables.json into a metric-centric method score report."
    )
    parser.add_argument("input_json", type=Path, help="Path to aggregate/latex_tables.json")
    parser.add_argument("output_json", type=Path, help="Path to write the report JSON")
    parser.add_argument("--indent", type=int, default=2, help="JSON indentation level")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    input_data = _read_json(args.input_json)
    report = build_report(input_data, str(args.input_json))
    _write_json(args.output_json, report, args.indent)
    print(
        f"[report] wrote {args.output_json} "
        f"({report['method_count']} methods, {report['metric_count']} metrics)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
