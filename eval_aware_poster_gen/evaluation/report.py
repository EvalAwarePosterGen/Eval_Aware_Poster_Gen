"""Reshape aggregate results into metric-by-method JSON."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

from eval_aware_poster_gen.manifest import read_json, write_json


def build_report(input_json: str | Path, output_json: str | Path) -> None:
    input_json = Path(input_json)
    output_json = Path(output_json)
    data = read_json(input_json, default={}) or {}
    summary = data.get("summary") or []
    metrics: Dict[str, Dict[str, Any]] = {}
    for row in summary:
        method = row.get("method")
        if not method:
            continue
        for key, value in row.items():
            if key in {"method", "dataset", "n"}:
                continue
            if key.endswith(".mean"):
                metric = key[:-5]
                metrics.setdefault(metric, {})[method] = value
    write_json(output_json, {"metrics": metrics, "source": str(input_json)})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create metric-by-method report JSON from latex_tables.json.")
    parser.add_argument("input_json")
    parser.add_argument("output_json")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    build_report(Path(args.input_json), Path(args.output_json))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
