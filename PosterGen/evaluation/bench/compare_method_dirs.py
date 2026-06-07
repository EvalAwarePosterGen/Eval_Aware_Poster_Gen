"""Compare two method directories with paired metrics."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

try:
    from .aggregate_results import collect_rows_from_method_dirs, paired_compare_rows
    from .common import ensure_dir, write_csv, write_json
except ImportError:  # pragma: no cover - direct script execution
    from aggregate_results import collect_rows_from_method_dirs, paired_compare_rows
    from common import ensure_dir, write_csv, write_json


def _split_csv(value: str | None) -> List[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def compare_method_dirs(args: argparse.Namespace) -> int:
    baseline_dir = Path(args.baseline_dir).resolve()
    candidate_dir = Path(args.candidate_dir).resolve()
    baseline = args.baseline_name or baseline_dir.name
    candidate = args.candidate_name or candidate_dir.name
    output_dir = ensure_dir(Path(args.output_dir).resolve() if args.output_dir else candidate_dir.parent / f"compare_{candidate}_vs_{baseline}")

    rows = collect_rows_from_method_dirs(
        [(baseline, baseline_dir), (candidate, candidate_dir)],
        dataset=args.dataset,
    )
    metrics = _split_csv(args.metrics)
    lower_is_better = _split_csv(args.lower_is_better)
    result = paired_compare_rows(rows, baseline, candidate, metrics, lower_is_better)

    write_csv(output_dir / "paired_summary.csv", result["summary"])
    write_csv(output_dir / "paired_per_paper.csv", result["per_paper"])
    write_json(output_dir / "paired_comparison.json", result)
    print(f"[compare-method-dirs] rows={len(rows)} -> {output_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare two normalized method directories by path.")
    parser.add_argument("--baseline_dir", required=True)
    parser.add_argument("--candidate_dir", required=True)
    parser.add_argument("--baseline_name", default=None)
    parser.add_argument("--candidate_name", default=None)
    parser.add_argument("--dataset", default=None)
    parser.add_argument(
        "--metrics",
        default="internal.overall_score,internal.metrics.layout.layout_health,internal.metrics.design.readability_proxy,internal.vlm.visual_hierarchy_norm,internal.vlm.readability_norm",
    )
    parser.add_argument("--lower_is_better", default="")
    parser.add_argument("--output_dir", default=None)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return compare_method_dirs(args)


if __name__ == "__main__":
    raise SystemExit(main())
