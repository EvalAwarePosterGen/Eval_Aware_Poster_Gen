"""Aggregate normalized benchmark artifacts and evaluation outputs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

VLM_SCORE_NORMALIZATION_VERSION = "vlm_score_norm_v1"

try:
    from .common import (
        flatten,
        methods_root,
        normalize_score,
        read_json,
        read_jsonl,
        run_root,
        summarize_numeric,
        to_float,
        write_csv,
        write_json,
    )
except ImportError:  # pragma: no cover - direct script execution
    from common import (
        flatten,
        methods_root,
        normalize_score,
        read_json,
        read_jsonl,
        run_root,
        summarize_numeric,
        to_float,
        write_csv,
        write_json,
    )


def _put(row: Dict[str, Any], key: str, value: Any):
    if isinstance(value, (dict, list)):
        return
    row[key] = value


def _merge_numeric(row: Dict[str, Any], prefix: str, data: Any):
    for key, value in flatten(prefix, data).items():
        if to_float(value) is not None:
            row[key] = value


def _merge_internal(row: Dict[str, Any], paper_dir: Path):
    content_dir = paper_dir / "content"
    metric_scores = read_json(content_dir / "metric_scores.json", default={})
    if metric_scores:
        _merge_numeric(row, "internal.metrics", metric_scores)
        _put(row, "internal.overall_score", metric_scores.get("overall_score"))

    eval_summary = read_json(content_dir / "eval_aware_summary.json", default={})
    if eval_summary:
        _put(row, "internal.optimizer_rounds", eval_summary.get("optimizer_rounds"))
        _put(row, "internal.repair_count", eval_summary.get("repair_count"))

    repair_actions = read_json(content_dir / "repair_actions.json", default=[])
    if isinstance(repair_actions, list):
        _put(row, "internal.repair_actions.count", len(repair_actions))

    post_vlm = read_json(content_dir / "post_render_vlm_report.json", default={})
    if post_vlm:
        _put(row, "internal.vlm.status", post_vlm.get("status"))
        _put(row, "internal.vlm.score_scale_detected", post_vlm.get("score_scale_detected"))
        _put(row, "internal.vlm.score_normalization_version", post_vlm.get("score_normalization_version"))
        visual_scores = post_vlm.get("visual_scores", {})
        if (
            post_vlm.get("score_normalization_version") == VLM_SCORE_NORMALIZATION_VERSION
            and isinstance(visual_scores, dict)
        ):
            for key, value in visual_scores.items():
                score = to_float(value)
                if score is not None and 0.0 <= score <= 1.0:
                    _put(row, f"internal.vlm.{key}", score)
                    _put(row, f"internal.vlm.{key}_norm", score)

    timing = read_json(paper_dir / "timing_cost_log.json", default={})
    if not timing:
        timing = read_json(paper_dir / "method_meta.json", default={})
        _put(row, "runtime_seconds", timing.get("runtime_seconds"))
        _put(row, "total_api_calls", timing.get("total_api_calls"))
        _put(row, "total_tokens", timing.get("total_tokens"))
    else:
        overall = timing.get("overall", {})
        _put(row, "runtime_seconds", overall.get("total_runtime_seconds"))
        _put(row, "total_api_calls", overall.get("total_api_calls"))
        _put(row, "total_tokens", overall.get("total_tokens"))


def _merge_paper2poster(
    row: Dict[str, Any],
    root: Path,
    method: str,
    paper_id: str,
    metrics: Optional[Set[str]] = None,
):
    result_dir = root / "results" / "paper2poster" / method / paper_id
    _merge_paper2poster_result_dir(row, result_dir, metrics=metrics)


def _paper2poster_metric_set(value: Optional[str]) -> Optional[Set[str]]:
    if not value or str(value).strip().lower() in {"all", "*"}:
        return None
    return {item.strip() for item in str(value).split(",") if item.strip()}


def _metric_allowed(metrics: Optional[Set[str]], metric: str) -> bool:
    return metrics is None or metric in metrics


def _merge_paper2poster_result_dir(row: Dict[str, Any], result_dir: Path, metrics: Optional[Set[str]] = None):
    qa = read_json(result_dir / "overall_qa_result.json", default={}) if _metric_allowed(metrics, "qa") else {}
    if qa:
        _put(row, "paper2poster.qa.avg_detail_accuracy", qa.get("avg_detail_accuracy"))
        _put(row, "paper2poster.qa.avg_understanding_accuracy", qa.get("avg_understanding_accuracy"))

    judge = read_json(result_dir / "judge_result.json", default={}) if _metric_allowed(metrics, "judge") else {}
    if judge:
        for key in ("overall_average", "aesthetic_average", "information_average"):
            value = judge.get(key)
            _put(row, f"paper2poster.judge.{key}", value)
            norm = normalize_score(value)
            if norm is not None:
                _put(row, f"paper2poster.judge.{key}_norm", norm)

    aesthetic = read_json(result_dir / "aesthetic_judge_result.json", default={}) if _metric_allowed(metrics, "aesthetic_judge") else {}
    if aesthetic:
        value = aesthetic.get("aesthetic_average")
        _put(row, "paper2poster.aesthetic_judge.aesthetic_average", value)
        norm = normalize_score(value)
        if norm is not None:
            _put(row, "paper2poster.aesthetic_judge.aesthetic_average_norm", norm)

    stats = read_json(result_dir / "stats_result.json", default={}) if _metric_allowed(metrics, "stats") else {}
    if stats:
        _merge_numeric(row, "paper2poster.stats", stats)

    for filename, key in (
        ("word_count.json", "paper2poster.word_count"),
        ("token_count.json", "paper2poster.token_count"),
        ("figure_count.json", "paper2poster.figure_count"),
    ):
        metric = key.split(".")[-1]
        if not _metric_allowed(metrics, metric):
            continue
        data = read_json(result_dir / filename, default={})
        if data:
            _put(row, key, data.get(metric))


def _merge_p2p(row: Dict[str, Any], root: Path, method: str, paper_id: str):
    result = read_json(root / "results" / "p2p" / method / paper_id / "p2p_result.json", default={})
    _merge_p2p_result(row, result)


def _merge_p2p_result(row: Dict[str, Any], result: Dict[str, Any]):
    if not result:
        return
    _put(row, "p2p.common_score", result.get("common_score"))
    _put(row, "p2p.specific_score", result.get("specific_score"))
    if result.get("checklist") is not None:
        _put(row, "p2p.checklist_raw", result.get("checklist"))
        norm = normalize_score(result.get("checklist"))
        if norm is not None:
            _put(row, "p2p.checklist_norm", norm)
    _put(row, "p2p.human_score", result.get("human"))
    image_metrics = result.get("image_metrics", {})
    if isinstance(image_metrics, dict):
        _put(row, "p2p.pairwise_judge", image_metrics.get("judge"))
    text_metrics = result.get("text_metrics", {})
    if isinstance(text_metrics, dict):
        _merge_numeric(row, "p2p.text", text_metrics)


def _has_any_score(root: Path, method: str, paper_id: str, paper_dir: Path) -> bool:
    metric_scores = read_json(paper_dir / "content" / "metric_scores.json", default={})
    if to_float(metric_scores.get("overall_score")) is not None:
        return True
    post_vlm = read_json(paper_dir / "content" / "post_render_vlm_report.json", default={})
    if isinstance(post_vlm.get("visual_scores"), dict) and post_vlm.get("visual_scores"):
        return True
    if (root / "results" / "paper2poster" / method / paper_id).exists():
        return True
    if (root / "results" / "p2p" / method / paper_id / "p2p_result.json").exists():
        return True
    return False


def _artifact_invalid_reason(paper_dir: Path, meta: Dict[str, Any], root: Optional[Path] = None, method: Optional[str] = None) -> Optional[str]:
    if not (paper_dir / "method_meta.json").exists():
        return "missing_method_meta"
    if not meta.get("dataset"):
        return "missing_dataset"
    if not (paper_dir / "poster.png").exists():
        return "missing_poster_png"
    if root is not None:
        paper_id = str(meta.get("paper_id") or paper_dir.name)
        method_name = str(method or meta.get("method") or paper_dir.parent.name)
        if not _has_any_score(root, method_name, paper_id, paper_dir):
            return "missing_any_scores"
    else:
        metric_scores = read_json(paper_dir / "content" / "metric_scores.json", default={})
        if to_float(metric_scores.get("overall_score")) is None:
            return "missing_valid_metric_scores"
    return None


def collect_invalid_artifacts(run_id: str) -> List[Dict[str, Any]]:
    invalids = []
    seen = set()
    root = run_root(run_id)
    methods_dir = methods_root(run_id)
    if methods_dir.exists():
        for method_dir in sorted(methods_dir.iterdir()):
            if not method_dir.is_dir():
                continue
            method = method_dir.name
            for paper_dir in sorted(method_dir.iterdir()):
                if not paper_dir.is_dir():
                    continue
                meta = read_json(paper_dir / "method_meta.json", default={})
                reason = _artifact_invalid_reason(paper_dir, meta, root=root, method=method)
                if not reason:
                    continue
                row = {
                    "dataset": meta.get("dataset"),
                    "method": meta.get("method") or method,
                    "paper_id": meta.get("paper_id") or paper_dir.name,
                    "reason": reason,
                    "artifact_dir": str(paper_dir),
                }
                key = (row["dataset"], row["method"], row["paper_id"], row["reason"])
                seen.add(key)
                invalids.append(row)

    for failure in read_jsonl(root / "generation_failures.jsonl"):
        row = {
            "dataset": failure.get("dataset"),
            "method": failure.get("method"),
            "paper_id": failure.get("paper_id"),
            "reason": f"generation_failed_return_code_{failure.get('return_code')}",
            "artifact_dir": failure.get("output_dir"),
        }
        key = (row["dataset"], row["method"], row["paper_id"], row["reason"])
        if key not in seen:
            invalids.append(row)
            seen.add(key)

    for failure in read_jsonl(root / "paper2poster_generation_failures.jsonl"):
        reason = failure.get("reason") or f"paper2poster_generation_failed_return_code_{failure.get('return_code')}"
        row = {
            "dataset": failure.get("dataset"),
            "method": failure.get("method"),
            "paper_id": failure.get("paper_id"),
            "reason": reason,
            "artifact_dir": failure.get("target_dir") or failure.get("source_output"),
        }
        key = (row["dataset"], row["method"], row["paper_id"], row["reason"])
        if key not in seen:
            invalids.append(row)
            seen.add(key)

    return _dedupe_invalids(invalids)


def _dedupe_invalids(invalids: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_pair: Dict[Tuple[Any, Any], Dict[str, Any]] = {}
    for item in invalids:
        key = (item.get("method"), item.get("paper_id"))
        existing = by_pair.get(key)
        if not existing:
            by_pair[key] = item
            continue
        existing_has_dataset = bool(existing.get("dataset"))
        item_has_dataset = bool(item.get("dataset"))
        if item_has_dataset and not existing_has_dataset:
            by_pair[key] = item
        elif item_has_dataset == existing_has_dataset and str(item.get("reason", "")).startswith("generation_failed"):
            by_pair[key] = item
    return sorted(by_pair.values(), key=lambda row: (str(row.get("dataset")), str(row.get("method")), str(row.get("paper_id"))))


def collect_rows(run_id: str, paper2poster_metrics: Optional[Set[str]] = None) -> List[Dict[str, Any]]:
    root = run_root(run_id)
    rows = []
    methods_dir = methods_root(run_id)
    if not methods_dir.exists():
        return rows
    for method_dir in sorted(methods_dir.iterdir()):
        if not method_dir.is_dir():
            continue
        method = method_dir.name
        for paper_dir in sorted(method_dir.iterdir()):
            if not paper_dir.is_dir():
                continue
            meta = read_json(paper_dir / "method_meta.json", default={})
            if _artifact_invalid_reason(paper_dir, meta, root=root, method=method):
                continue
            paper_id = meta.get("paper_id") or paper_dir.name
            row = {
                "run_id": run_id,
                "dataset": meta.get("dataset"),
                "method": method,
                "paper_id": paper_id,
            }
            _merge_internal(row, paper_dir)
            _merge_paper2poster(row, root, method, paper_id, metrics=paper2poster_metrics)
            _merge_p2p(row, root, method, paper_id)
            rows.append(row)
    return rows


def _infer_run_root_from_method_dir(method_dir: Path) -> Optional[Path]:
    if method_dir.parent.name == "methods":
        return method_dir.parent.parent
    return None


def _merge_path_results(
    row: Dict[str, Any],
    method_dir: Path,
    method: str,
    paper_id: str,
    paper2poster_metrics: Optional[Set[str]] = None,
):
    for result_dir in (
        method_dir / "_results" / "paper2poster" / paper_id,
        *((_infer_run_root_from_method_dir(method_dir) / "results" / "paper2poster" / method / paper_id,) if _infer_run_root_from_method_dir(method_dir) else ()),
    ):
        if result_dir.exists():
            _merge_paper2poster_result_dir(row, result_dir, metrics=paper2poster_metrics)
            break

    for result_path in (
        method_dir / "_results" / "p2p" / paper_id / "p2p_result.json",
        *((_infer_run_root_from_method_dir(method_dir) / "results" / "p2p" / method / paper_id / "p2p_result.json",) if _infer_run_root_from_method_dir(method_dir) else ()),
    ):
        if result_path.exists():
            _merge_p2p_result(row, read_json(result_path, default={}))
            break


def parse_method_dirs(value: str | None) -> List[Tuple[str, Path]]:
    if not value:
        return []
    specs = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" in item:
            name, path = item.split("=", 1)
            name = name.strip()
            path = path.strip()
        else:
            path = item
            name = Path(path).name
        specs.append((name, Path(path).resolve()))
    return specs


def _method_dir_invalid_reason(paper_dir: Path) -> Optional[str]:
    if paper_dir.name.startswith("_"):
        return "reserved_helper_dir"
    if not paper_dir.is_dir():
        return "not_a_directory"
    if not (paper_dir / "poster.png").exists():
        return "missing_poster_png"
    return None


def collect_invalid_method_dirs(
    method_specs: List[Tuple[str, Path]],
    dataset: Optional[str] = None,
) -> List[Dict[str, Any]]:
    invalids = []
    for method, method_dir in method_specs:
        if not method_dir.exists():
            invalids.append({
                "dataset": dataset,
                "method": method,
                "paper_id": None,
                "reason": "missing_method_dir",
                "artifact_dir": str(method_dir),
            })
            continue
        for paper_dir in sorted(method_dir.iterdir()):
            reason = _method_dir_invalid_reason(paper_dir)
            if not reason or reason == "reserved_helper_dir":
                continue
            meta = read_json(paper_dir / "method_meta.json", default={})
            invalids.append({
                "dataset": dataset or meta.get("dataset"),
                "method": method,
                "paper_id": meta.get("paper_id") or paper_dir.name,
                "reason": reason,
                "artifact_dir": str(paper_dir),
            })
    return _dedupe_invalids(invalids)


def collect_rows_from_method_dirs(
    method_specs: List[Tuple[str, Path]],
    dataset: Optional[str] = None,
    paper2poster_metrics: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    rows = []
    for method, method_dir in method_specs:
        if not method_dir.exists():
            continue
        for paper_dir in sorted(method_dir.iterdir()):
            if _method_dir_invalid_reason(paper_dir):
                continue
            meta = read_json(paper_dir / "method_meta.json", default={})
            paper_id = meta.get("paper_id") or paper_dir.name
            row = {
                "run_id": meta.get("run_id"),
                "dataset": dataset or meta.get("dataset"),
                "method": method,
                "paper_id": paper_id,
                "method_dir": str(method_dir),
            }
            _merge_internal(row, paper_dir)
            _merge_path_results(row, method_dir, method, paper_id, paper2poster_metrics=paper2poster_metrics)
            rows.append(row)
    return rows


def _add_failure_counts(summary: List[Dict[str, Any]], invalids: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    failure_counts: Dict[Tuple[Any, Any], int] = {}
    for item in invalids:
        key = (item.get("dataset"), item.get("method"))
        failure_counts[key] = failure_counts.get(key, 0) + 1

    for row in summary:
        key = (row.get("dataset"), row.get("method"))
        row["n_valid"] = row.get("n", 0)
        row["n_failed"] = failure_counts.get(key, 0)

    return summary


def _winrate(
    rows: List[Dict[str, Any]],
    baseline: str,
    metrics: List[str],
    lower_is_better: List[str],
) -> List[Dict[str, Any]]:
    by_paper: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = {}
    for row in rows:
        key = (str(row.get("dataset")), str(row.get("paper_id")))
        by_paper.setdefault(key, {})[str(row.get("method"))] = row

    output = []
    for metric in metrics:
        lower = metric in lower_is_better
        methods = sorted({str(row.get("method")) for row in rows if row.get("method") != baseline})
        for method in methods:
            wins = ties = losses = total = 0
            for method_rows in by_paper.values():
                if baseline not in method_rows or method not in method_rows:
                    continue
                base_value = to_float(method_rows[baseline].get(metric))
                method_value = to_float(method_rows[method].get(metric))
                if base_value is None or method_value is None:
                    continue
                total += 1
                if abs(method_value - base_value) < 1e-9:
                    ties += 1
                elif (method_value < base_value) if lower else (method_value > base_value):
                    wins += 1
                else:
                    losses += 1
            output.append({
                "baseline": baseline,
                "method": method,
                "metric": metric,
                "n": total,
                "wins": wins,
                "ties": ties,
                "losses": losses,
                "winrate": wins / total if total else None,
            })
    return output


def paired_compare_rows(
    rows: List[Dict[str, Any]],
    baseline: str,
    candidate: str,
    metrics: List[str],
    lower_is_better: List[str],
) -> Dict[str, Any]:
    by_paper: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = {}
    for row in rows:
        key = (str(row.get("dataset")), str(row.get("paper_id")))
        by_paper.setdefault(key, {})[str(row.get("method"))] = row

    baseline_papers = {key for key, value in by_paper.items() if baseline in value}
    candidate_papers = {key for key, value in by_paper.items() if candidate in value}
    overlap = sorted(baseline_papers & candidate_papers)
    missing_baseline = sorted(candidate_papers - baseline_papers)
    missing_candidate = sorted(baseline_papers - candidate_papers)

    summary = []
    per_paper = []
    for metric in metrics:
        lower = metric in lower_is_better
        wins = ties = losses = total = 0
        raw_deltas = []
        improvement_deltas = []
        for key in overlap:
            paper_rows = by_paper[key]
            base_value = to_float(paper_rows[baseline].get(metric))
            cand_value = to_float(paper_rows[candidate].get(metric))
            if base_value is None or cand_value is None:
                continue
            total += 1
            raw_delta = cand_value - base_value
            improvement_delta = -raw_delta if lower else raw_delta
            raw_deltas.append(raw_delta)
            improvement_deltas.append(improvement_delta)
            if abs(raw_delta) < 1e-9:
                ties += 1
                outcome = "tie"
            elif (cand_value < base_value) if lower else (cand_value > base_value):
                wins += 1
                outcome = "win"
            else:
                losses += 1
                outcome = "loss"
            per_paper.append({
                "dataset": key[0],
                "paper_id": key[1],
                "metric": metric,
                "baseline": baseline,
                "candidate": candidate,
                "baseline_value": base_value,
                "candidate_value": cand_value,
                "raw_delta_candidate_minus_baseline": raw_delta,
                "improvement_delta": improvement_delta,
                "lower_is_better": lower,
                "outcome": outcome,
            })
        summary.append({
            "baseline": baseline,
            "candidate": candidate,
            "metric": metric,
            "n_overlap": len(overlap),
            "n_scored": total,
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "winrate": wins / total if total else None,
            "mean_raw_delta_candidate_minus_baseline": sum(raw_deltas) / total if total else None,
            "mean_improvement_delta": sum(improvement_deltas) / total if total else None,
            "lower_is_better": lower,
        })

    return {
        "summary": summary,
        "per_paper": per_paper,
        "missing": {
            "n_missing_baseline": len(missing_baseline),
            "n_missing_candidate": len(missing_candidate),
            "missing_baseline": [{"dataset": key[0], "paper_id": key[1]} for key in missing_baseline],
            "missing_candidate": [{"dataset": key[0], "paper_id": key[1]} for key in missing_candidate],
        },
    }


def aggregate(args: argparse.Namespace) -> Dict[str, Any]:
    method_specs = parse_method_dirs(args.method_dirs)
    paper2poster_metrics = _paper2poster_metric_set(getattr(args, "paper2poster_metrics", None))
    if method_specs:
        rows = collect_rows_from_method_dirs(method_specs, dataset=args.dataset, paper2poster_metrics=paper2poster_metrics)
        invalids = collect_invalid_method_dirs(method_specs, dataset=args.dataset)
        if args.output_dir:
            out_dir = Path(args.output_dir)
        elif args.run_id:
            out_dir = run_root(args.run_id) / "aggregate"
        else:
            out_dir = method_specs[0][1].parent / "aggregate"
    else:
        if not args.run_id:
            raise ValueError("--run_id is required unless --method_dirs is provided")
        rows = collect_rows(args.run_id, paper2poster_metrics=paper2poster_metrics)
        invalids = collect_invalid_artifacts(args.run_id)
        out_dir = Path(args.output_dir) if args.output_dir else run_root(args.run_id) / "aggregate"
    if not rows:
        print("[aggregate] no normalized method artifacts found")
        write_json(out_dir / "failed_artifacts.json", invalids)
        return {"rows": 0, "failed_rows": len(invalids)}

    per_paper_csv = out_dir / "per_paper.csv"
    summary_csv = out_dir / "summary.csv"
    winrate_csv = out_dir / "pairwise_winrate.csv"
    latex_json = out_dir / "latex_tables.json"

    summary = _add_failure_counts(summarize_numeric(rows, group_keys=["dataset", "method"]), invalids)
    metrics = [] if str(args.win_metrics).strip().lower() == "none" else [item.strip() for item in args.win_metrics.split(",") if item.strip()]
    lower_is_better = [item.strip() for item in args.lower_is_better.split(",") if item.strip()]
    winrates = _winrate(rows, args.baseline, metrics, lower_is_better) if metrics else []

    write_csv(per_paper_csv, rows)
    write_csv(summary_csv, summary)
    write_csv(winrate_csv, winrates)
    write_json(out_dir / "failed_artifacts.json", invalids)
    write_json(latex_json, {
        "run_status": {
            "n_valid": len(rows),
            "n_failed": len(invalids),
            "failed_artifacts": invalids,
        },
        "per_paper": rows,
        "summary": summary,
        "pairwise_winrate": winrates,
    })

    print(f"[aggregate] per-paper rows: {len(rows)} -> {per_paper_csv}")
    print(f"[aggregate] failed artifacts: {len(invalids)} -> {out_dir / 'failed_artifacts.json'}")
    print(f"[aggregate] summary rows: {len(summary)} -> {summary_csv}")
    return {
        "rows": len(rows),
        "failed_rows": len(invalids),
        "summary_rows": len(summary),
        "per_paper_csv": str(per_paper_csv),
        "summary_csv": str(summary_csv),
        "pairwise_winrate_csv": str(winrate_csv),
        "latex_tables_json": str(latex_json),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Aggregate benchmark metrics.")
    parser.add_argument("--run_id", default=None)
    parser.add_argument("--method_dirs", default=None, help="Comma-separated name=path method directories")
    parser.add_argument("--dataset", default=None, help="Dataset label for method_dirs without metadata")
    parser.add_argument("--output_dir", default=None, help="Override aggregate output directory")
    parser.add_argument("--baseline", default="postergen_original")
    parser.add_argument(
        "--win_metrics",
        default="internal.overall_score,paper2poster.qa.avg_understanding_accuracy,p2p.specific_score",
    )
    parser.add_argument("--lower_is_better", default="")
    parser.add_argument("--paper2poster_metrics", default="all", help="Comma-separated Paper2Poster metrics to aggregate, or all")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    aggregate(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
