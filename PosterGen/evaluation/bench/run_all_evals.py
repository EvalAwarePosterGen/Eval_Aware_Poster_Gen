"""One-command benchmark generation and evaluation orchestration."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

try:
    from .aggregate_results import aggregate as aggregate_results
    from .common import PROJECT_ROOT, POSTERGEN_ROOT, append_jsonl, dataset_root, methods_root, read_json, run_root, safe_id
    from .normalize_artifacts import normalize_one
    from .paper2poster_assets import format_missing_assets, missing_paper2poster_assets
    from .prepare_postergen_benchmark_assets import prepare_assets
    from .run_generation import METHOD_FLAGS, run_generation as run_postergen_generation
    from .run_internal_eval import run_internal_eval
    from .run_p2p_eval import run_eval as run_p2p_eval
    from .run_paper2poster_eval import run_eval as run_paper2poster_eval
    from .run_paper2poster_generation import _upstream_model_name, run_generation as run_paper2poster_generation
    from .run_vlm_eval import run_vlm_eval
except ImportError:  # pragma: no cover - direct script execution
    from aggregate_results import aggregate as aggregate_results
    from common import PROJECT_ROOT, POSTERGEN_ROOT, append_jsonl, dataset_root, methods_root, read_json, run_root, safe_id
    from normalize_artifacts import normalize_one
    from paper2poster_assets import format_missing_assets, missing_paper2poster_assets
    from prepare_postergen_benchmark_assets import prepare_assets
    from run_generation import METHOD_FLAGS, run_generation as run_postergen_generation
    from run_internal_eval import run_internal_eval
    from run_p2p_eval import run_eval as run_p2p_eval
    from run_paper2poster_eval import run_eval as run_paper2poster_eval
    from run_paper2poster_generation import _upstream_model_name, run_generation as run_paper2poster_generation
    from run_vlm_eval import run_vlm_eval

def _split_csv(value: str | None) -> List[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def _paper2poster_default_method(model_name: str) -> str:
    alias = _upstream_model_name(model_name)
    return safe_id(f"paper2poster_{alias}_{alias}")


def _resolve_methods(methods: List[str], model_name: str) -> Tuple[List[str], List[str], List[str]]:
    postergen_methods: List[str] = []
    paper2poster_methods: List[str] = []
    actual_methods: List[str] = []
    default_paper2poster = _paper2poster_default_method(model_name)

    for method in methods:
        if method == "paper2poster":
            paper2poster_methods.append(default_paper2poster)
            actual_methods.append(default_paper2poster)
        elif method.startswith("paper2poster"):
            paper2poster_methods.append(method)
            actual_methods.append(method)
        elif method in METHOD_FLAGS:
            postergen_methods.append(method)
            actual_methods.append(method)
        else:
            actual_methods.append(method)
    return postergen_methods, paper2poster_methods, actual_methods


def _record(args: argparse.Namespace, stage: str, status: str, **extra):
    row = {"stage": stage, "status": status, **extra}
    append_jsonl(run_root(args.run_id) / "run_all_evals_status.jsonl", row)
    print(f"[run-all] {stage}: {status}")


def _check_cwd(args: argparse.Namespace) -> int:
    cwd = Path.cwd().resolve()
    expected = POSTERGEN_ROOT.resolve()
    print(f"[run-all] cwd={cwd}")
    if args.allow_non_postergen_cwd or cwd == expected:
        return 0
    _record(
        args,
        "cwd_check",
        "failed",
        cwd=str(cwd),
        expected=str(expected),
        reason="run python -m evaluation.bench.run_all_evals from the PosterGen directory, or use project-root run_postergen_eval.py",
    )
    return 1


def _ensure_dataset(args: argparse.Namespace) -> int:
    manifest_path = dataset_root(args.run_id, args.dataset) / "manifest.json"
    if manifest_path.exists() and not args.refresh_assets:
        _record(args, "prepare_assets", "skipped", reason="manifest_exists", manifest=str(manifest_path))
        return 0
    if args.dataset != "postergen_enriched":
        reason = "manifest_missing" if not manifest_path.exists() else "refresh_not_supported_for_dataset"
        _record(args, "prepare_assets", "failed", reason=reason, manifest=str(manifest_path))
        return 1
    if not args.prepare_assets:
        _record(args, "prepare_assets", "failed", reason="prepare_assets_disabled", manifest=str(manifest_path))
        return 1
    if args.dry_run:
        _record(args, "prepare_assets", "dry_run", manifest=str(manifest_path))
        return 0

    prepare_args = argparse.Namespace(
        run_id=args.run_id,
        source_data_dir=args.source_data_dir,
        output_dir=None,
        paper_ids=args.paper_ids,
        limit=args.limit,
        paper2poster_repo_id=args.paper2poster_repo_id,
        paper2poster_split=args.paper2poster_split,
        skip_hf_match=args.skip_hf_match,
        download_known_gt_posters=args.download_known_gt_posters,
        gt_screenshot_pages=args.gt_screenshot_pages,
        gt_download_timeout=args.gt_download_timeout,
        p2peval_dir=args.p2peval_dir,
        generate_missing_qa=args.generate_missing_qa,
        qa_model_name=args.qa_model_name,
        generate_missing_checklist=args.generate_missing_checklist,
        checklist_model_name=args.checklist_model_name or args.model_name,
        overwrite=args.refresh_assets,
        dry_run=args.dry_run,
    )
    prepare_assets(prepare_args)
    _record(args, "prepare_assets", "complete", manifest=str(manifest_path))
    return 0


def _run_stage(args: argparse.Namespace, stage: str, func, namespace: argparse.Namespace) -> int:
    _record(args, stage, "start")
    started = time.perf_counter()
    try:
        return_code = func(namespace)
    except Exception as exc:
        _record(args, stage, "failed", reason=str(exc), duration_seconds=round(time.perf_counter() - started, 3))
        if args.stop_on_error:
            raise
        return 1
    status = "complete" if return_code == 0 else "complete_with_failures" if return_code == 2 else "failed"
    _record(args, stage, status, return_code=return_code, duration_seconds=round(time.perf_counter() - started, 3))
    if return_code != 0 and args.stop_on_error:
        return return_code
    return return_code


def _bounded_workers(requested: int, api_budget: int | None = None) -> int:
    workers = max(1, int(requested or 1))
    if api_budget is None:
        return workers
    return max(1, min(workers, max(1, int(api_budget or 1))))


def _stage_workers(args: argparse.Namespace, attr: str) -> int:
    value = getattr(args, attr, None)
    return int(value if value is not None else args.eval_workers)


def _bounded_p2p_outer_workers(args: argparse.Namespace) -> int:
    checklist_workers = max(1, int(args.p2p_checklist_workers or 1))
    api_budget = max(1, int(args.api_workers or 1))
    budgeted_outer = max(1, api_budget // checklist_workers)
    return max(1, min(int(args.p2p_outer_workers or 1), budgeted_outer))


def _paper2poster_preflight(args: argparse.Namespace) -> bool:
    if args.skip_preflight:
        _record(args, "paper2poster_preflight", "skipped", reason="skip_preflight")
        return True

    paper2poster_root = PROJECT_ROOT / "Paper2Poster"
    missing_assets = missing_paper2poster_assets(paper2poster_root)
    if missing_assets:
        _record(
            args,
            "paper2poster_preflight",
            "failed",
            reason=format_missing_assets(missing_assets),
        )
        return False

    checks = [
        "import docling_parse.pdf_parsers",
        "docling_parse.pdf_parsers.pdf_parser_v1 = docling_parse.pdf_parsers.pdf_parser",
        "docling_parse.pdf_parsers.pdf_parser_v2 = docling_parse.pdf_parsers.pdf_parser",
        "import colorama",
        "import PosterAgent.new_pipeline",
        "import utils.poster_eval_utils",
        "print('paper2poster preflight ok')",
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(paper2poster_root), env.get("PYTHONPATH", "")])
    completed = subprocess.run(
        [sys.executable, "-c", "; ".join(checks)],
        cwd=str(paper2poster_root),
        env=env,
        capture_output=True,
        text=True,
    )
    if completed.returncode == 0:
        _record(args, "paper2poster_preflight", "complete", stdout=completed.stdout.strip())
        return True

    stderr = completed.stderr.strip()
    stdout = completed.stdout.strip()
    reason = (stderr or stdout or f"return_code={completed.returncode}")[-2000:]
    _record(
        args,
        "paper2poster_preflight",
        "failed",
        return_code=completed.returncode,
        reason=reason,
    )
    return False


def _selected_paper_ids(args: argparse.Namespace) -> List[str]:
    manifest = read_json(dataset_root(args.run_id, args.dataset) / "manifest.json", default={})
    papers = manifest.get("papers", [])
    wanted = set(_split_csv(args.paper_ids))
    if wanted:
        papers = [paper for paper in papers if str(paper.get("paper_id")) in wanted]
    if args.limit is not None:
        papers = papers[: args.limit]
    return [str(paper.get("paper_id")) for paper in papers if paper.get("paper_id")]


def _dirty_generation_methods(args: argparse.Namespace, generated_methods: List[str]) -> Set[str]:
    if not generated_methods:
        return set()
    if not args.skip_existing:
        return set(generated_methods)
    paper_ids = _selected_paper_ids(args)
    dirty: Set[str] = set()
    for method in generated_methods:
        for paper_id in paper_ids:
            if not (methods_root(args.run_id) / method / paper_id / "poster.png").exists():
                dirty.add(method)
                break
    return dirty


def _selected_papers(args: argparse.Namespace) -> List[Dict]:
    manifest = read_json(dataset_root(args.run_id, args.dataset) / "manifest.json", default={})
    papers = manifest.get("papers", [])
    wanted = set(_split_csv(args.paper_ids))
    if wanted:
        papers = [paper for paper in papers if str(paper.get("paper_id")) in wanted]
    if args.limit is not None:
        papers = papers[: args.limit]
    return papers


def _stage_gt_reference(args: argparse.Namespace) -> int:
    status_path = run_root(args.run_id) / "gt_reference_status.jsonl"
    failed_count = 0
    processed = 0
    for paper in _selected_papers(args):
        paper_id = str(paper.get("paper_id"))
        reference = paper.get("reference_poster_path")
        target_png = methods_root(args.run_id) / args.gt_reference_method / paper_id / "poster.png"
        if args.skip_existing and target_png.exists():
            append_jsonl(status_path, {
                "paper_id": paper_id,
                "method": args.gt_reference_method,
                "status": "skipped",
                "reason": "existing_result",
            })
            continue
        if not reference or not Path(reference).exists():
            failed_count += 1
            append_jsonl(status_path, {
                "paper_id": paper_id,
                "method": args.gt_reference_method,
                "status": "skipped",
                "reason": "missing_reference_poster_path",
            })
            continue
        if args.dry_run:
            append_jsonl(status_path, {
                "paper_id": paper_id,
                "method": args.gt_reference_method,
                "status": "dry_run",
                "reference_poster_path": reference,
            })
            processed += 1
            continue
        normalize_one(argparse.Namespace(
            run_id=args.run_id,
            dataset=args.dataset,
            method=args.gt_reference_method,
            paper_id=paper_id,
            source_output=None,
            poster_png=reference,
            poster_pptx=paper.get("poster_pdf_path"),
            poster_json=None,
            content_dir=None,
        ))
        append_jsonl(status_path, {
            "paper_id": paper_id,
            "method": args.gt_reference_method,
            "status": "complete",
            "reference_poster_path": reference,
        })
        processed += 1
    print(f"[gt-reference] processed {processed} reference posters")
    return 2 if failed_count else 0


def _generate(args: argparse.Namespace, postergen_methods: List[str], paper2poster_methods: List[str], include_gt_reference: bool) -> Tuple[int, Set[str]]:
    return_code = 0
    generated_methods = postergen_methods + paper2poster_methods
    if include_gt_reference:
        generated_methods.append(args.gt_reference_method)
    dirty_methods = _dirty_generation_methods(args, generated_methods)
    if postergen_methods:
        namespace = argparse.Namespace(
            run_id=args.run_id,
            dataset=args.dataset,
            manifest=None,
            methods=",".join(postergen_methods),
            paper_ids=args.paper_ids,
            limit=args.limit,
            text_model=args.model_name,
            vision_model=args.model_name,
            poster_width=args.poster_width,
            poster_height=args.poster_height,
            logo_fallback=args.logo_fallback,
            aff_logo_fallback=args.aff_logo_fallback,
            skip_existing=args.skip_existing,
            enable_generation_vlm=False,
            stop_on_error=args.stop_on_error,
            dry_run=args.dry_run,
        )
        return_code = max(return_code, _run_stage(args, "generate_postergen", run_postergen_generation, namespace))
    else:
        _record(args, "generate_postergen", "skipped", reason="no_postergen_methods")

    for method in paper2poster_methods:
        namespace = argparse.Namespace(
            run_id=args.run_id,
            dataset=args.dataset,
            method_name=method,
            model_name_t=args.model_name,
            model_name_v=args.model_name,
            paper_ids=args.paper_ids,
            limit=args.limit,
            poster_width_inches=args.paper2poster_width_inches,
            poster_height_inches=args.paper2poster_height_inches,
            stage_dir=args.paper2poster_stage_dir,
            max_workers=args.paper2poster_max_workers,
            conference_venue=args.conference_venue,
            no_blank_detection=args.no_blank_detection,
            use_upstream_output_dir=False,
            skip_existing=args.skip_existing,
            stop_on_error=args.stop_on_error,
            dry_run=args.dry_run,
        )
        return_code = max(return_code, _run_stage(args, f"generate_{method}", run_paper2poster_generation, namespace))
    if not paper2poster_methods:
        _record(args, "generate_paper2poster", "skipped", reason="no_paper2poster_methods")
    if include_gt_reference:
        return_code = max(return_code, _run_stage(args, f"generate_{args.gt_reference_method}", _stage_gt_reference, args))
    else:
        _record(args, f"generate_{args.gt_reference_method}", "skipped", reason="gt_reference_not_requested")
    return return_code, dirty_methods


def _method_groups_for_eval(args: argparse.Namespace, stage: str, actual_methods: List[str], dirty_methods: Set[str]) -> List[Tuple[List[str], bool]]:
    if not actual_methods:
        return []
    if not args.skip_existing or stage in set(_split_csv(args.force_eval)):
        return [(actual_methods, False)]
    dirty = [method for method in actual_methods if method in dirty_methods]
    clean = [method for method in actual_methods if method not in dirty_methods]
    groups: List[Tuple[List[str], bool]] = []
    if clean:
        groups.append((clean, True))
    if dirty:
        groups.append((dirty, False))
    return groups


def run_all(args: argparse.Namespace) -> int:
    cwd_return_code = _check_cwd(args)
    if cwd_return_code != 0:
        return cwd_return_code

    requested_methods = _split_csv(args.methods)
    postergen_methods, paper2poster_methods, actual_methods = _resolve_methods(requested_methods, args.model_name)
    include_gt_reference = args.gt_reference_method in actual_methods
    metrics = set(_split_csv(args.metrics))
    force_eval = set(_split_csv(args.force_eval))
    methods_csv = ",".join(actual_methods)
    dirty_methods: Set[str] = set()

    if not requested_methods:
        print("[run-all] no methods requested")
        return 1

    return_code = _ensure_dataset(args)
    if return_code != 0 and args.stop_on_error:
        return return_code

    needs_paper2poster_env = bool(paper2poster_methods) or "paper2poster" in metrics
    if needs_paper2poster_env and not _paper2poster_preflight(args):
        failed_methods = set(paper2poster_methods)
        if failed_methods:
            actual_methods = [method for method in actual_methods if method not in failed_methods]
            methods_csv = ",".join(actual_methods)
            dirty_methods = {method for method in dirty_methods if method not in failed_methods}
        paper2poster_methods = []
        if "paper2poster" in metrics:
            metrics.remove("paper2poster")
            _record(args, "paper2poster_eval", "skipped", reason="paper2poster_preflight_failed")
        return_code = max(return_code, 1)
        if args.stop_on_error:
            return return_code

    if "generation" in metrics:
        generation_return_code, dirty_methods = _generate(args, postergen_methods, paper2poster_methods, include_gt_reference)
        return_code = max(return_code, generation_return_code)
    else:
        _record(args, "generation", "skipped", reason="metric_stage_disabled")

    if "internal" in metrics:
        internal_methods = [method for method in actual_methods if method != args.gt_reference_method]
        if not internal_methods:
            _record(args, "internal_eval", "skipped", reason="no_internal_compatible_methods")
        for group_methods, skip_existing in _method_groups_for_eval(args, "internal", internal_methods, dirty_methods):
            namespace = argparse.Namespace(
                run_id=args.run_id,
                methods=",".join(group_methods),
                paper_ids=args.paper_ids,
                poster_width=args.poster_width,
                poster_height=args.poster_height,
                skip_existing=skip_existing,
            )
            return_code = max(return_code, _run_stage(args, f"internal_eval_{'_'.join(group_methods)}", run_internal_eval, namespace))

    if "vlm" in metrics:
        for group_methods, skip_existing in _method_groups_for_eval(args, "vlm", actual_methods, dirty_methods):
            namespace = argparse.Namespace(
                run_id=args.run_id,
                methods=",".join(group_methods),
                paper_ids=args.paper_ids,
                vision_model=args.model_name,
                workers=_bounded_workers(_stage_workers(args, "vlm_workers"), args.api_workers),
                skip_existing=skip_existing,
                stop_on_error=args.stop_on_error,
                dry_run=args.dry_run,
            )
            return_code = max(return_code, _run_stage(args, f"vlm_eval_{'_'.join(group_methods)}", run_vlm_eval, namespace))

    if "paper2poster" in metrics:
        for group_methods, skip_existing in _method_groups_for_eval(args, "paper2poster", actual_methods, dirty_methods):
            namespace = argparse.Namespace(
                run_id=args.run_id,
                dataset=args.dataset,
                methods=",".join(group_methods),
                metrics=args.paper2poster_metrics,
                paper_ids=args.paper_ids,
                limit=args.limit,
                workspace=None,
                skip_existing=skip_existing,
                stop_on_error=args.stop_on_error,
                dry_run=args.dry_run,
                allow_official_4o_judge=args.allow_official_4o_judge,
                allow_local_model_metrics=args.allow_local_model_metrics,
                allow_heavy_figure_count=args.allow_heavy_figure_count,
                qa_model_names=args.paper2poster_qa_model_names,
                workers=_bounded_workers(_stage_workers(args, "paper2poster_workers"), args.api_workers),
            )
            return_code = max(return_code, _run_stage(args, f"paper2poster_eval_{'_'.join(group_methods)}", run_paper2poster_eval, namespace))

    if "p2p" in metrics:
        for group_methods, skip_existing in _method_groups_for_eval(args, "p2p", actual_methods, dirty_methods):
            namespace = argparse.Namespace(
                run_id=args.run_id,
                dataset=args.dataset,
                methods=",".join(group_methods),
                mode=args.p2p_mode,
                judge_model=args.checklist_model_name or args.model_name,
                paper_ids=args.paper_ids,
                limit=args.limit,
                workspace=None,
                workers=_bounded_p2p_outer_workers(args),
                checklist_workers=args.p2p_checklist_workers,
                skip_existing=skip_existing,
                stop_on_error=args.stop_on_error,
                dry_run=args.dry_run,
            )
            return_code = max(return_code, _run_stage(args, f"p2p_eval_{'_'.join(group_methods)}", run_p2p_eval, namespace))

    if "aggregate" in metrics:
        namespace = argparse.Namespace(
            run_id=args.run_id,
            method_dirs=None,
            dataset=None,
            output_dir=None,
            baseline=args.baseline,
            win_metrics=args.win_metrics,
            lower_is_better=args.lower_is_better,
            paper2poster_metrics=args.paper2poster_metrics,
        )
        return_code = max(return_code, _run_stage(args, "aggregate", lambda ns: 0 if aggregate_results(ns) else 0, namespace))

    _record(
        args,
        "run_all_evals",
        "complete" if return_code == 0 else "complete_with_failures",
        methods=methods_csv,
        dirty_methods=",".join(sorted(dirty_methods)),
        methods_root=str(methods_root(args.run_id)),
    )
    return return_code


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run generation, offline VLM, benchmark evals, and aggregation.")
    parser.add_argument("--run_id", required=True)
    parser.add_argument("--dataset", default="postergen_enriched")
    parser.add_argument("--methods", default="eval_aware,postergen_original,paper2poster")
    parser.add_argument("--metrics", default="generation,internal,vlm,paper2poster,p2p,aggregate")
    parser.add_argument("--force_eval", default="", help="Comma-separated eval stages to recompute: internal,vlm,paper2poster,p2p")
    parser.add_argument("--model_name", default="gpt-4.1-2025-04-14")
    parser.add_argument("--paper_ids", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--poster_width", type=float, default=54)
    parser.add_argument("--poster_height", type=float, default=36)
    parser.add_argument("--logo_fallback", default=None)
    parser.add_argument("--aff_logo_fallback", default=None)
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--stop_on_error", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--skip_preflight", action="store_true", help="Skip Paper2Poster dependency import checks")
    parser.add_argument("--allow_non_postergen_cwd", action="store_true", help="Allow running outside PosterGen; intended for wrappers")
    parser.add_argument("--eval_workers", type=int, default=8, help="Default worker count for eval stages without a stage-specific override")
    parser.add_argument("--api_workers", type=int, default=32, help="Approximate global API concurrency budget")
    parser.add_argument("--vlm_workers", type=int, default=None)
    parser.add_argument("--paper2poster_workers", type=int, default=None)
    parser.add_argument("--p2p_outer_workers", type=int, default=3)
    parser.add_argument("--p2p_checklist_workers", type=int, default=10)

    parser.add_argument("--source_data_dir", default="data")
    parser.add_argument("--prepare_assets", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--refresh_assets", action="store_true")
    parser.add_argument("--paper2poster_repo_id", default="Paper2Poster/Paper2Poster")
    parser.add_argument("--paper2poster_split", default="train")
    parser.add_argument("--skip_hf_match", action="store_true")
    parser.add_argument("--download_known_gt_posters", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gt_screenshot_pages", action="store_true")
    parser.add_argument("--gt_download_timeout", type=int, default=60)
    parser.add_argument("--p2peval_dir", default=None)
    parser.add_argument("--generate_missing_qa", action="store_true")
    parser.add_argument("--qa_model_name", default="gpt-4.1")
    parser.add_argument("--generate_missing_checklist", action="store_true")
    parser.add_argument("--checklist_model_name", default=None)
    parser.add_argument("--gt_reference_method", default="gt_reference")

    parser.add_argument("--paper2poster_width_inches", type=int, default=48)
    parser.add_argument("--paper2poster_height_inches", type=int, default=36)
    parser.add_argument("--paper2poster_stage_dir", default="Paper2Poster-data")
    parser.add_argument("--paper2poster_max_workers", type=int, default=10)
    parser.add_argument("--conference_venue", default=None)
    parser.add_argument("--no_blank_detection", action="store_true")

    parser.add_argument(
        "--paper2poster_metrics",
        default="qa,word_count,token_count",
    )
    parser.add_argument("--paper2poster_qa_model_names", default="gpt-4.1")
    parser.add_argument(
        "--allow_official_4o_judge",
        action="store_true",
        help="Allow Paper2Poster upstream judge/aesthetic_judge, which are hard-coded to GPT-4o.",
    )
    parser.add_argument(
        "--allow_local_model_metrics",
        action="store_true",
        help="Allow Paper2Poster stats, which loads local/HF PPL models such as Llama/Qwen.",
    )
    parser.add_argument(
        "--allow_heavy_figure_count",
        action="store_true",
        help="Allow Paper2Poster upstream figure_count, which can load docling/transformers/CUDA paths.",
    )
    parser.add_argument("--p2p_mode", default="checklist", choices=["checklist", "full"])
    parser.add_argument("--baseline", default="postergen_original")
    parser.add_argument(
        "--win_metrics",
        default="internal.metrics.layout.layout_health,internal.vlm.visual_hierarchy_norm,internal.vlm.readability_norm,paper2poster.qa.avg_understanding_accuracy,p2p.specific_score",
    )
    parser.add_argument("--lower_is_better", default="internal.metrics.layout.overflow_count,internal.metrics.layout.overlap_count")
    return parser


def main() -> int:
    # Load .env so API keys (OPENAI_API_KEY, etc.) are available to subprocess calls
    if load_dotenv is not None:
        _env_path = POSTERGEN_ROOT / ".env"
        if _env_path.exists():
            load_dotenv(_env_path)
    args = build_parser().parse_args()
    return run_all(args)


if __name__ == "__main__":
    raise SystemExit(main())
