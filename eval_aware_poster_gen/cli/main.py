"""Top-level eapg command."""

from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="eapg", description="EvalAwarePosterGen command line interface")
    sub = parser.add_subparsers(dest="command", required=True)

    p_generate = sub.add_parser("generate", help="Generate posters from a generation config")
    p_generate.add_argument("--config", required=True)
    p_generate.add_argument("--paper_ids", default=None)
    p_generate.add_argument("--skip_existing", action="store_true")
    p_generate.add_argument("--dry_run", action="store_true")

    p_assets = sub.add_parser("make-eval-data", help="Generate QA/checklist/reference-poster assets")
    p_assets.add_argument("--config", required=True)
    p_assets.add_argument("--paper_ids", default=None)
    p_assets.add_argument("--dry_run", action="store_true")

    p_eval = sub.add_parser("evaluate", help="Evaluate one posters directory against eval assets")
    p_eval.add_argument("--config", required=True)
    p_eval.add_argument("--posters_dir", default=None)
    p_eval.add_argument("--eval_assets_dir", default=None)
    p_eval.add_argument("--output_dir", default=None)
    p_eval.add_argument("--paper_ids", default=None)
    p_eval.add_argument("--workers", type=int, default=None)
    p_eval.add_argument("--method", default=None, help="Override the method label used in summary tables.")
    p_eval.add_argument("--method_family", default=None, choices=["ours", "ours_ablation", "external", "auto"], help="Controls whether ours-only diagnostics may read agent traces.")
    p_eval.add_argument("--skip_existing", action="store_true")
    p_eval.add_argument("--dry_run", action="store_true")

    p_planner_eval = sub.add_parser("evaluate-planner", help="Evaluate ReaderGoalPlanner outputs only")
    p_planner_eval.add_argument("--posters_dir", required=True)
    p_planner_eval.add_argument("--output_dir", required=True)
    p_planner_eval.add_argument("--paper_ids", default=None)
    p_planner_eval.add_argument("--judge_model", default="gpt-4.1-2025-04-14")
    p_planner_eval.add_argument("--disable_llm_judge", action="store_true")
    p_planner_eval.add_argument("--skip_existing", action="store_true")
    p_planner_eval.add_argument("--dry_run", action="store_true")

    p_import = sub.add_parser("import-posters", help="Import external poster artifacts")
    p_import.add_argument("--config", required=True)

    p_report = sub.add_parser("report", help="Reshape aggregate latex_tables.json into report JSON")
    p_report.add_argument("input_json")
    p_report.add_argument("output_json")

    p_external = sub.add_parser("external", help="Optional external adapters")
    ext_sub = p_external.add_subparsers(dest="external_command", required=True)
    p_external_generate = ext_sub.add_parser("generate", help="Generate with an external adapter config")
    p_external_generate.add_argument("--config", required=True)
    p_external_generate.add_argument("--paper_ids", default=None)
    p_external_generate.add_argument("--skip_existing", action="store_true")
    p_external_generate.add_argument("--dry_run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "generate":
        from eval_aware_poster_gen.generation.generate import run_generate
        return run_generate(args)
    if args.command == "make-eval-data":
        from eval_aware_poster_gen.eval_data.make_assets import make_eval_data
        return make_eval_data(args)
    if args.command == "evaluate":
        from eval_aware_poster_gen.evaluation.evaluate import evaluate
        return evaluate(args)
    if args.command == "evaluate-planner":
        from eval_aware_poster_gen.evaluation.planner_eval import evaluate_planner
        return evaluate_planner(args)
    if args.command == "import-posters":
        from eval_aware_poster_gen.evaluation.import_posters import import_posters
        return import_posters(args)
    if args.command == "report":
        from eval_aware_poster_gen.evaluation.report import build_report
        build_report(args.input_json, args.output_json)
        return 0
    if args.command == "external" and args.external_command == "generate":
        from eval_aware_poster_gen.adapters.paper2poster import run_external_generation
        return run_external_generation(args)
    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
