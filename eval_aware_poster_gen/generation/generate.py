"""Config-driven poster generation."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

from eval_aware_poster_gen.config import PROJECT_ROOT, load_env, load_yaml, resolve_path
from eval_aware_poster_gen.manifest import manifest_papers, paper_abs_path, read_manifest, split_csv


METHOD_FLAGS = {
    "eval_aware_no_optimizer": ["--disable_metric_optimizer"],
    "eval_aware_no_repair": ["--disable_repair"],
    "eval_aware_no_llm_critic": ["--disable_llm_reader_critic"],
    "eval_aware_single_reader": ["--disable_reader_personas"],
    "eval_aware_no_qa": ["--disable_qa_grounding"],
    "eval_aware_no_stylist": ["--disable_stylist"],
}
SUPPORTED_METHODS = {"eval_aware", *METHOD_FLAGS.keys()}


def _selected_paper_ids(config: Dict[str, Any], cli_value: str | None) -> List[str]:
    """Return an explicit paper filter; an empty list means all manifest papers."""
    return split_csv(cli_value) or list(config.get("paper_ids") or [])


def _poster_exists(output_dir: Path) -> bool:
    return (output_dir / "poster.png").exists() or any(output_dir.glob("*.png"))


def _absolute_path_without_resolving_symlinks(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def build_generation_commands(config: Dict[str, Any], skip_existing: bool = False, paper_ids: str | None = None) -> List[List[str]]:
    dataset_dir = resolve_path(config["input_dataset"])
    output_root = resolve_path(config["output_dir"])
    if dataset_dir is None or output_root is None:
        raise ValueError("generation config requires input_dataset and output_dir")

    manifest = read_manifest(dataset_dir)
    dataset_id = manifest.get("dataset_id", dataset_dir.name)
    method = str(config.get("method") or "eval_aware")
    if method not in SUPPORTED_METHODS:
        supported = ", ".join(sorted(SUPPORTED_METHODS))
        raise ValueError(f"Unsupported EvalAwarePosterGen method: {method}. Supported methods: {supported}")
    models = config.get("models") or {}
    poster = config.get("poster") or {}
    options = config.get("options") or {}
    selected = _selected_paper_ids(config, paper_ids)

    commands: List[List[str]] = []
    for paper in manifest_papers(manifest, selected):
        paper_id = str(paper["paper_id"])
        paper_path = paper_abs_path(dataset_dir, paper, "paper_path")
        if not paper_path:
            raise ValueError(f"{paper_id}: missing paper_path")
        output_dir = output_root / method / paper_id
        if skip_existing and _poster_exists(output_dir):
            continue
        logo_path = paper_abs_path(dataset_dir, paper, "logo_path")
        aff_logo_path = paper_abs_path(dataset_dir, paper, "aff_logo_path")
        command = [
            sys.executable,
            "-m",
            "eval_aware_poster_gen.generation.core.workflow.pipeline",
            "--paper_path",
            str(paper_path),
            "--text_model",
            str(models.get("text") or "gpt-4.1-2025-04-14"),
            "--vision_model",
            str(models.get("vision") or models.get("text") or "gpt-4.1-2025-04-14"),
            "--poster_width",
            str(poster.get("width", 54)),
            "--poster_height",
            str(poster.get("height", 36)),
            "--output_dir",
            str(output_dir),
            "--method_name",
            method,
            "--dataset_name",
            str(dataset_id),
            "--paper_id",
            paper_id,
        ]
        if logo_path:
            command.extend(["--logo", str(logo_path)])
        if aff_logo_path:
            command.extend(["--aff_logo", str(aff_logo_path)])
        if options.get("disable_generation_vlm", True):
            command.append("--disable_post_render_vlm")
        for flag_name, cli_flag in [
            ("disable_reader_goal_planner", "--disable_reader_goal_planner"),
            ("disable_reader_state_agent", "--disable_reader_state_agent"),
            ("disable_metric_optimizer", "--disable_metric_optimizer"),
            ("disable_reader_critic", "--disable_reader_critic"),
            ("disable_repair", "--disable_repair"),
            ("disable_llm_reader_critic", "--disable_llm_reader_critic"),
            ("disable_reader_personas", "--disable_reader_personas"),
            ("disable_qa_grounding", "--disable_qa_grounding"),
            ("disable_stylist", "--disable_stylist"),
            ("disable_goal_conditioning", "--disable_goal_conditioning"),
            ("use_old_repair", "--use_old_repair"),
        ]:
            if options.get(flag_name):
                command.append(cli_flag)
        reader_critic_passes = options.get("reader_critic_passes")
        if reader_critic_passes:
            if isinstance(reader_critic_passes, list):
                reader_critic_passes_arg = ",".join(str(pass_name) for pass_name in reader_critic_passes)
            else:
                reader_critic_passes_arg = str(reader_critic_passes)
            command.extend(["--reader_critic_passes", reader_critic_passes_arg])
        reader_goals_oracle_path = None
        reader_goals_oracle_template = options.get("reader_goals_oracle_template")
        if reader_goals_oracle_template:
            reader_goals_oracle_path = str(reader_goals_oracle_template).format(paper_id=paper_id)
        else:
            reader_goals_oracle_path = options.get("reader_goals_oracle_path")
        if reader_goals_oracle_path:
            command.extend([
                "--reader_goals_oracle_path",
                str(_absolute_path_without_resolving_symlinks(reader_goals_oracle_path)),
            ])
        command.extend(METHOD_FLAGS.get(method, []))
        commands.append(command)
    return commands


def run_generate(args: argparse.Namespace) -> int:
    load_env()
    config = load_yaml(args.config)
    commands = build_generation_commands(config, args.skip_existing, args.paper_ids)
    if args.dry_run:
        for command in commands:
            print(" ".join(command))
        print(f"[generate] dry-run commands={len(commands)}")
        return 0
    env = os.environ.copy()
    poster_config = config.get("poster_config")
    if poster_config:
        env["EAPG_POSTER_CONFIG"] = str(resolve_path(poster_config))
    failures = 0
    for command in commands:
        print(f"[generate] {' '.join(command)}")
        completed = subprocess.run(command, env=env)
        if completed.returncode:
            failures += 1
    return 2 if failures else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate posters from a generation config.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--paper_ids", default=None, help="Comma-separated paper ids overriding config paper_ids")
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return run_generate(args)


if __name__ == "__main__":
    raise SystemExit(main())
