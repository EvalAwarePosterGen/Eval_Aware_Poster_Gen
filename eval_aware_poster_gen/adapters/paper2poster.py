"""Optional Paper2Poster baseline adapter."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

from eval_aware_poster_gen.config import ensure_dir, load_env, load_yaml, resolve_path
from eval_aware_poster_gen.manifest import manifest_papers, paper_abs_path, read_manifest, split_csv


REQUIRED_RELATIVE_PATHS = [
    "PosterAgent/new_pipeline.py",
    "PosterAgent/tree_split_layout.py",
    "assets/poster_data/Train",
    "assets/h1_example/h1_pos.jpg",
    "assets/h1_example/h1_neg.jpg",
    "assets/overflow_example_v2/pos.jpg",
    "assets/overflow_example_v2/neg.jpg",
]


def preflight(external_root: Path) -> List[str]:
    missing = [rel for rel in REQUIRED_RELATIVE_PATHS if not (external_root / rel).exists()]
    train_txt = list((external_root / "assets/poster_data/Train").glob("**/*.txt")) if (external_root / "assets/poster_data/Train").exists() else []
    if not train_txt:
        missing.append("assets/poster_data/Train/**/*.txt")
    return missing


def run_external_generation(args: argparse.Namespace) -> int:
    load_env()
    config = load_yaml(args.config)
    external_root = resolve_path(config.get("external_root", "external/Paper2Poster"))
    dataset_dir = resolve_path(config["input_dataset"])
    output_dir = resolve_path(config["output_dir"])
    if external_root is None or dataset_dir is None or output_dir is None:
        raise ValueError("paper2poster adapter requires external_root, input_dataset, output_dir")
    missing = preflight(external_root)
    if missing:
        print("[paper2poster] missing required assets/files:")
        for item in missing:
            print(f"  - {item}")
        return 2
    manifest = read_manifest(dataset_dir)
    model_alias = config.get("model_alias") or {}
    upstream_model = str(model_alias.get("upstream") or "gpt-4.1")
    method = str(config.get("method") or f"paper2poster_{upstream_model}_{upstream_model}")
    selected = split_csv(getattr(args, "paper_ids", None)) or list(config.get("paper_ids") or [])
    failures = 0
    for paper in manifest_papers(manifest, selected):
        paper_id = str(paper["paper_id"])
        paper_path = paper_abs_path(Path(manifest["_root"]), paper, "paper_path")
        target_dir = output_dir / method / paper_id
        if args.skip_existing and (target_dir / "poster.png").exists():
            continue
        command = [
            sys.executable,
            str(external_root / "PosterAgent" / "new_pipeline.py"),
            "--poster_path",
            str(target_dir),
            "--paper_file",
            str(paper_path),
            "--model_name_t",
            upstream_model,
            "--model_name_v",
            upstream_model,
        ]
        print(f"[paper2poster] {' '.join(command)}")
        if args.dry_run:
            continue
        ensure_dir(target_dir)
        completed = subprocess.run(command, cwd=str(external_root), env=os.environ.copy())
        if completed.returncode:
            failures += 1
        else:
            poster_candidates = sorted(target_dir.glob("*.png"))
            if poster_candidates and not (target_dir / "poster.png").exists():
                poster_candidates[0].rename(target_dir / "poster.png")
    return 2 if failures else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run optional Paper2Poster baseline generation.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    return run_external_generation(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
