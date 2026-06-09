"""Audit release-critical files and ignore rules for the monorepo package."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Iterable, List, Tuple


ROOT = Path(__file__).resolve().parents[1]

SOURCE_PATHS = (
    "PosterGen/evaluation/bench/run_all_evals.py",
    "PosterGen/evaluation/bench/run_paper2poster_generation.py",
    "PosterGen/src/agents/eval_aware_layout.py",
    "Paper2Poster/PosterAgent/new_pipeline.py",
    "Paper2Poster/PosterAgent/tree_split_layout.py",
    "Paper2Poster/Paper2Poster-eval/eval_poster_pipeline.py",
    "P2P/eval/eval_checklist.py",
    "P2P/eval/common.yaml",
)

REQUIRED_ASSET_FILES = (
    "Paper2Poster/assets/h1_example/h1_pos.jpg",
    "Paper2Poster/assets/h1_example/h1_neg.jpg",
    "Paper2Poster/assets/overflow_example_v2/neg.jpg",
    "Paper2Poster/assets/overflow_example_v2/pos.jpg",
)

IGNORED_ARTIFACT_PROBES = (
    "PosterGen/eval_runs/final_postergen/aggregate/report.json",
    "PosterGen/output/example.png",
    "Paper2Poster/Paper2Poster-data/example/poster.png",
    "P2P/eval/temp-v2/example/poster.png",
)


def _run_git_check_ignore(path: str) -> bool:
    completed = subprocess.run(
        ["git", "check-ignore", "-q", "--", path],
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return completed.returncode == 0


def _first_train_txt() -> Path | None:
    train_dir = ROOT / "Paper2Poster" / "assets" / "poster_data" / "Train"
    if not train_dir.exists():
        return None
    return next(train_dir.rglob("*.txt"), None)


def _first_train_pdf() -> Path | None:
    train_dir = ROOT / "Paper2Poster" / "assets" / "poster_data" / "Train"
    if not train_dir.exists():
        return None
    return next(train_dir.rglob("*.pdf"), None)


def _rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _check_exists(paths: Iterable[str]) -> List[str]:
    failures = []
    for path in paths:
        if not (ROOT / path).exists():
            failures.append(f"missing required path: {path}")
    return failures


def _check_not_ignored(paths: Iterable[str]) -> List[str]:
    failures = []
    for path in paths:
        if _run_git_check_ignore(path):
            failures.append(f"required path is ignored: {path}")
    return failures


def _check_ignored(paths: Iterable[str]) -> List[str]:
    failures = []
    for path in paths:
        if not _run_git_check_ignore(path):
            failures.append(f"generated/heavy path is not ignored: {path}")
    return failures


def main() -> int:
    failures: List[str] = []

    required_paths = list(SOURCE_PATHS) + list(REQUIRED_ASSET_FILES)
    train_txt = _first_train_txt()
    if train_txt is None:
        failures.append("missing required Paper2Poster Train txt files: Paper2Poster/assets/poster_data/Train/**/*.txt")
    else:
        required_paths.append(_rel(train_txt))

    ignored_paths = list(IGNORED_ARTIFACT_PROBES)
    train_pdf = _first_train_pdf()
    if train_pdf is not None:
        ignored_paths.append(_rel(train_pdf))

    failures.extend(_check_exists(required_paths))
    failures.extend(_check_not_ignored(required_paths))
    failures.extend(_check_ignored(ignored_paths))

    if failures:
        print("[audit] FAIL")
        for failure in failures:
            print(f" - {failure}")
        return 1

    print("[audit] PASS")
    print(f" - checked required source/assets: {len(required_paths)}")
    print(f" - checked ignored generated/heavy probes: {len(ignored_paths)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
