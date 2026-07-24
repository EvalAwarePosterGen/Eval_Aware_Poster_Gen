"""Required lightweight assets for the Paper2Poster baseline."""

from __future__ import annotations

from pathlib import Path
from typing import List

try:
    from .common import PROJECT_ROOT
except ImportError:  # pragma: no cover - direct script execution
    from common import PROJECT_ROOT


PAPER2POSTER_ROOT = PROJECT_ROOT / "Paper2Poster"
REQUIRED_ASSET_FILES = (
    Path("assets/h1_example/h1_pos.jpg"),
    Path("assets/h1_example/h1_neg.jpg"),
    Path("assets/overflow_example_v2/neg.jpg"),
    Path("assets/overflow_example_v2/pos.jpg"),
)
REQUIRED_TRAIN_GLOB = "assets/poster_data/Train/**/*.txt"


def missing_paper2poster_assets(root: Path | None = None) -> List[str]:
    """Return missing lightweight assets needed by PosterAgent.new_pipeline."""
    base = root or PAPER2POSTER_ROOT
    missing = [str(path.as_posix()) for path in REQUIRED_ASSET_FILES if not (base / path).exists()]
    if not list(base.glob(REQUIRED_TRAIN_GLOB)):
        missing.append(REQUIRED_TRAIN_GLOB)
    return missing


def format_missing_assets(missing: List[str]) -> str:
    if not missing:
        return ""
    return "missing Paper2Poster required assets: " + ", ".join(missing)
