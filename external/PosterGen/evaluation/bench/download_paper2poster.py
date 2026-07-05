"""Download and prepare the Paper2Poster benchmark dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

try:
    from .common import dataset_root, ensure_dir, safe_id, write_json
except ImportError:  # pragma: no cover - direct script execution
    from common import dataset_root, ensure_dir, safe_id, write_json


def _download_file(url: str, output_path: Path, overwrite: bool = False, timeout: int = 60):
    if output_path.exists() and not overwrite:
        return
    import requests

    ensure_dir(output_path.parent)
    with requests.get(url, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        with open(output_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)


def _write_meta_json(poster_path: Path, meta_path: Path):
    if not poster_path.exists():
        return
    from PIL import Image

    with Image.open(poster_path) as image:
        meta = {"width": image.size[0], "height": image.size[1]}
    write_json(meta_path, meta)


def _parse_qa(raw_qa: Any) -> Dict[str, Any]:
    if isinstance(raw_qa, dict):
        return raw_qa
    if raw_qa is None:
        return {}
    return json.loads(raw_qa)


def download_dataset(args: argparse.Namespace) -> Dict[str, Any]:
    from datasets import load_dataset

    root = Path(args.output_dir) if args.output_dir else dataset_root(args.run_id, "paper2poster")
    ensure_dir(root)

    dataset = load_dataset(args.repo_id, split=args.split)
    rows = []
    for index, item in enumerate(dataset):
        if args.limit is not None and len(rows) >= args.limit:
            break

        title = str(item.get("title") or f"paper_{index:04d}")
        paper_id = safe_id(title)
        paper_dir = ensure_dir(root / paper_id)
        paper_path = paper_dir / "paper.pdf"
        poster_path = paper_dir / "poster.png"
        qa_path = paper_dir / "o3_qa.json"
        meta_path = paper_dir / "meta.json"

        write_json(qa_path, _parse_qa(item.get("qa")))
        _download_file(str(item.get("paper_url")), paper_path, overwrite=args.overwrite)
        _download_file(str(item.get("image_url")), poster_path, overwrite=args.overwrite)
        _write_meta_json(poster_path, meta_path)

        row = {
            "paper_id": paper_id,
            "title": title,
            "conference": item.get("conference"),
            "year": item.get("year"),
            "paper_url": item.get("paper_url"),
            "image_url": item.get("image_url"),
            "paper_path": str(paper_path),
            "reference_poster_path": str(poster_path),
            "qa_path": str(qa_path),
            "meta_path": str(meta_path),
        }
        write_json(paper_dir / "metadata.json", row)
        rows.append(row)
        print(f"[paper2poster] prepared {len(rows)}: {paper_id}")

    manifest = {
        "dataset": "paper2poster",
        "source": args.repo_id,
        "split": args.split,
        "root": str(root),
        "count": len(rows),
        "papers": rows,
    }
    write_json(root / "manifest.json", manifest)
    print(f"[paper2poster] manifest saved to {root / 'manifest.json'}")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download Paper2Poster benchmark data.")
    parser.add_argument("--run_id", default="default", help="Eval run id under PosterGen/eval_runs")
    parser.add_argument("--output_dir", default=None, help="Optional explicit output directory")
    parser.add_argument("--repo_id", default="Paper2Poster/Paper2Poster")
    parser.add_argument("--split", default="train")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    download_dataset(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
