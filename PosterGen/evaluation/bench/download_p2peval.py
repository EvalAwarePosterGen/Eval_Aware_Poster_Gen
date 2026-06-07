"""Download and inspect ASC8384/P2PEval for P2P-style evaluation."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Dict, List

try:
    from .common import PROJECT_ROOT, dataset_root, ensure_dir, write_json
except ImportError:  # pragma: no cover - direct script execution
    from common import PROJECT_ROOT, dataset_root, ensure_dir, write_json


FULL_REQUIRED = {"paper.pdf", "poster.png", "checklist.yaml"}
OPTIONAL_FILES = {"poster.pdf"}


def _copy_full_record(source_dir: Path, target_dir: Path):
    ensure_dir(target_dir)
    for filename in sorted(FULL_REQUIRED | OPTIONAL_FILES):
        src = source_dir / filename
        if src.exists():
            shutil.copy2(src, target_dir / filename)


def _find_full_records(snapshot_dir: Path) -> List[Dict[str, str]]:
    records = []
    for directory in snapshot_dir.rglob("*"):
        if not directory.is_dir():
            continue
        filenames = {path.name for path in directory.iterdir() if path.is_file()}
        if FULL_REQUIRED.issubset(filenames):
            records.append({
                "paper_id": directory.name,
                "source_dir": str(directory),
                "paper_path": str(directory / "paper.pdf"),
                "reference_poster_path": str(directory / "poster.png"),
                "checklist_path": str(directory / "checklist.yaml"),
                "poster_pdf_path": str(directory / "poster.pdf") if (directory / "poster.pdf").exists() else None,
            })
    return records


def _file_inventory(root: Path) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for path in root.rglob("*"):
        if path.is_file():
            suffix = path.suffix.lower() or "<no_suffix>"
            counts[suffix] = counts.get(suffix, 0) + 1
    return counts


def _copy_local_samples(target_root: Path) -> List[Dict[str, str]]:
    source_root = PROJECT_ROOT / "P2P" / "eval" / "data"
    records = []
    if not source_root.exists():
        return records
    for directory in source_root.iterdir():
        if not directory.is_dir():
            continue
        filenames = {path.name for path in directory.iterdir() if path.is_file()}
        if not {"poster.png", "checklist.yaml"}.issubset(filenames):
            continue
        target_dir = ensure_dir(target_root / directory.name)
        for path in directory.iterdir():
            if path.is_file():
                shutil.copy2(path, target_dir / path.name)
        records.append({
            "paper_id": directory.name,
            "source_dir": str(directory),
            "paper_path": str(target_dir / "paper.pdf") if (target_dir / "paper.pdf").exists() else None,
            "reference_poster_path": str(target_dir / "poster.png"),
            "checklist_path": str(target_dir / "checklist.yaml"),
            "poster_pdf_path": str(target_dir / "poster.pdf") if (target_dir / "poster.pdf").exists() else None,
        })
    return records


def download_dataset(args: argparse.Namespace) -> Dict:
    target_root = Path(args.output_dir) if args.output_dir else dataset_root(args.run_id, "p2peval")
    ensure_dir(target_root)
    raw_dir = ensure_dir(target_root / "_snapshot")

    records: List[Dict[str, str]] = []
    if args.include_local_samples:
        records.extend(_copy_local_samples(target_root))

    if not args.local_only:
        from huggingface_hub import snapshot_download

        snapshot_dir = Path(snapshot_download(
            repo_id=args.repo_id,
            repo_type="dataset",
            local_dir=str(raw_dir),
            local_dir_use_symlinks=False,
        ))
        full_records = _find_full_records(snapshot_dir)
        for record in full_records:
            paper_id = record["paper_id"]
            _copy_full_record(Path(record["source_dir"]), target_root / paper_id)
            record.update({
                "paper_path": str(target_root / paper_id / "paper.pdf"),
                "reference_poster_path": str(target_root / paper_id / "poster.png"),
                "checklist_path": str(target_root / paper_id / "checklist.yaml"),
                "poster_pdf_path": str(target_root / paper_id / "poster.pdf") if (target_root / paper_id / "poster.pdf").exists() else None,
            })
            records.append(record)

    seen = set()
    deduped = []
    for record in records:
        if record["paper_id"] in seen:
            continue
        seen.add(record["paper_id"])
        deduped.append(record)

    schema_report = {
        "repo_id": args.repo_id,
        "raw_snapshot_dir": str(raw_dir),
        "file_inventory": _file_inventory(raw_dir) if raw_dir.exists() else {},
        "full_required_files": sorted(FULL_REQUIRED),
        "full_records_found": len(deduped),
        "full_eval_available": len(deduped) > 0,
    }
    manifest = {
        "dataset": "p2peval",
        "source": args.repo_id,
        "root": str(target_root),
        "count": len(deduped),
        "papers": deduped,
        "schema_report": schema_report,
    }
    write_json(target_root / "schema_report.json", schema_report)
    write_json(target_root / "manifest.json", manifest)
    print(f"[p2peval] full records found: {len(deduped)}")
    print(f"[p2peval] manifest saved to {target_root / 'manifest.json'}")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download and inspect ASC8384/P2PEval.")
    parser.add_argument("--run_id", default="default", help="Eval run id under PosterGen/eval_runs")
    parser.add_argument("--output_dir", default=None, help="Optional explicit output directory")
    parser.add_argument("--repo_id", default="ASC8384/P2PEval")
    parser.add_argument("--include_local_samples", action="store_true", help="Copy P2P/eval/data samples too")
    parser.add_argument("--local_only", action="store_true", help="Only use local P2P/eval/data samples")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    download_dataset(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
