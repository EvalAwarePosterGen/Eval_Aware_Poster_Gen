"""Import externally generated posters into the EAPG generated_posters layout."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from eval_aware_poster_gen.config import ensure_dir, load_yaml, resolve_path
from eval_aware_poster_gen.manifest import read_manifest, write_json


def import_posters(args: argparse.Namespace) -> int:
    config = load_yaml(args.config)
    source_dir = resolve_path(config["source_dir"])
    output_dir = resolve_path(config["output_dir"])
    dataset_dir = resolve_path(config.get("input_dataset")) if config.get("input_dataset") else None
    method = str(config.get("method") or (output_dir.name if output_dir else "external_import"))
    if source_dir is None or output_dir is None:
        raise ValueError("import config requires source_dir and output_dir")
    ensure_dir(output_dir)
    paper_ids = []
    if dataset_dir:
        paper_ids = [paper["paper_id"] for paper in read_manifest(dataset_dir).get("papers", [])]
    else:
        paper_ids = [path.name for path in sorted(source_dir.iterdir()) if path.is_dir()]
    for paper_id in paper_ids:
        source_paper_dir = source_dir / paper_id
        poster = source_paper_dir / "poster.png"
        if not poster.exists():
            pngs = sorted(source_paper_dir.glob("*.png"))
            poster = pngs[0] if pngs else poster
        if not poster.exists():
            print(f"[import-posters] missing poster for {paper_id}")
            continue
        target_dir = ensure_dir(output_dir / method / paper_id)
        shutil.copy2(poster, target_dir / "poster.png")
        pptx = source_paper_dir / "poster.pptx"
        if pptx.exists():
            shutil.copy2(pptx, target_dir / "poster.pptx")
        write_json(target_dir / "method_meta.json", {"method": method, "paper_id": paper_id, "source_dir": str(source_paper_dir)})
        print(f"[import-posters] imported {method}/{paper_id}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Import external poster PNG/PPTX artifacts.")
    parser.add_argument("--config", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    return import_posters(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
