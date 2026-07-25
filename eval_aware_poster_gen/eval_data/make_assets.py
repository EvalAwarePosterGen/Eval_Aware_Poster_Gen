"""Build reusable evaluation assets from a sequential dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import requests
import yaml

from eval_aware_poster_gen.config import ensure_dir, load_env, load_yaml, resolve_path
from eval_aware_poster_gen.generation.core.state.poster_state import TimingMetrics, _get_model_config
from eval_aware_poster_gen.manifest import (
    copy_if_exists,
    manifest_papers,
    paper_abs_path,
    read_manifest,
    split_csv,
    write_json,
)


def _extract_pdf_text(pdf_path: Path, max_chars: int = 28000) -> str:
    try:
        import fitz  # PyMuPDF
    except Exception as exc:  # pragma: no cover - depends on optional runtime
        raise RuntimeError("PyMuPDF is required to generate QA/checklist assets") from exc
    chunks: List[str] = []
    with fitz.open(pdf_path) as doc:
        for page in doc:
            chunks.append(page.get_text())
            if sum(len(chunk) for chunk in chunks) >= max_chars:
                break
    return "\n".join(chunks)[:max_chars]


def _llm_json(prompt: str, model_name: str, agent_name: str) -> Dict[str, Any]:
    from eval_aware_poster_gen.utils.langgraph_utils import LangGraphAgent, extract_json

    state = {"timing_metrics": TimingMetrics()}
    agent = LangGraphAgent("scientific poster evaluation asset builder", _get_model_config(model_name), state, agent_name)
    response = agent.step(prompt)
    data = extract_json(response.content)
    data["model"] = model_name
    data["input_tokens"] = response.input_tokens
    data["output_tokens"] = response.output_tokens
    return data


def _generate_qa(pdf_text: str, model_name: str) -> Dict[str, Any]:
    from eval_aware_poster_gen.utils.qa_utils import generate_qa

    return generate_qa(pdf_text, model_name, "eval_data_qa")


def _generate_checklist(pdf_text: str, model_name: str) -> Dict[str, Any]:
    prompt = f"""
Create a poster evaluation checklist for this paper.
Return strict JSON with:
{{
  "source": "generated_from_paper",
  "common": ["..."],
  "specific": ["..."]
}}
The common list should judge general scientific poster quality.
The specific list should judge whether this poster communicates this paper's exact method/results.
Use 8-12 common items and 8-12 specific items.

Paper text:
{pdf_text}
"""
    return _llm_json(prompt, model_name, "eval_data_checklist")


def _load_known_gt_map(config: Dict[str, Any]) -> Dict[str, Any]:
    assets = config.get("assets") or {}
    inline = assets.get("known_gt_posters") or {}
    map_file = assets.get("known_gt_map")
    if map_file:
        path = resolve_path(map_file, config.get("_config_dir"))
        if path and path.exists():
            with open(path, "r", encoding="utf-8") as f:
                loaded = yaml.safe_load(f) or {}
            inline.update(loaded)
    return inline


def _copy_or_download_gt(source: Any, target: Path) -> str | None:
    if not source:
        return None
    if isinstance(source, dict):
        source = source.get("url") or source.get("path")
    source = str(source)
    ensure_dir(target.parent)
    if source.startswith("http://") or source.startswith("https://"):
        response = requests.get(source, timeout=60)
        response.raise_for_status()
        target.write_bytes(response.content)
        return source
    local = Path(source)
    if local.exists():
        copy_if_exists(local, target)
        return source
    return None


def make_eval_data(args: argparse.Namespace) -> int:
    load_env()
    config = load_yaml(args.config)
    dataset_dir = resolve_path(config["input_dataset"])
    output_assets = resolve_path(config["output_assets"])
    if dataset_dir is None or output_assets is None:
        raise ValueError("eval_data config requires input_dataset and output_assets")
    manifest = read_manifest(dataset_dir)
    source_root = Path(manifest["_root"])
    assets_cfg = config.get("assets") or {}
    models = config.get("models") or {}
    selected = split_csv(args.paper_ids) or list(config.get("paper_ids") or [])
    selected_papers = manifest_papers(manifest, selected)

    if args.dry_run:
        for paper in selected_papers:
            paper_id = str(paper["paper_id"])
            if assets_cfg.get("generate_qa", False):
                print(f"[make-eval-data] would generate qa for {paper_id}")
            if assets_cfg.get("generate_checklist", False):
                print(f"[make-eval-data] would generate checklist for {paper_id}")
            if assets_cfg.get("download_known_gt_posters", False):
                print(f"[make-eval-data] would resolve reference poster for {paper_id}")
            print(f"[make-eval-data] would prepare {paper_id}")
        print(f"[make-eval-data] dry-run papers={len(selected_papers)}")
        return 0

    ensure_dir(output_assets)
    known_gt = _load_known_gt_map(config)
    out_papers = []

    for paper in selected_papers:
        paper_id = str(paper["paper_id"])
        source_pdf = paper_abs_path(source_root, paper, "paper_path")
        if not source_pdf:
            raise ValueError(f"{paper_id}: missing paper_path")
        target_dir = ensure_dir(output_assets / paper_id)
        copy_if_exists(source_pdf, target_dir / "paper.pdf")
        source_meta = paper_abs_path(source_root, paper, "meta_path")
        if source_meta and source_meta.exists():
            copy_if_exists(source_meta, target_dir / "meta.json")
        else:
            write_json(target_dir / "meta.json", {key: paper.get(key) for key in ("paper_id", "title", "old_id")})
        pdf_text = None
        if assets_cfg.get("generate_qa", False):
            if (target_dir / "qa.json").exists():
                print(f"[make-eval-data] {paper_id}: qa exists; skipping", flush=True)
            else:
                print(f"[make-eval-data] {paper_id}: extracting pdf text for qa", flush=True)
                pdf_text = pdf_text or _extract_pdf_text(source_pdf)
                qa_model = str(models.get("qa") or "gpt-4.1")
                print(f"[make-eval-data] {paper_id}: generating qa with {qa_model}", flush=True)
                write_json(target_dir / "qa.json", _generate_qa(pdf_text, qa_model))
                print(f"[make-eval-data] {paper_id}: wrote qa.json", flush=True)
        if assets_cfg.get("generate_checklist", False):
            if (target_dir / "checklist.yaml").exists():
                print(f"[make-eval-data] {paper_id}: checklist exists; skipping", flush=True)
            else:
                print(f"[make-eval-data] {paper_id}: extracting pdf text for checklist", flush=True)
                pdf_text = pdf_text or _extract_pdf_text(source_pdf)
                checklist_model = str(models.get("checklist") or "gpt-4.1-2025-04-14")
                print(f"[make-eval-data] {paper_id}: generating checklist with {checklist_model}", flush=True)
                checklist = _generate_checklist(pdf_text, checklist_model)
                print(f"[make-eval-data] {paper_id}: writing checklist.yaml", flush=True)
                with open(target_dir / "checklist.yaml", "w", encoding="utf-8") as f:
                    yaml.safe_dump(checklist, f, allow_unicode=True, sort_keys=False)
                print(f"[make-eval-data] {paper_id}: wrote checklist.yaml", flush=True)
        gt_source = None
        if assets_cfg.get("download_known_gt_posters", False):
            gt_source = _copy_or_download_gt(
                known_gt.get(paper_id) or known_gt.get(str(paper.get("old_id"))),
                target_dir / "reference_poster.png",
            )
        out_papers.append({
            "paper_id": paper_id,
            "title": paper.get("title"),
            "old_id": paper.get("old_id"),
            "paper_path": f"{paper_id}/paper.pdf",
            "meta_path": f"{paper_id}/meta.json",
            "qa_path": f"{paper_id}/qa.json" if (target_dir / "qa.json").exists() else None,
            "checklist_path": f"{paper_id}/checklist.yaml" if (target_dir / "checklist.yaml").exists() else None,
            "reference_poster_path": f"{paper_id}/reference_poster.png" if (target_dir / "reference_poster.png").exists() else None,
            "reference_poster_source": gt_source,
        })
        print(f"[make-eval-data] prepared {paper_id}", flush=True)

    write_json(output_assets / "manifest.json", {
        "asset_id": output_assets.name,
        "source_dataset_id": manifest.get("dataset_id"),
        "id_scheme": "sequential_3digit",
        "papers": out_papers,
    })
    print(f"[make-eval-data] wrote manifest: {output_assets / 'manifest.json'}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate QA/checklist/reference-poster evaluation assets.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--paper_ids", default=None)
    parser.add_argument("--dry_run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    return make_eval_data(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
