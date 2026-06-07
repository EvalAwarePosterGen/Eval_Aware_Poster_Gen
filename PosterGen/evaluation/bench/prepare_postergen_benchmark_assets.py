"""Prepare local PosterGen papers with benchmark-style QA/checklist assets."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from urllib.parse import urljoin
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from .common import (
        PROJECT_ROOT,
        POSTERGEN_ROOT,
        copy_file,
        dataset_root,
        ensure_dir,
        python_executable,
        read_json,
        run_command,
        safe_id,
        write_json,
    )
except ImportError:  # pragma: no cover - direct script execution
    from common import (
        PROJECT_ROOT,
        POSTERGEN_ROOT,
        copy_file,
        dataset_root,
        ensure_dir,
        python_executable,
        read_json,
        run_command,
        safe_id,
        write_json,
    )


PAPER2POSTER_ROOT = PROJECT_ROOT / "Paper2Poster"
P2P_ROOT = PROJECT_ROOT / "P2P"
KNOWN_GT_POSTER_SOURCES = {
    "Can_LLMs_Really_Learn_to_Translate_a_Low-Resource_Language_from_One_Grammar_Book": {
        "url": "https://iclr.cc/virtual/2025/poster/29173",
        "source": "iclr_2025_virtual_poster_page",
    },
    "Can_Watermarked_LLMs_be_Identified_by_Users_via_Crafted_Prompts": {
        "url": "https://iclr.cc/virtual/2025/poster/27962",
        "source": "iclr_2025_virtual_poster_page",
    },
    "DEAL_Data-Efficient_Adversarial_Learning_for_High-Quality_Infrared_Imaging": {
        "url": "https://cvpr2023.thecvf.com/virtual/2025/poster/32549",
        "source": "cvpr_virtual_poster_page",
    },
    "Differentially_Private_CutMix_for_Split_Learning_with_Vision_Transformer": {
        "url": "https://nips.cc/virtual/2022/61269",
        "source": "neurips_2022_virtual_poster_page",
    },
    "Neural_Encoding_and_Decoding_at_Scale": {
        "url": "https://icml.cc/virtual/2025/poster/43679",
        "source": "icml_2025_virtual_poster_page",
    },
    "Object_Pose_Estimation_with_Statistical_Guarantees_Conformal_Keypoint_Detection_and_Geometric_Uncertainty_Propagation": {
        "url": "https://cvpr.thecvf.com/virtual/2023/poster/23288",
        "source": "cvpr_2023_virtual_poster_page",
    },
    "Truly_Scale_Equivariant_Deep_Nets_with_Fourier_Layers": {
        "url": "https://neurips.cc/virtual/2023/poster/71980",
        "source": "neurips_2023_virtual_poster_page",
    },
}


def _norm_key(value: str) -> str:
    return safe_id(value).lower().replace("_", " ").strip()


def _parse_qa(raw_qa: Any) -> Dict[str, Any]:
    if isinstance(raw_qa, dict):
        return raw_qa
    if not raw_qa:
        return {}
    return json.loads(raw_qa)


def _download_file(url: str, output_path: Path, overwrite: bool = False, timeout: int = 60) -> bool:
    if not url:
        return False
    if output_path.exists() and not overwrite:
        return True
    import requests

    ensure_dir(output_path.parent)
    with requests.get(url, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        with open(output_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    return True


def _download_url(url: str, timeout: int = 60):
    import requests

    return requests.get(url, stream=True, timeout=timeout, headers={"User-Agent": "PosterGen-eval/1.0"})


def _pdf_first_page_to_png(pdf_path: Path, png_path: Path) -> bool:
    try:
        import fitz

        document = fitz.open(str(pdf_path))
        page = document.load_page(0)
        pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
        ensure_dir(png_path.parent)
        pixmap.save(str(png_path))
        document.close()
        return png_path.exists()
    except Exception:
        return False


def _save_reference_response(response, target_dir: Path, overwrite: bool) -> Optional[str]:
    content_type = response.headers.get("content-type", "").lower()
    final_url = response.url
    if "application/pdf" in content_type or final_url.lower().split("?")[0].endswith(".pdf"):
        pdf_path = target_dir / "poster.pdf"
        if not pdf_path.exists() or overwrite:
            with open(pdf_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        if _pdf_first_page_to_png(pdf_path, target_dir / "poster.png"):
            return "pdf_first_page"
        return "poster_pdf_only"
    if "image/" in content_type or final_url.lower().split("?")[0].endswith((".png", ".jpg", ".jpeg", ".webp")):
        suffix = Path(final_url.split("?")[0]).suffix.lower() or ".png"
        raw_path = target_dir / f"poster_source{suffix}"
        if not raw_path.exists() or overwrite:
            with open(raw_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        try:
            from PIL import Image

            with Image.open(raw_path) as image:
                image.convert("RGB").save(target_dir / "poster.png")
            return "image"
        except Exception:
            return None
    return None


def _candidate_asset_urls(page_url: str, html: str) -> List[str]:
    candidates = []
    patterns = [
        r'<meta[^>]+(?:property|name)=["\']og:image["\'][^>]+content=["\']([^"\']+)["\']',
        r'<a[^>]+href=["\']([^"\']*(?:poster|Poster)[^"\']*\.(?:pdf|png|jpg|jpeg|webp)(?:\?[^"\']*)?)["\']',
        r'<img[^>]+src=["\']([^"\']*(?:poster|Poster)[^"\']*\.(?:png|jpg|jpeg|webp)(?:\?[^"\']*)?)["\']',
        r'["\']([^"\']+\.(?:pdf|png|jpg|jpeg|webp)(?:\?[^"\']*)?)["\']',
    ]
    for pattern in patterns:
        for match in re.findall(pattern, html, flags=re.IGNORECASE):
            url = urljoin(page_url, match)
            if url not in candidates:
                candidates.append(url)
    return [url for url in candidates if "poster" in url.lower()]


def _screenshot_page(url: str, output_path: Path, timeout_ms: int = 60000) -> bool:
    try:
        from playwright.sync_api import sync_playwright

        ensure_dir(output_path.parent)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            page = browser.new_page(viewport={"width": 1600, "height": 1100})
            page.goto(url, wait_until="networkidle", timeout=timeout_ms)
            page.screenshot(path=str(output_path), full_page=False)
            browser.close()
        return output_path.exists()
    except Exception:
        return False


def _download_known_gt_poster(paper_id: str, target_dir: Path, args: argparse.Namespace) -> Optional[str]:
    if not args.download_known_gt_posters:
        return None
    source = KNOWN_GT_POSTER_SOURCES.get(paper_id)
    if not source:
        return None
    if (target_dir / "poster.png").exists() and not args.overwrite:
        return f"{source['source']}:existing"

    url = source["url"]
    try:
        response = _download_url(url, timeout=args.gt_download_timeout)
        response.raise_for_status()
        kind = _save_reference_response(response, target_dir, args.overwrite)
        if kind:
            return f"{source['source']}:{kind}"

        html = response.text
        for candidate in _candidate_asset_urls(url, html):
            candidate_response = _download_url(candidate, timeout=args.gt_download_timeout)
            if candidate_response.status_code >= 400:
                continue
            kind = _save_reference_response(candidate_response, target_dir, args.overwrite)
            if kind and (target_dir / "poster.png").exists():
                return f"{source['source']}:{kind}"

        if args.gt_screenshot_pages and _screenshot_page(url, target_dir / "poster.png", timeout_ms=args.gt_download_timeout * 1000):
            return f"{source['source']}:webpage_screenshot"
    except Exception as exc:
        print(f"[prepare-assets] known GT download failed for {paper_id}: {exc}")
    return None


def _write_meta_from_poster(poster_path: Path, meta_path: Path):
    if not poster_path.exists():
        return
    try:
        from PIL import Image

        with Image.open(poster_path) as image:
            write_json(meta_path, {"width": image.size[0], "height": image.size[1]})
    except Exception:
        return


def _local_papers(source_data_dir: Path, paper_ids: Optional[List[str]], limit: Optional[int]) -> List[Dict[str, Any]]:
    wanted = set(paper_ids or [])
    rows = []
    for paper_path in sorted(source_data_dir.glob("*/paper.pdf")):
        paper_dir = paper_path.parent
        paper_id = paper_dir.name
        if wanted and paper_id not in wanted:
            continue
        rows.append({
            "paper_id": paper_id,
            "title": paper_id.replace("_", " "),
            "source_dir": str(paper_dir),
            "paper_path": str(paper_path),
            "logo_path": str(paper_dir / "logo.png") if (paper_dir / "logo.png").exists() else None,
            "aff_logo_path": str(paper_dir / "aff.png") if (paper_dir / "aff.png").exists() else None,
        })
        if limit is not None and len(rows) >= limit:
            break
    return rows


def _paper2poster_index(args: argparse.Namespace) -> Dict[str, Dict[str, Any]]:
    if args.skip_hf_match:
        return {}
    try:
        from datasets import load_dataset

        dataset = load_dataset(args.paper2poster_repo_id, split=args.paper2poster_split)
    except Exception as exc:
        print(f"[prepare-assets] Paper2Poster HF match unavailable: {exc}")
        return {}

    index: Dict[str, Dict[str, Any]] = {}
    for item in dataset:
        title = str(item.get("title") or "")
        if not title:
            continue
        item = dict(item)
        index[_norm_key(title)] = item
        index[_norm_key(safe_id(title))] = item
    return index


def _find_full_p2p_records(root: Path) -> Dict[str, Dict[str, Any]]:
    if not root or not root.exists():
        return {}
    records: Dict[str, Dict[str, Any]] = {}
    for directory in root.rglob("*"):
        if not directory.is_dir():
            continue
        required = {"poster.png", "checklist.yaml"}
        filenames = {path.name for path in directory.iterdir() if path.is_file()}
        if not required.issubset(filenames):
            continue
        record = {
            "paper_id": directory.name,
            "source_dir": str(directory),
            "paper_path": str(directory / "paper.pdf") if (directory / "paper.pdf").exists() else None,
            "reference_poster_path": str(directory / "poster.png"),
            "checklist_path": str(directory / "checklist.yaml"),
            "poster_pdf_path": str(directory / "poster.pdf") if (directory / "poster.pdf").exists() else None,
        }
        records[_norm_key(directory.name)] = record
    return records


def _extract_pdf_text(pdf_path: Path, max_chars: int = 24000) -> str:
    try:
        import fitz

        document = fitz.open(str(pdf_path))
        chunks = [page.get_text("text") for page in document]
        text = "\n".join(chunk for chunk in chunks if chunk)
    except Exception:
        text = ""
    return text[:max_chars]


def _normalize_checklist_items(raw: Any, paper_title: str) -> List[Dict[str, Any]]:
    raw_items = raw.get("checklist", raw.get("items", [])) if isinstance(raw, dict) else raw
    items = []
    if isinstance(raw_items, list):
        for item in raw_items:
            if isinstance(item, dict):
                description = str(item.get("description") or item.get("criterion") or item.get("item") or "").strip()
                max_score = item.get("max_score", 5)
            else:
                description = str(item).strip()
                max_score = 5
            if not description:
                continue
            try:
                max_score = int(max_score)
            except Exception:
                max_score = 5
            items.append({"description": description, "max_score": max(1, max_score)})
    if items:
        return items[:12]
    return [
        {"description": f"Title and authors accurately identify the paper: {paper_title}.", "max_score": 5},
        {"description": "The poster clearly communicates the problem, method, results, and impact.", "max_score": 5},
        {"description": "Figures and tables are relevant, readable, and placed near supporting text.", "max_score": 5},
        {"description": "Typography, white space, and color choices support conference-poster readability.", "max_score": 5},
        {"description": "Claims, numbers, formulas, and terminology remain faithful to the source paper.", "max_score": 5},
    ]


def _write_generated_checklist(path: Path, paper_title: str, paper_text: str, args: argparse.Namespace) -> str:
    if args.dry_run:
        return "dry_run"
    if str(args.checklist_model_name).lower() in {"static", "synthetic"}:
        checklist = {
            "name": "synthetic_scientific_poster_checklist",
            "source": "synthetic_diagnostic_not_official_gt",
            "checklist": _normalize_checklist_items([], paper_title),
        }
        write_json(path, checklist)
        return "synthetic_diagnostic"

    if str(POSTERGEN_ROOT) not in sys.path:
        sys.path.insert(0, str(POSTERGEN_ROOT))
    from src.state.poster_state import TimingMetrics, _get_model_config
    from utils.langgraph_utils import LangGraphAgent, extract_json

    prompt = f"""
Generate a paper-specific scientific poster evaluation checklist.

The checklist will be used to compare a generated poster against a reference
poster for the same paper. Focus on semantic coverage, reader understanding,
visual communication of method/results, and scientific poster design quality.

Return strict JSON only:
{{
  "name": "llm_generated_scientific_poster_checklist",
  "source": "llm_generated_diagnostic_not_official_gt",
  "checklist": [
    {{"description": "A concrete criterion.", "max_score": 5}}
  ]
}}

Use 8 to 10 checklist items. Each description must be independently gradable
from the poster image. Do not mention this instruction.

Paper title:
{paper_title}

Paper text excerpt:
{paper_text}
"""
    state = {"timing_metrics": TimingMetrics()}
    agent = LangGraphAgent(
        "scientific poster checklist generator",
        _get_model_config(args.checklist_model_name),
        state,
        "benchmark_checklist_generator",
    )
    response = agent.step(prompt)
    parsed = extract_json(response.content)
    checklist = {
        "name": str(parsed.get("name") or "llm_generated_scientific_poster_checklist"),
        "source": "llm_generated_diagnostic_not_official_gt",
        "model": args.checklist_model_name,
        "checklist": _normalize_checklist_items(parsed, paper_title),
    }
    write_json(path, checklist)
    return "llm_generated_diagnostic"


def _generate_missing_qa(target_dir: Path, args: argparse.Namespace) -> str:
    qa_path = target_dir / "o3_qa.json"
    if qa_path.exists() and not args.overwrite:
        return "existing"
    script = PAPER2POSTER_ROOT / "Paper2Poster-eval" / "create_paper_questions.py"
    if not script.exists():
        return "missing_script"
    command = [
        python_executable(),
        str(script),
        "--paper_folder",
        str(target_dir.resolve()),
        "--model_name",
        args.qa_model_name,
    ]
    env = {
        "PYTHONPATH": os.pathsep.join([
            str(PAPER2POSTER_ROOT),
            os.environ.get("PYTHONPATH", ""),
        ])
    }
    return_code = run_command(command, cwd=PAPER2POSTER_ROOT, env=env, dry_run=args.dry_run)
    if return_code != 0:
        return f"generation_failed_{return_code}"
    if args.qa_model_name != "o3":
        generated = target_dir / f"{args.qa_model_name}_qa.json"
        if generated.exists():
            shutil.copy2(generated, qa_path)
    return "generated_from_paper" if qa_path.exists() else "missing_after_generation"


def prepare_assets(args: argparse.Namespace) -> Dict[str, Any]:
    source_data_dir = Path(args.source_data_dir)
    if not source_data_dir.is_absolute():
        source_data_dir = POSTERGEN_ROOT / source_data_dir
    output_root = Path(args.output_dir) if args.output_dir else dataset_root(args.run_id, "postergen_enriched")
    ensure_dir(output_root)

    paper_ids = [item.strip() for item in args.paper_ids.split(",") if item.strip()] if args.paper_ids else None
    local_papers = _local_papers(source_data_dir, paper_ids, args.limit)
    p2p_index = _paper2poster_index(args)
    p2peval_index = _find_full_p2p_records(Path(args.p2peval_dir)) if args.p2peval_dir else {}

    rows = []
    for paper in local_papers:
        paper_id = safe_id(paper["paper_id"])
        title = paper["title"]
        target_dir = ensure_dir(output_root / paper_id)
        copy_file(Path(paper["paper_path"]), target_dir / "paper.pdf")
        if paper.get("logo_path"):
            copy_file(Path(paper["logo_path"]), target_dir / "logo.png")
        if paper.get("aff_logo_path"):
            copy_file(Path(paper["aff_logo_path"]), target_dir / "aff.png")

        if args.overwrite and args.skip_hf_match and args.generate_missing_qa:
            for qa_file in target_dir.glob("*_qa.json"):
                qa_file.unlink(missing_ok=True)
        if args.overwrite and args.skip_hf_match and args.generate_missing_checklist:
            (target_dir / "checklist.yaml").unlink(missing_ok=True)

        qa_source = None
        reference_poster_source = None
        checklist_source = None
        match = p2p_index.get(_norm_key(title)) or p2p_index.get(_norm_key(paper_id))
        if match:
            qa = _parse_qa(match.get("qa"))
            if qa:
                write_json(target_dir / "o3_qa.json", qa)
                qa_source = "paper2poster_hf"
            try:
                if _download_file(str(match.get("image_url")), target_dir / "poster.png", overwrite=args.overwrite):
                    reference_poster_source = "paper2poster_hf"
                    _write_meta_from_poster(target_dir / "poster.png", target_dir / "meta.json")
            except Exception as exc:
                print(f"[prepare-assets] failed to download GT poster for {paper_id}: {exc}")

        if not (target_dir / "poster.png").exists():
            known_gt_source = _download_known_gt_poster(paper_id, target_dir, args)
            if known_gt_source:
                reference_poster_source = known_gt_source
                _write_meta_from_poster(target_dir / "poster.png", target_dir / "meta.json")

        p2p_match = p2peval_index.get(_norm_key(title)) or p2peval_index.get(_norm_key(paper_id))
        if p2p_match:
            copy_file(Path(p2p_match["reference_poster_path"]), target_dir / "poster.png")
            copy_file(Path(p2p_match["checklist_path"]), target_dir / "checklist.yaml")
            if p2p_match.get("poster_pdf_path"):
                copy_file(Path(p2p_match["poster_pdf_path"]), target_dir / "poster.pdf")
            reference_poster_source = "p2peval"
            checklist_source = "p2peval"
            _write_meta_from_poster(target_dir / "poster.png", target_dir / "meta.json")

        if not (target_dir / "o3_qa.json").exists() and args.generate_missing_qa:
            qa_source = _generate_missing_qa(target_dir, args)
        elif (target_dir / "o3_qa.json").exists() and not qa_source:
            qa_source = "existing"

        if not (target_dir / "checklist.yaml").exists() and args.generate_missing_checklist:
            paper_text = _extract_pdf_text(target_dir / "paper.pdf")
            checklist_source = _write_generated_checklist(target_dir / "checklist.yaml", title, paper_text, args)
        elif (target_dir / "checklist.yaml").exists() and not checklist_source:
            checklist_source = "existing"

        if not (target_dir / "meta.json").exists() and (target_dir / "poster.png").exists():
            _write_meta_from_poster(target_dir / "poster.png", target_dir / "meta.json")

        row = {
            "paper_id": paper_id,
            "title": title,
            "dataset": "postergen_enriched",
            "paper_path": str(target_dir / "paper.pdf"),
            "logo_path": str(target_dir / "logo.png") if (target_dir / "logo.png").exists() else None,
            "aff_logo_path": str(target_dir / "aff.png") if (target_dir / "aff.png").exists() else None,
            "reference_poster_path": str(target_dir / "poster.png") if (target_dir / "poster.png").exists() else None,
            "qa_path": str(target_dir / "o3_qa.json") if (target_dir / "o3_qa.json").exists() else None,
            "checklist_path": str(target_dir / "checklist.yaml") if (target_dir / "checklist.yaml").exists() else None,
            "poster_pdf_path": str(target_dir / "poster.pdf") if (target_dir / "poster.pdf").exists() else None,
            "meta_path": str(target_dir / "meta.json") if (target_dir / "meta.json").exists() else None,
            "qa_source": qa_source,
            "reference_poster_source": reference_poster_source,
            "reference_poster_is_official": bool(reference_poster_source) and "webpage_screenshot" not in str(reference_poster_source),
            "checklist_source": checklist_source,
            "paper2poster_eval_available": (target_dir / "o3_qa.json").exists(),
            "gt_dependent_eval_available": (target_dir / "poster.png").exists(),
            "p2p_eval_available": (target_dir / "poster.png").exists() and (target_dir / "checklist.yaml").exists(),
            "diagnostic_checklist": checklist_source in {"synthetic_diagnostic", "llm_generated_diagnostic"},
        }
        write_json(target_dir / "metadata.json", row)
        rows.append(row)
        print(f"[prepare-assets] prepared {paper_id}")

    manifest = {
        "dataset": "postergen_enriched",
        "root": str(output_root),
        "source_data_dir": str(source_data_dir),
        "count": len(rows),
        "papers": rows,
    }
    write_json(output_root / "manifest.json", manifest)
    print(f"[prepare-assets] manifest saved to {output_root / 'manifest.json'}")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare PosterGen local papers as benchmark-style assets.")
    parser.add_argument("--run_id", required=True)
    parser.add_argument("--source_data_dir", default="data")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--paper_ids", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--paper2poster_repo_id", default="Paper2Poster/Paper2Poster")
    parser.add_argument("--paper2poster_split", default="train")
    parser.add_argument("--skip_hf_match", action="store_true")
    parser.add_argument("--download_known_gt_posters", action="store_true", help="Download known GT poster assets for PosterGen local papers")
    parser.add_argument("--gt_screenshot_pages", action="store_true", help="Fallback to screenshotting virtual poster pages when no direct asset is found")
    parser.add_argument("--gt_download_timeout", type=int, default=60)
    parser.add_argument("--p2peval_dir", default=None, help="Optional downloaded P2PEval directory/snapshot to match by id/title")
    parser.add_argument("--generate_missing_qa", action="store_true")
    parser.add_argument("--qa_model_name", default="gpt-4.1")
    parser.add_argument("--generate_missing_checklist", action="store_true")
    parser.add_argument("--checklist_model_name", default="gpt-4.1-2025-04-14")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    prepare_assets(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
