# Eval-Aware Scientific Poster Generation

This repository packages the eval-aware PosterGen pipeline, imported baseline
code, and benchmark adapters used for scientific poster generation experiments.

## Repository Layout

```text
PosterGen/      Main poster generation pipeline, eval-aware agents, benchmark wrappers
Paper2Poster/   External Paper2Poster baseline and PaperQuiz-style evaluation code
P2P/            External P2P/P2PEval checklist evaluation code
PaperX/         Related-work code kept for reference
```

`PosterGen/data/` contains the small local example papers used by the smoke and
10-paper local benchmark. Generated outputs, benchmark downloads, and evaluation
results are intentionally ignored by Git.

## Environment Setup

Use Python 3.11. A single environment is enough for the integrated benchmark,
but Paper2Poster has a large dependency set; if dependency conflicts appear,
install Paper2Poster in a separate environment and use the PosterGen preflight
checks to decide whether to run that baseline.

```bash
conda create -n poster python=3.11
conda activate poster
python -m pip install --upgrade pip setuptools wheel

cd PosterGen
pip install -r requirements.txt
pip install -e .

cd ../P2P
pip install -r requirements.txt

cd ../Paper2Poster
pip install -r requirements.txt
```

System dependencies:

- LibreOffice: converts generated PPTX files to rendered PNGs.
- Tesseract OCR: used by Paper2Poster word/token count metrics.
- Poppler/PyMuPDF-compatible PDF tooling: used by PDF/image conversion paths.
- An OpenAI-compatible API key: used by generation, offline VLM judging, QA, and
  checklist generation/evaluation.

Set API credentials before running generation or model-based evaluation. The
recommended path is `PosterGen/.env`, which matches the benchmark entrypoints:

```bash
cd PosterGen
cp .env.example .env
```

Then edit `PosterGen/.env`:

```env
OPENAI_API_KEY=your_api_key
OPENAI_BASE_URL=
```

Shell environment variables also work:

```bash
export OPENAI_API_KEY=...
export OPENAI_BASE_URL=...  # optional
```

On Windows PowerShell:

```powershell
$env:OPENAI_API_KEY="..."
$env:OPENAI_BASE_URL="..."  # optional
```

Credential loading behavior:

- `run_all_evals` explicitly loads `PosterGen/.env` before launching generation
  or evaluation stages.
- PosterGen model calls use `load_dotenv(override=True)`, so values in
  `PosterGen/.env` can override same-name shell variables.
- Paper2Poster/P2P subprocesses launched by `run_all_evals` inherit the loaded
  environment. If you run their upstream scripts directly from `Paper2Poster/`
  or `P2P/`, export the variables in that shell or create a local `.env` there.

## A. Generation Pipeline

Run from `PosterGen/`.

Small smoke generation on local example papers:

```bash
cd PosterGen
python -m evaluation.bench.run_generation \
  --run_id demo_gen \
  --dataset postergen_local \
  --methods eval_aware,postergen_original \
  --limit 1 \
  --skip_existing
```

Generated artifacts are normalized under:

```text
PosterGen/eval_runs/<run_id>/methods/<method>/<paper_id>/
  poster.png
  poster.pptx
  content/*.json
  method_meta.json
```

Common methods:

- `eval_aware`: reader/eval-aware PosterGen pipeline.
- `postergen_original`: original PosterGen-style baseline.
- `eval_aware_no_optimizer`, `eval_aware_no_repair`,
  `eval_aware_no_llm_critic`: ablation methods.
- `paper2poster`: external Paper2Poster baseline wrapper.
- `gt_reference`: imported reference poster when a GT poster is available.

## B. Evaluation Pipeline

The one-command benchmark prepares local assets, runs selected methods, evaluates
internal deterministic metrics, offline VLM metrics, Paper2Poster QA/count
metrics, P2P checklist metrics, and aggregation.

Run from `PosterGen/`:

```bash
python -m evaluation.bench.run_all_evals \
  --run_id final_postergen \
  --dataset postergen_enriched \
  --methods eval_aware,postergen_original,paper2poster,eval_aware_no_optimizer,eval_aware_no_repair,eval_aware_no_llm_critic,gt_reference \
  --model_name gpt-4.1-2025-04-14 \
  --qa_model_name gpt-4.1 \
  --checklist_model_name gpt-4.1-2025-04-14 \
  --paper2poster_qa_model_names gpt-4.1 \
  --skip_hf_match \
  --generate_missing_qa \
  --generate_missing_checklist \
  --download_known_gt_posters \
  --paper2poster_metrics qa,word_count,token_count \
  --p2p_mode checklist \
  --eval_workers 8 \
  --api_workers 32 \
  --vlm_workers 8 \
  --paper2poster_workers 8 \
  --p2p_outer_workers 3 \
  --p2p_checklist_workers 10 \
  --limit 10 \
  --skip_existing
```

Important notes:

- `--skip_existing` enables resumable runs. Existing generated posters and
  metric files are skipped unless a stage is forced.
- Offline VLM scores are produced after generation so every method is judged
  under the same conditions.
- Paper2Poster `stats`, upstream `judge`, and `aesthetic_judge` are disabled by
  default because they require local/HuggingFace models or hard-coded GPT-4o
  calls. The recommended Paper2Poster metrics are `qa,word_count,token_count`.
- LLM-generated checklists are diagnostic and should not be described as official
  P2P ground truth.

Primary outputs:

```text
PosterGen/eval_runs/<run_id>/aggregate/
  per_paper.csv
  summary.csv
  pairwise_winrate.csv
  latex_tables.json
  failed_artifacts.json
```

For a metric-centric JSON report:

```bash
python -m evaluation.bench.report \
  eval_runs/final_postergen/aggregate/latex_tables.json \
  eval_runs/final_postergen/aggregate/report.json
```

More detailed benchmark commands are documented in
`PosterGen/evaluation/bench/README.md`.

## Re-running and Ablations

To rerun one method after changing its pipeline, delete only that method folder
and launch the same command with `--skip_existing`:

```bash
rm -rf eval_runs/final_postergen/methods/eval_aware
python -m evaluation.bench.run_all_evals \
  --run_id final_postergen \
  --dataset postergen_enriched \
  --methods eval_aware \
  --model_name gpt-4.1-2025-04-14 \
  --skip_existing
```

To force a VLM re-evaluation without regenerating posters:

```bash
python -m evaluation.bench.run_all_evals \
  --run_id final_postergen \
  --dataset postergen_enriched \
  --methods eval_aware,postergen_original,paper2poster,eval_aware_no_optimizer,eval_aware_no_repair,eval_aware_no_llm_critic,gt_reference \
  --metrics vlm,aggregate \
  --model_name gpt-4.1-2025-04-14 \
  --force_eval vlm \
  --vlm_workers 8 \
  --skip_existing
```

## Monorepo Commit Note

This project is intended to be pushed as one reproducible code package. The
directories `PosterGen/`, `Paper2Poster/`, `P2P/`, and `PaperX/` were originally
separate Git repositories. Before making the final root commit, move or archive
their nested `.git/` directories outside the repository; otherwise the root Git
repository will record them as embedded repositories or submodule-like pointers
instead of committing their code contents.

Suggested final checks from the project root:

```bash
git status --short
git check-ignore -v PosterGen/evaluation/bench/run_all_evals.py
git check-ignore -v PosterGen/eval_runs/final_postergen/aggregate/report.json
git check-ignore -v PosterGen/data/Active_Geospatial_Search_for_Efficient_Tenant_Eviction_Outreach/paper.pdf
git check-ignore -v Paper2Poster/Paper2Poster-data/example/poster.png
git check-ignore -v P2P/eval/temp-v2/example/poster.png
```

Expected behavior:

- Source files under `PosterGen/evaluation/`, `PosterGen/src/`,
  `Paper2Poster/Paper2Poster-eval/`, and `P2P/eval/` are not ignored.
- `PosterGen/data/` is not ignored.
- Generated results under `PosterGen/eval_runs/`, `PosterGen/output/`,
  `Paper2Poster/Paper2Poster-data/`, and `P2P/eval/temp-v2/` are ignored.

If large Paper2Poster assets are required for a release, use Git LFS or a
download script rather than committing `Paper2Poster/assets/` directly.
