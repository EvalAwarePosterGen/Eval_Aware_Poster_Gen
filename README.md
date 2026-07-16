# EvalAwarePosterGen

EvalAwarePosterGen is a standalone toolkit for scientific poster generation and evaluation. The repository exposes three independent workflows:

1. **Generate posters** with the EvalAwarePosterGen pipeline.
2. **Build evaluation assets** such as QA files, checklist files, and optional reference posters.
3. **Evaluate poster folders** against a fixed evaluation-asset folder.

External repositories under `external/` are optional adapters or related-work code. Removing `external/` must not break the core package import, poster generation, evaluation-asset generation, or built-in evaluation.

## Repository Layout

```text
eval_aware_poster_gen/        Core Python package
  generation/                 Poster generation pipeline
  eval_data/                  QA/checklist/reference asset builders
  evaluation/                 Internal, VLM, QA, checklist, aggregation, import tools
  adapters/                   Optional external adapters, lazy-loaded
  cli/                        eapg command line entry
  prompts/                    EvalAware prompt templates

external/                     Optional external repositories and baselines
configs/                      Default YAML configs for the three workflows
data/
  datasets/<dataset_id>/001/  Numbered input papers
  eval_assets/<asset_id>/001/ Reusable QA/checklist/reference assets
  generated_posters/<run>/<method>/001/
  eval_results/<eval_id>/
docs/                         Maintainer-oriented notes
```

## Installation

Python 3.11 is recommended.

```bash
conda create -n poster python=3.11
conda activate poster
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
pip install -e .
```

System dependencies:

- LibreOffice is required for PPTX-to-PNG rendering.
- Tesseract is only needed for optional OCR/count workflows.
- Poppler is optional, but useful for PDF/image conversion utilities used by some external adapters.
- OpenAI-compatible API access is required for generation, VLM judging, QA, and checklist generation/evaluation.

Install examples:

```bash
# Ubuntu / Debian / WSL
sudo apt-get update
sudo apt-get install -y libreoffice tesseract-ocr poppler-utils

# macOS with Homebrew
brew install --cask libreoffice
brew install tesseract poppler
```

On Windows, install one of the following ways:

```powershell
# Winget
winget install --id TheDocumentFoundation.LibreOffice -e
winget install --id UB-Mannheim.TesseractOCR -e

# Optional: if Chocolatey is available
choco install libreoffice-fresh tesseract poppler -y
```

After installation, make sure the commands are visible in your shell:

```bash
libreoffice --version  # or: soffice --version
tesseract --version
pdftoppm -h            # optional Poppler check
```

## API Keys

Both project-local `.env` files and shell environment variables work. The recommended path is:

```bash
cp .env.example .env
```

Then edit:

```env
OPENAI_API_KEY=your_api_key
OPENAI_BASE_URL=
```

`eapg` loads the root `.env` and `eval_aware_poster_gen/.env` if present. Subprocesses launched by `eapg` inherit the loaded environment.

## Data Contract

Input datasets use sequential IDs:

```text
data/datasets/eapg_local_10/
  manifest.json
  001/
    paper.pdf
    meta.json
    logo.png        # optional
    aff.png         # optional
```

Generated posters:

```text
data/generated_posters/<run_id>/<method>/001/
  poster.png
  poster.pptx
  method_meta.json
  content/*.json
```

Evaluation assets:

```text
data/eval_assets/<asset_id>/001/
  paper.pdf
  meta.json
  qa.json
  checklist.yaml
  reference_poster.png   # optional
```

Evaluation takes two independent inputs:

```bash
--posters_dir data/generated_posters/<run>/<method>
--eval_assets_dir data/eval_assets/<asset_id>
```

The evaluator aligns by `paper_id` such as `001`, `002`, etc. Missing samples are recorded as missing, not filled with zero.

## 1. Generate Posters

Edit `configs/generation/default.yaml`, then run:

```bash
eapg generate --config configs/generation/default.yaml --skip_existing
```

Dry run:

```bash
eapg generate --config configs/generation/default.yaml --dry_run
```

Supported built-in methods:

- `eval_aware`
- `eval_aware_no_optimizer`
- `eval_aware_no_repair`
- `eval_aware_no_llm_critic`

The default generation config uses `configs/styles/eapg_modern.yaml`, a visual
identity profile that changes typography, section-title chrome, and lightweight
poster framing without changing the EvalAware reader/optimizer/repair logic. To
reproduce the classic PosterGen-like look for style ablations, set:

```yaml
poster_config: configs/styles/classic.yaml
```

If `paper_ids` is omitted or set to `null`, every paper in the dataset manifest is processed. Use `--paper_ids 001,003` to run a subset.

## 2. Build Evaluation Assets

Edit `configs/eval_data/default.yaml`, then run:

```bash
eapg make-eval-data --config configs/eval_data/default.yaml
```

This can generate PaperQuiz-style QA and P2P-style checklist files with the configured model. Generated checklists are diagnostic unless you replace them with official ground truth.

## 3. Evaluate One Method

Edit `configs/evaluation/default.yaml`, or override paths on the command line:

```bash
eapg evaluate \
  --config configs/evaluation/default.yaml \
  --posters_dir data/generated_posters/smoke/eval_aware \
  --eval_assets_dir data/eval_assets/eapg_local_10_v1 \
  --output_dir data/eval_results/smoke_eval_aware \
  --skip_existing
```

The built-in evaluator supports:

- deterministic internal layout/content/readability proxies,
- offline VLM visual judge,
- PaperQuiz-style QA judge,
- checklist common/specific score.

CLIP and local-LM PPL are disabled by default because they require additional local model assets and are not part of the recommended final metric set.

## Import External Results

If another method already produced `poster.png` files, import them into the common layout:

```bash
eapg import-posters --config configs/evaluation/import_posters.yaml
```

Then evaluate the imported directory with `eapg evaluate` using the same `eval_assets_dir`.

## Optional Paper2Poster Baseline

The Paper2Poster adapter is optional:

```bash
eapg external generate --config configs/external/paper2poster.yaml --skip_existing
```

The adapter runs a preflight check for its lightweight runtime assets. If `external/Paper2Poster` is missing, only this external command fails; core EvalAwarePosterGen commands still work.

## Reports

Reshape `latex_tables.json` into metric-by-method JSON:

```bash
eapg report data/eval_results/smoke_eval_aware/latex_tables.json data/eval_results/smoke_eval_aware/report.json
```

## Maintainer Docs

- `docs/architecture_zh.md`
- `docs/data_contracts_zh.md`
- `docs/external_adapters_zh.md`
