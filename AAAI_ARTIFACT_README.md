# GRASP-G Anonymous Code Artifact

This archive contains the anonymized implementation used for the GRASP-G
scientific-poster generation and evaluation experiments. It includes the full
method, generation ablations, three-track evaluation, tests, and the baseline
source snapshots required by the adapters.

The archive intentionally excludes paper PDFs, generated posters, evaluation
assets, API credentials, logs, and numerical result files. Reviewers can use
their own papers with the data contract below. No network repository is needed
to inspect the implementation.

## Contents

```text
eval_aware_poster_gen/  Core generation and evaluation package
configs/                Generation, evaluation, style, and ablation configs
scripts/                Environment, generation, and baseline runners
tests/                  Unit and regression tests
docs/                   Architecture and data-contract notes
external/               Vendored PosterGen, Paper2Poster, and P2P snapshots
```

`PROJECT_README.md` contains the general command-line reference.
`THIRD_PARTY_NOTICES.md` identifies vendored comparison code.

## Environment

Python 3.11 is recommended. Poster rendering requires LibreOffice. Poppler and
Tesseract are optional utilities; a CUDA GPU is recommended for PDF parsing.

```bash
conda create -n graspg python=3.11
conda activate graspg
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
python -m pip install -e .
```

The PDF parser downloads its model artifacts on first use. In an offline
environment, pre-populate the corresponding Hugging Face cache before setting
`HF_HUB_OFFLINE=1`.

Create a local API configuration. Never commit the resulting `.env` file.

```bash
cp .env.example .env
```

```env
OPENAI_API_KEY=your_key
OPENAI_BASE_URL=
```

The reported generation configuration uses `gpt-4.1-2025-04-14` for text and
vision calls. Evaluation configs retain `gpt-4.1` where required for legacy
compatibility.

## Input Data Contract

Place input papers under `data/uploaded_dataset/`. The data itself is not part
of this anonymous archive.

```text
data/uploaded_dataset/
  manifest.json
  0001/
    paper.pdf
    logo.png       # optional conference/journal logo
    aff.png        # optional institution logo
  ...
```

Minimal manifest shape:

```json
{
  "dataset_id": "anonymous_poster_dataset",
  "papers": [
    {
      "paper_id": "0001",
      "paper_path": "0001/paper.pdf",
      "logo_path": "0001/logo.png",
      "aff_logo_path": "0001/aff.png"
    }
  ]
}
```

Logo fields may be omitted when unavailable. Missing content visuals are not
penalized by the trace-aware grounding metric unless a section explicitly
requires a visual.

## Full Method

Generate all papers listed in the manifest:

```bash
python -u -m eval_aware_poster_gen.cli.main generate \
  --config configs/generation/uploaded30_parallel_reader_tasks.yaml \
  --skip_existing
```

Outputs are written to:

```text
data/generated_posters/uploaded30_parallel_reader_tasks/eval_aware/<paper_id>/
```

Each successful sample includes a rendered poster, editable presentation, and
JSON traces for planning, reader-state annotation, optimization, critique, and
repair.

## Ablations

The matched ablations freeze Full-method reader goals wherever the planner is
not itself removed. Complete the Full run before starting those ablations.

```bash
scripts/run_parallel_reader_tasks_30.sh \
  --mode ablations \
  --suite all \
  --group-workers 1
```

Core-component ablations:

| ID | Variant | Config |
|---|---|---|
| A1 | without ReaderGoalPlanner | `ablation30_parallel_no_reader_goal_planner.yaml` |
| A2 | without ReaderSimulationStateAgent | `ablation30_parallel_no_reader_state.yaml` |
| A3 | without Metric Optimizer | `ablation30_parallel_no_optimizer.yaml` |
| A4 | without Reader Critic | `ablation30_parallel_no_reader_critic.yaml` |
| A5 | without Repair Stack | `ablation30_parallel_no_repair_stack.yaml` |

Reader-facet ablations:

| ID | Variant | Config |
|---|---|---|
| B1 | without 5-second visual entry | `ablation30_parallel_no_skim_5s.yaml` |
| B2 | without 30-second understanding | `ablation30_parallel_no_understand_30s.yaml` |
| B3 | without deep-read evidence verification | `ablation30_parallel_no_deep_read.yaml` |

A4 is shared by both ablation tables. On multi-GPU systems, use, for example,
`--group-workers 4 --gpus 0,1,2,3`. Existing successful samples are skipped by
default.

## Shared Evaluation Assets

Generate one frozen QA/checklist asset set and reuse it for every method:

```bash
python -u -m eval_aware_poster_gen.cli.main make-eval-data \
  --config configs/eval_data/uploaded30_shared_eval_30.yaml
```

The assets are written to
`data/eval_assets/uploaded30_shared_eval_30_v1/`. External methods must use the
same directory rather than generating method-specific questions.

## Three-Track Evaluation

Evaluate Full GRASP-G with all tracks:

```bash
python -u -m eval_aware_poster_gen.cli.main evaluate \
  --config configs/evaluation/three_track_default.yaml \
  --posters_dir data/generated_posters/uploaded30_parallel_reader_tasks/eval_aware \
  --eval_assets_dir data/eval_assets/uploaded30_shared_eval_30_v1 \
  --output_dir data/eval_results/graspg_three_track \
  --workers 8
```

The tracks are:

1. `official.image_only`: poster image plus shared QA/checklist assets; suitable
   for black-box external systems.
2. `legacy.original_metrics`: conventional layout, readability, QA, checklist,
   and trace-compatible section-visual grounding metrics.
3. `diagnostic.ours_only`: reader-goal, critic, optimizer, and repair traces;
   used only for mechanism analysis and ablations.

For an external method, use `configs/evaluation/official_image_only.yaml` and
override `--posters_dir`, `--eval_assets_dir`, and `--output_dir`. Do not apply
the ours-only diagnostic track to external systems.

## Baselines

- `external/PosterGen`: source snapshot used for PosterGen generation.
- `external/Paper2Poster`: source snapshot used by the optional adapter.
- `external/P2P`: checklist evaluator and its bundled model asset.

The baseline sources are kept separate from the GRASP-G package. See
`THIRD_PARTY_NOTICES.md` before reuse.

## Tests

```bash
python -m compileall -q eval_aware_poster_gen
python -m pytest -q
python -m eval_aware_poster_gen.cli.main --help
```

Generation and VLM evaluation are API-dependent and therefore are not invoked
by the offline test suite.

## Integrity

`SHA256SUMS` lists every file inside the archive except itself.
`ARTIFACT_CONTENTS.txt` is the complete sorted file inventory. The companion
`.zip.sha256` file next to the archive verifies the uploaded ZIP itself.
