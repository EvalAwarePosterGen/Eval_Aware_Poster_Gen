# Benchmark Evaluation Pipeline

This directory wires PosterGen outputs into reusable Paper2Poster and P2P/P2PEval
evaluation code.

## Layout

All runs are stored under:

```text
PosterGen/eval_runs/<run_id>/
  datasets/
    paper2poster/<paper_id>/paper.pdf poster.png o3_qa.json ...
    p2peval/<paper_id>/paper.pdf poster.png checklist.yaml ...
    postergen_enriched/<paper_id>/paper.pdf poster.png o3_qa.json checklist.yaml ...
  raw_outputs/<method>/<paper_id>/...
  methods/<method>/<paper_id>/poster.png poster.pptx content/ method_meta.json
  results/
    paper2poster/<method>/<paper_id>/*.json
    p2p/<method>/<paper_id>/p2p_result.json
  aggregate/per_paper.csv summary.csv pairwise_winrate.csv latex_tables.json
  aggregate/failed_artifacts.json
```

## Smoke Workflow

Run from `PosterGen/`.

## PosterGen Local 10-Paper Benchmark

Use this first when external benchmark records do not provide `logo.png` and
`aff.png`. It uses the ten local folders under `PosterGen/data/`, each of which
contains `paper.pdf`, `logo.png`, and `aff.png`.

```bash
python -m evaluation.bench.run_generation \
  --run_id postergen10 \
  --dataset postergen_local \
  --methods eval_aware,postergen_original \
  --limit 10 \
  --skip_existing

python -m evaluation.bench.run_internal_eval \
  --run_id postergen10 \
  --methods eval_aware,postergen_original

python -m evaluation.bench.aggregate_results \
  --run_id postergen10 \
  --baseline postergen_original \
  --win_metrics internal.overall_score,internal.metrics.layout.layout_health,internal.metrics.design.readability_proxy,internal.vlm.visual_hierarchy_norm,internal.vlm.readability_norm
```

For ablations:

```bash
python -m evaluation.bench.run_generation \
  --run_id postergen10_ablation \
  --dataset postergen_local \
  --methods eval_aware,eval_aware_old_repair,postergen_original,eval_aware_no_optimizer,eval_aware_no_repair,eval_aware_no_llm_critic \
  --limit 10 \
  --skip_existing

python -m evaluation.bench.run_internal_eval --run_id postergen10_ablation
python -m evaluation.bench.aggregate_results --run_id postergen10_ablation
```

`eval_aware` and `eval_aware_layout_safe_repair` are aliases for the default
layout-safe repair compiler. `eval_aware_old_repair` keeps the previous direct
repair behavior for ablation.

Paper2Poster and P2P metrics are unavailable for `postergen_local` because there
are no reference posters, QA files, or checklists. This run still gives internal
deterministic metrics, rendered VLM scores, runtime, token usage, and pairwise
win rates against the selected baseline. Failed or incomplete artifacts are
excluded from metric means and reported in `aggregate/failed_artifacts.json`;
`summary.csv` includes `n_valid` and `n_failed`.

## Path-Based Single-Method Scoring

Use this when each method was generated in a separate run, or when importing a
folder from an external baseline. The method directory must contain
`<paper_id>/poster.png`; if `content/story_board.json` and layout JSON files are
available, deterministic internal metrics are written back to
`<paper_id>/content/metric_scores.json`.

```bash
python -m evaluation.bench.score_method_dir \
  --method_dir eval_runs/postergen10/methods/eval_aware \
  --method eval_aware \
  --metrics internal \
  --skip_existing
```

For Paper2Poster or P2P/P2PEval, pass the downloaded dataset directory:

```bash
python -m evaluation.bench.score_method_dir \
  --method_dir eval_runs/p2p100_eval_aware/methods/eval_aware \
  --method eval_aware \
  --dataset_dir eval_runs/p2p100_eval_aware/datasets/paper2poster \
  --metrics internal,paper2poster \
  --paper2poster_metrics qa,word_count,token_count
```

Paper2Poster upstream `judge` and `aesthetic_judge` are hard-coded to GPT-4o,
so they are disabled by default in this benchmark wrapper. Paper2Poster `stats`
is also disabled by default because it computes PPL with local/HuggingFace
models such as Llama/Qwen. Use `--allow_official_4o_judge` or
`--allow_local_model_metrics` only when intentionally reproducing those
upstream metrics.

Path-based Paper2Poster/P2P results are stored under
`<method_dir>/_results/`, so they can be aggregated without merging generation
runs.

## Path-Based Aggregation and Pairwise Comparison

Single-method aggregation:

```bash
python -m evaluation.bench.aggregate_results \
  --method_dirs eval_aware=eval_runs/postergen10/methods/eval_aware \
  --dataset postergen_local \
  --output_dir eval_runs/postergen10_path_eval/aggregate \
  --win_metrics none
```

Cross-run or cross-folder aggregation:

```bash
python -m evaluation.bench.aggregate_results \
  --method_dirs eval_aware=eval_runs/run_eval/methods/eval_aware,postergen_original=eval_runs/run_base/methods/postergen_original \
  --dataset postergen_local \
  --baseline postergen_original \
  --output_dir eval_runs/cross_run_compare/aggregate \
  --win_metrics internal.metrics.layout.layout_health,internal.vlm.visual_hierarchy_norm,internal.vlm.readability_norm
```

For paired deltas and missing-paper accounting, use the dedicated comparator:

```bash
python -m evaluation.bench.compare_method_dirs \
  --baseline_dir eval_runs/run_base/methods/postergen_original \
  --candidate_dir eval_runs/run_eval/methods/eval_aware \
  --baseline_name postergen_original \
  --candidate_name eval_aware \
  --dataset postergen_local \
  --metrics internal.metrics.layout.layout_health,internal.metrics.layout.overflow_count,internal.vlm.visual_hierarchy_norm,internal.vlm.readability_norm \
  --lower_is_better internal.metrics.layout.overflow_count \
  --output_dir eval_runs/cross_run_compare/paired
```

Report absolute metrics and paired metrics separately. Eval-aware-only proxy
metrics such as source traceability, reader-question coverage, and key visual
visibility should be labeled as diagnostic rather than fair headline gains when
the baseline does not emit the required fields.

## Enriching PosterGen Local Papers

Use this when the local `PosterGen/data` papers should be evaluated with
PaperQuiz-style QA or diagnostic P2P checklist metrics. The script copies local
papers/logos into `datasets/postergen_enriched`, can optionally match
Paper2Poster/P2PEval records, can download known conference GT poster pages,
and can generate missing QA/checklists with a model.

```bash
python -m evaluation.bench.prepare_postergen_benchmark_assets \
  --run_id postergen10_enriched \
  --source_data_dir data \
  --skip_hf_match \
  --download_known_gt_posters \
  --generate_missing_qa \
  --qa_model_name gpt-4.1 \
  --generate_missing_checklist \
  --checklist_model_name gpt-4.1-2025-04-14
```

Generated checklists are marked as `llm_generated_diagnostic` in
`manifest.json` and should not be reported as official P2P ground truth.
Known GT pages that cannot be resolved to a direct image/PDF are only used as
`webpage_screenshot` references when `--gt_screenshot_pages` is explicitly set.

## One-Command Final Evaluation

Run this from `PosterGen/`. From the project root, use the wrapper
`python run_postergen_eval.py ...`; from `Paper2Poster/`, `python -m
evaluation.bench.run_all_evals` cannot resolve the `evaluation` package.

`run_all_evals` orchestrates generation, deterministic metrics, offline VLM
judging, Paper2Poster/P2P metrics, and aggregation. The default model is
`gpt-4.1-2025-04-14`; Paper2Poster receives the compatible upstream alias
`gpt-4.1` while `method_meta.json` records both names.

```bash
python -m evaluation.bench.run_all_evals \
  --run_id final_postergen10 \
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
  --refresh_assets \
  --paper2poster_metrics qa,word_count,token_count \
  --p2p_mode checklist \
  --eval_workers 8 \
  --api_workers 32 \
  --vlm_workers 8 \
  --paper2poster_workers 8 \
  --p2p_outer_workers 3 \
  --p2p_checklist_workers 10 \
  --win_metrics internal.metrics.layout.layout_health,internal.vlm.visual_hierarchy_norm,internal.vlm.readability_norm,paper2poster.qa.avg_understanding_accuracy,p2p.common_score,p2p.specific_score \
  --limit 10 \
  --skip_existing
```

Add `--refresh_assets` when regenerating the enriched dataset assets, for
example after changing the QA/checklist model. `gt_reference` imports available
reference poster images as a method for VLM, PaperQuiz-style QA, and P2P
checklist evaluation. It is skipped by deterministic internal layout eval
because reference PNGs do not have PosterGen storyboard/layout JSON files.

For incremental reruns, delete only the method folder that should be regenerated
and reuse the same command with `--skip_existing`. Existing method outputs and
metric results are skipped unless the relevant stage is named in `--force_eval`,
for example `--force_eval vlm,paper2poster`.

Benchmark generation disables in-pipeline post-render VLM by default and runs
`run_vlm_eval` after all methods are generated, so visual judge scores are
assigned under the same conditions for PosterGen, Paper2Poster, and ablations.

By default, Paper2Poster eval runs only API-light/asset-light metrics:
`qa,word_count,token_count`. Upstream `judge/aesthetic_judge` require GPT-4o,
upstream `stats` requires local/HuggingFace PPL models, and upstream
`figure_count` can load docling/transformers/CUDA paths, so the wrapper skips
them unless the corresponding allow flag is passed.

Paper2Poster baseline and Paper2Poster official metrics run a dependency
preflight before execution. If imports such as `docling_parse.pdf_parsers
pdf_parser_v2` fail, the Paper2Poster method and Paper2Poster metrics are
skipped and recorded in `run_all_evals_status.jsonl`, while PosterGen methods
continue. Use this diagnostic in the active environment:

```bash
python -c "from docling_parse.pdf_parsers import pdf_parser_v2; print('ok')"
```

If it fails, run the smoke without Paper2Poster until the external environment is
fixed:

```bash
python -m evaluation.bench.run_all_evals \
  --run_id final_postergen_smoke \
  --dataset postergen_enriched \
  --methods eval_aware,postergen_original \
  --limit 1 \
  --skip_hf_match \
  --skip_existing \
  --metrics generation,internal,vlm,aggregate
```

Run PosterGen and Paper2Poster baselines on the enriched dataset:

```bash
python -m evaluation.bench.run_generation \
  --run_id postergen10_enriched \
  --dataset postergen_enriched \
  --methods eval_aware,postergen_original \
  --limit 10 \
  --skip_existing

python -m evaluation.bench.run_paper2poster_generation \
  --run_id postergen10_enriched \
  --dataset postergen_enriched \
  --model_name_t gpt-4.1-2025-04-14 \
  --model_name_v gpt-4.1-2025-04-14 \
  --limit 10 \
  --skip_existing
```

Then evaluate:

```bash
python -m evaluation.bench.run_internal_eval --run_id postergen10_enriched

python -m evaluation.bench.run_vlm_eval \
  --run_id postergen10_enriched \
  --methods eval_aware,postergen_original,paper2poster_gpt-4.1_gpt-4.1 \
  --vision_model gpt-4.1-2025-04-14 \
  --skip_existing

python -m evaluation.bench.run_paper2poster_eval \
  --run_id postergen10_enriched \
  --dataset postergen_enriched \
  --metrics qa,word_count,token_count

python -m evaluation.bench.run_p2p_eval \
  --run_id postergen10_enriched \
  --dataset postergen_enriched \
  --mode checklist

python -m evaluation.bench.aggregate_results \
  --run_id postergen10_enriched \
  --baseline postergen_original
```

`run_internal_eval` is deterministic and does not call any API. VLM scores are
created offline with `run_vlm_eval` in benchmark runs; direct PosterGen CLI runs
can still keep generation-time VLM unless `--disable_post_render_vlm` is passed.

```bash
python -m evaluation.bench.download_paper2poster --run_id smoke --limit 2

python -m evaluation.bench.run_generation \
  --run_id smoke \
  --dataset paper2poster \
  --methods eval_aware,postergen_original \
  --limit 2 \
  --skip_existing

python -m evaluation.bench.run_paper2poster_eval \
  --run_id smoke \
  --dataset paper2poster \
  --methods eval_aware,postergen_original \
  --metrics qa,word_count,token_count \
  --limit 2

python -m evaluation.bench.aggregate_results --run_id smoke
```

## Main Paper2Poster Benchmark

```bash
python -m evaluation.bench.download_paper2poster --run_id p2p100

python -m evaluation.bench.run_generation \
  --run_id p2p100 \
  --dataset paper2poster \
  --methods eval_aware,postergen_original,eval_aware_no_optimizer,eval_aware_no_repair,eval_aware_no_llm_critic \
  --skip_existing

python -m evaluation.bench.run_paper2poster_eval \
  --run_id p2p100 \
  --dataset paper2poster \
  --methods eval_aware,postergen_original,eval_aware_no_optimizer,eval_aware_no_repair,eval_aware_no_llm_critic \
  --metrics qa,word_count,token_count

python -m evaluation.bench.aggregate_results --run_id p2p100
```

## P2P/P2PEval

`ASC8384/P2PEval` schema may change. The downloader snapshots the dataset and
only enables full P2P eval for records containing `paper.pdf`, `poster.png`, and
`checklist.yaml`.

```bash
python -m evaluation.bench.download_p2peval --run_id p2peval --include_local_samples

python -m evaluation.bench.run_generation \
  --run_id p2peval \
  --dataset p2peval \
  --methods eval_aware,postergen_original \
  --skip_existing

python -m evaluation.bench.run_p2p_eval \
  --run_id p2peval \
  --dataset p2peval \
  --methods eval_aware,postergen_original \
  --mode checklist

python -m evaluation.bench.aggregate_results --run_id p2peval
```

Use `--mode full` for P2P `evalv2` when the environment has the required
ROUGE/BERT/XGBoost/VLM dependencies and API keys.

## Importing External Baselines

```bash
python -m evaluation.bench.normalize_artifacts \
  --run_id p2p100 \
  --dataset paper2poster \
  --method external_import_paperx \
  --paper_id <paper_id> \
  --source_output <output_dir>
```

If the baseline only provides an image, pass `--poster_png <path>`.

## PosterGen CLI Additions

`src.workflow.pipeline` now supports:

- `--output_dir` or `--output_suffix`
- `--method_name`, `--dataset_name`, `--paper_id`
- `--disable_metric_optimizer`
- `--disable_repair`
- `--disable_llm_reader_critic`
- `--disable_reader_critic`
- `--disable_post_render_vlm`

Each run writes `method_meta.json`, which the benchmark aggregator uses.
