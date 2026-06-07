# Eval-Aware Poster Agent

This extension implements the research direction:

**Metric-Driven Reader-Simulation Agent for Scientific Poster Generation**

It is enabled by default in `src.workflow.pipeline`.

## Run

```bash
python -m src.workflow.pipeline \
  --poster_width 54 --poster_height 36 \
  --paper_path ./data/Your_Paper_Name/paper.pdf \
  --text_model gpt-4.1-2025-04-14 \
  --vision_model gpt-4.1-2025-04-14 \
  --logo ./data/Your_Paper_Name/logo.png \
  --aff_logo ./data/Your_Paper_Name/aff.png
```

Use the original PosterGen balancer for ablation:

```bash
python -m src.workflow.pipeline ... --disable_eval_aware
```

## New Mechanism

- `ReaderSimulationStateAgent`: enriches each poster section with `source_evidence`, `bullet_evidence`, `reader_question`, `visual_role`, `importance_score`, `layout_budget`, and `design_role`.
- `MetricGuidedLayoutOptimizer`: searches candidate storyboard edits and keeps only edits that improve the combined score.
- `MultiPassReaderCritic`: simulates `skim_5s`, `understand_30s`, and `deep_read` passes, then emits repair suggestions.
- `PosterRepairAgent`: emits reader-critic repair proposals without directly changing layout.
- `EvalAwareBalancerAgent`: compiles repair proposals into layout-safe edits using final-layout simulation and rollback.
- `PostRenderVLMCritic`: if a PNG preview exists, runs a final vision-model judge for visual hierarchy and readability.

## New Outputs

All files are saved under `output/<paper_name>/content/`:

- `reader_simulation_state.json`
- `source_evidence_graph.json`
- `reader_augmented_story_board.json`
- `metric_scores.json`
- `metric_optimizer_trace.json`
- `reader_critic_report.json`
- `repair_actions.json`
- `repair_proposals.json`
- `repaired_story_board.json`
- `layout_safe_repair_report.json`
- `eval_aware_summary.json`
- `post_render_vlm_report.json`

## Suggested Ablations

- Default eval-aware pipeline vs `--disable_eval_aware`.
- `--disable_llm_reader_critic` to keep deterministic reader simulation but remove the LLM critic call.
- `--disable_metric_optimizer` to remove metric-guided candidate search.
- `--disable_repair` to remove reader-critic repair.
- `--use_old_repair` to run the previous direct repair agent for ablation.
- `--disable_reader_critic` to remove the reader critic entirely.
- Set `eval_aware.post_render_vlm.enabled: False` to remove rendered-image VLM judging.

## Benchmark Pipeline

The benchmark scripts live in `evaluation/bench/` and normalize all outputs under
`eval_runs/<run_id>/`.

Paper2Poster smoke run:

```bash
python -m evaluation.bench.download_paper2poster --run_id smoke --limit 2
python -m evaluation.bench.run_generation --run_id smoke --dataset paper2poster --limit 2 --skip_existing
python -m evaluation.bench.run_paper2poster_eval --run_id smoke --metrics qa,judge --limit 2
python -m evaluation.bench.aggregate_results --run_id smoke
```

See `evaluation/bench/README.md` for Paper2Poster full runs, P2PEval, external
baseline import, and aggregation outputs.
