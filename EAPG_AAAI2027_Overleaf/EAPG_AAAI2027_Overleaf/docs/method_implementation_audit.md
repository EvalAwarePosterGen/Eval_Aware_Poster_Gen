# Method Implementation Audit

This audit compares the Method section plan against the current GRASP-G implementation. It is a TODO-HOLD planning document and should be confirmed before any additional figure or formula changes are implemented.

## Source Files Inspected

- `eval_aware_poster_gen/generation/core/workflow/pipeline.py`
- `eval_aware_poster_gen/generation/core/workflow/eval_aware_layout.py`
- `eval_aware_poster_gen/generation/core/agents/reader_goal_planner.py`
- `eval_aware_poster_gen/generation/core/agents/curator.py`
- `eval_aware_poster_gen/generation/core/agents/metric_guided_layout_optimizer.py`
- `eval_aware_poster_gen/generation/core/agents/multi_pass_reader_critic.py`
- `eval_aware_poster_gen/generation/core/agents/poster_repair_agent.py`
- `eval_aware_poster_gen/generation/core/agents/eval_aware_balancer_agent.py`
- `configs/styles/eapg_modern_optimizer_r3.yaml`
- `data/generated_posters/eapg_10_eval_optimizer_r3/eval_aware/*/timing_cost_log.json`

## Actual Top-Level Pipeline

The implemented graph is:

1. Parser.
2. ReaderGoalPlanner.
3. Curator.
4. GoalCoverageEvaluator.
5. ColorAgent.
6. StylistAgent.
7. SectionTitleDesigner.
8. Eval-aware layout node.
9. FontAgent.
10. Renderer.
11. Optional post-render VLM critic.

The Method section should not present the pipeline as only reader-goal planning, curation, optimization, and repair. Style, title design, font selection, rendering, and optional post-render critique are part of the actual graph.

## Reader Goal Planning

Current code and prompts still contain internal schema values with duration-like names. These should be treated as implementation-internal legacy fields and should not organize the manuscript. The paper should describe reader goals as ordered identifiers `g1...gm` with:

- `priority`: must, should, nice.
- `answer_type`: problem, method, result, contribution, evidence, limitation, takeaway, or related types.
- `source_evidence`.
- `required_visuals`.
- `coverage_requirements`.

Observed current-profile outputs produce 7 or 8 goals per paper in the inspected 10-paper run. The manuscript should avoid claiming a fixed number such as exactly seven goals; use variable `m`.

## Curator

The Curator consumes reader goals and maps them into 5 to 8 storyboard sections. Important implementation fields include:

- `answers_reader_goals`.
- `goal_coverage_role`.
- `reader_goal_rationale`.
- `why_this_section_matters`.
- `column_assignment`.
- `vertical_priority`.
- `importance_level`.
- `content_type`.
- `expected_content_density`.
- `visual_assets`.
- `spatial_rationale`.

The manuscript should describe Curator output as a goal-aware storyboard, not merely a section list. It should also mention that the current prompt focuses poster sections on problem, method, and results/experiments rather than freely adding conclusion, takeaway, future-work, or impact sections.

## Reader Simulation State

The ReaderSimulationStateAgent runs after an initial layout exists. Therefore, its annotations should be described as layout-aware rather than purely symbolic. The relevant fields are:

- Covered goals.
- Section evidence.
- Bullet evidence.
- Reader question.
- Design role.
- Importance.
- Layout budget and pressure.
- Content units.
- Annotation confidence.

The validator removes invalid identifiers, checks evidence and visual links, enforces a unique top-importance section, and preserves ablation settings.

## Metric-Guided Optimizer

The old draft overstates active candidate actions. The implementation supports several edit families, but the submitted R3 profile disables most speculative edits:

- Disabled in R3: single-section moves, pairwise swaps, visual scaling, dense-text trimming, column balancing, reader-path promotion, visual-coverage synthesis, and low-priority compression.
- Active conservative behavior: candidate generation centered on adding unused visual evidence, proxy ranking, exact layout simulation, hard gates, and trace logging.

The manuscript should describe the optimizer as config-driven. If weights are reported, use the R3 values:

- content fidelity: 0.28.
- goal/PaperQuiz coverage: 0.22.
- layout health: 0.30.
- readability: 0.03.
- aesthetic proxy: 0.17.

The R3 minimum improvement threshold is 0.002. The old value 0.0005 should not be reported for the current profile.

## Reader Critic and Repair

The critic uses four personas:

- Domain expert, 0.3.
- Cross-field researcher, 0.3.
- Student, 0.2.
- Conference reviewer, 0.2.

The manuscript should avoid duration-based recovery labels. Use:

- Entry recognition.
- Narrative reconstruction.
- Evidence verification.

Repair is not a direct application of critic text. The actual sequence is:

1. MultiPassReaderCritic produces semantic findings and repair intents.
2. PosterRepairAgent converts findings into proposals.
3. EvalAwareBalancerAgent tests proposals on copied storyboards.
4. Layout simulation and hard gates accept, reject, rescue, or rollback changes.

This coupling is central and should be narrated as critic-guided but layout-safe repair.

## Dataset and Efficiency Corrections

The local manifest and available result files support a 30-paper benchmark, not 40 papers. Unless additional data are supplied, the manuscript should report 30 papers.

Current timing and cost were remeasured from 10 available current-profile logs:

- Average wall-clock time: 422.754 seconds, or 7.05 minutes.
- Range: 5.81 to 10.05 minutes.
- Average API calls: 17.0.
- Average token usage: 193,875.

These values should be described as available current-profile timing logs rather than full 30-paper timing, because the corresponding generated folder for all 30 papers was not present locally.

## Formula and Narrative Cleanup

Recommended cleanup:

- Keep the abstract state and acceptance equation only as a compact abstraction.
- Avoid formulas that imply inactive candidate families are used in the reported run.
- Replace "reading stage" language with ordered goals, priorities, answer types, and recovery tasks.
- Avoid any duration-based labels in the pipeline, figures, or captions.
- Keep metric formulas only where they match `eval_metrics.py` and the active R3 configuration.
