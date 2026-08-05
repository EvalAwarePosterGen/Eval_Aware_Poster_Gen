# TODO-HOLD Design Plan

This document records the design plan for all TODO-HOLD items in `EvalAwarePosterGen.tex`. These items should not be implemented in the manuscript or figures until confirmed.

## 1. Cross-Pipeline Comparison Figure

Source references:
- `figures/comparision_draft.png`
- `figures/comparision_example_postergen.png`

Purpose:
Show how GRASP-G differs from producer-centered poster-generation pipelines. The figure should make clear that prior systems mainly organize source materials and intermediate artifacts for agent collaboration and layout production, while GRASP-G introduces explicit reader goals and carries them through curation, layout simulation, critique, and repair.

Proposed structure:
- Left column: input paper, figures, tables, and metadata.
- Middle upper track: producer-centered pipeline, with parser, curator, layout/style agents, renderer, and optional feedback.
- Middle lower track: GRASP-G pipeline, with reader goals, goal-aware storyboard, reader-state annotations, metric-guided optimizer, multi-persona reader critic, repair balancer, and renderer.
- Right column: output poster plus evaluation lens.

Visual message:
- Prior pipelines optimize "paper to plausible canvas".
- GRASP-G optimizes "paper to reader-recoverable poster".
- Use reader-goal tokens such as `g1`, `g2`, and `g3` as the persistent signal, not duration-based tiers.

Required callouts:
- Explicit reader-goal modeling.
- Goal-to-section traceability.
- Layout-in-the-loop validation.
- Critic feedback converted into safe repair proposals.
- Unified evaluation with image-only and artifact-compatible metrics.

## 2. Actual Pipeline Figure

Source references:
- `figures/pipeline_draft.png`
- `figures/pipeline_example_postergen.png`

The figure must follow the implementation rather than the old manuscript draft. The top-level LangGraph pipeline is:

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

The eval-aware layout node should be expanded as an inset:

1. Initial LayoutAgent call.
2. ReaderSimulationStateAgent.
3. MetricGuidedLayoutOptimizer.
4. Final LayoutAgent call.
5. Metric evaluation.
6. MultiPassReaderCritic.
7. PosterRepairAgent proposal generation.
8. EvalAwareBalancerAgent validation, rescue, acceptance, rejection, or rollback.
9. Final layout state for rendering.

Important constraints:
- Do not use duration labels for reader levels.
- Show goals as ordered identifiers `g1...gm`.
- Show the optimizer as conservative and config-driven.
- Mark optional or disabled edit families visually as configurable, not as active R3 behavior.

## 3. Reader Goal Planning and Curator Figure

Purpose:
Explain how reader-goal planning creates a goal hierarchy and how the Curator organizes sections around it.

Proposed visual layout:
- Left: paper evidence blocks such as problem, method, results, figures, tables, and limitations.
- Center: reader-goal pyramid.
- Right: goal-aware storyboard sections.

Goal pyramid:
- Top: must-priority goals, usually central contribution and key evidence.
- Middle: should-priority goals, usually method mechanism, result interpretation, and comparison.
- Bottom: nice-priority goals, usually context, limitations, or auxiliary details.

Goal representation:
- Use `g1...gm` labels.
- Attach `priority`, `answer_type`, `source_evidence`, and `required_visuals`.
- Avoid any duration-based vocabulary.

Curator mapping:
- Draw arrows from goals to sections.
- Show section fields: `answers_reader_goals`, `goal_coverage_role`, `reader_goal_rationale`, and `why_this_section_matters`.
- Highlight that sections are not linked to goals merely by topical similarity.

## 4. Persona Critic and Repair Figure

Purpose:
Show that reader critique and repair are coupled but separated by safety validation.

Proposed flow:
- Rendered poster and structured artifacts enter the Multi-Persona Reader Critic.
- Four personas evaluate the poster:
  - Domain expert, weight 0.3.
  - Cross-field researcher, weight 0.3.
  - Student, weight 0.2.
  - Conference reviewer, weight 0.2.
- Personas evaluate entry recognition, narrative reconstruction, and evidence verification.
- Critic outputs strengths, failures, QA answerability, and semantic repair intents.
- PosterRepairAgent converts intents into proposals.
- EvalAwareBalancerAgent applies each proposal on a copied storyboard, simulates layout, and accepts or rejects it using hard gates.
- Optional rescue and rollback are shown as safety branches.

Required message:
The critic decides what readers cannot recover; the repair subsystem decides which proposed changes are layout-feasible and safe.

## 5. Key-Metric Bar Chart

Source reference:
- `figures/bar_comparison_example_postergen.png`

Recommended chart:
A grouped horizontal bar chart with methods as colors and metrics as rows.

Recommended metrics:
- `qa_answerability`
- `checklist_fulfillment`
- `scan_understanding`
- `readability`
- `layout_balance`
- `aesthetic_coherence`

Values:
- Ours: 0.9590, 0.9840, 0.9500, 0.9640, 0.9580, 0.9540.
- PosterGen: 0.9129, 0.9274, 0.9022, 0.9500, 0.9463, 0.9326.
- Paper2Poster: 0.8929, 0.9072, 0.7903, 0.8463, 0.8517, 0.8180.
- Human GT: 1.0000, 0.9486, 0.9500, 0.9614, 0.9543, 0.9514.

Optional inset:
Use a smaller diagnostic inset for `layout_health` and `section_visual_grounding`, where compatible artifact traces exist only for Ours and PosterGen.

Design constraints:
- Do not aggregate metrics into a single weighted score.
- Preserve the distinction between image-only metrics and artifact-compatible diagnostics.
- Label bold or highlighted bars as best automatic system rather than best overall when Human GT is included.
