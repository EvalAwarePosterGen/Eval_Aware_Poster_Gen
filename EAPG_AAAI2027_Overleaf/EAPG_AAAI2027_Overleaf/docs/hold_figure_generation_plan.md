# Hold Figure Generation Plan

This document records the revised generation plan for the five hold figures. The figures must prioritize the draft intent and the implemented GRASP-G pipeline. The PosterGen examples are used only as limited visual references for spacing, panel clarity, and academic-figure polish, not as structural templates.

## Global Visual Rules

- Use English text only.
- Do not use duration-based reader-level labels.
- Do not mimic the PosterGen examples' stage structure or visual identity.
- Use clean academic information-graphic styling: thin outlines, restrained color accents, clear labels, and enough whitespace.
- Preserve the actual implementation order when a figure depicts the GRASP-G workflow.
- Keep figure text concise; the caption and manuscript body carry the detailed explanation.

## Figure 1: Cross-Pipeline / Layout-Effect Comparison

### Draft Interpretation

The comparison draft is not a system-flow figure. It is a phenomenon-level comparison between a weak poster layout and a reader-aware poster layout. The left side lists failures: reader focus is hard to model, layout logic is disordered, and the system cannot self-diagnose or repair mistakes. The left poster mockup shows a visually unbalanced canvas with unclear section order and mismatched result placement. The right side lists positive properties: reader intent is explicitly modeled, layout becomes more coherent, and reader-aware validation enables repair. The right poster mockup uses a more natural reading order and clearer section grouping.

### Limited Example Reference

The comparison example provides useful polish: two large poster-like panels, negative and positive badges, and a short principle list. The final GRASP-G figure should borrow these readability devices but keep the draft's phenomenon-level comparison instead of turning the figure into a pipeline track.

### Generation Plan

- Canvas: wide figure spanning both paper columns.
- Left margin: compact title and three failure bullets with cross icons.
- Center-left panel: "Producer-centered poster" with a poster mockup that shows disordered section sizes, weak reading path, and a highlighted mismatch region.
- Center-right panel: "GRASP-G reader-aware poster" with a poster mockup showing reader-goal tokens `g1...gm`, a clearer reading path, and aligned problem-method-result evidence.
- Top callouts: failure and improvement badges, not pipeline nodes.
- Visual emphasis: layout phenomenon and reader-centered outcome, not implementation steps.

## Figure 2: Implemented GRASP-G Pipeline

### Draft Interpretation

The pipeline draft has a left input block, a large central dashed region labeled as reader-oriented modeling, and a right output block. Inside the central region, the draft emphasizes reader-aware planning, optimizer, reader critic, reader simulation-state annotation, and repair. This structure is the appropriate main visual skeleton. However, the draft is incomplete and must be corrected using the implemented graph.

### Actual Implementation Order

The top-level graph is:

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

The eval-aware layout node expands to:

1. Initial LayoutAgent.
2. ReaderSimulationStateAgent.
3. MetricGuidedLayoutOptimizer.
4. Final LayoutAgent.
5. Metric evaluation.
6. MultiPassReaderCritic.
7. PosterRepairAgent.
8. EvalAwareBalancerAgent.
9. Final layout state.

### Limited Example Reference

The pipeline example is useful for high-level polish: light panels, arrow readability, small document/poster icons, and stage grouping with clear boundaries. The final figure must not copy its Content/Layout/Styling stage order. In particular, the actual ColorAgent, StylistAgent, and SectionTitleDesigner should appear as explicit visual-specification nodes before the eval-aware layout node, not as a dominant middle "Style" stage.

### Generation Plan

- Canvas: wide figure spanning both paper columns.
- Left block: paper PDF and extracted assets from Parser.
- Central dashed container: "Reader-aware generation core".
- Main horizontal sequence inside the container:
  `ReaderGoalPlanner -> Curator -> GoalCoverageEvaluator -> ColorAgent -> StylistAgent -> SectionTitleDesigner -> Eval-aware layout node`.
- The visual-specification nodes are drawn as compact, low-emphasis boxes to avoid overclaiming that style is the central contribution.
- The eval-aware layout node is the dominant block and contains a nested flow:
  `Initial LayoutAgent -> ReaderSimulationStateAgent -> MetricGuidedLayoutOptimizer -> Final LayoutAgent -> Metric evaluation -> MultiPassReaderCritic -> PosterRepairAgent -> EvalAwareBalancerAgent -> Final layout state`.
- Right block outside the dashed container:
  `FontAgent -> Renderer -> editable PPTX / PNG -> optional post-render VLM critic`.
- Use goal tokens `g1...gm` as the persistent reader signal.
- Mark optional post-render VLM critic with a dashed outline.

## Figure 3: Reader Goal Planning and Curator

### Draft Interpretation

No separate draft image is available for this figure. Its content comes from the hold design plan and the current implementation. The figure should explain how source evidence becomes ordered reader goals and how the Curator maps those goals into storyboard sections.

### Limited Example Reference

The examples suggest using simple visual metaphors and enough whitespace. The figure should not borrow the example's stage ribbons. It should use a three-part explanatory layout.

### Generation Plan

- Left block: paper evidence, including problem, method, results, figures/tables, and limitations.
- Center block: ordered reader goals `g1...gm`, grouped by priority `must`, `should`, and `nice`.
- Each goal row includes compact fields: priority, answer type, evidence, and required visuals.
- Right block: goal-aware storyboard sections with fields:
  `answers_reader_goals`, `goal_coverage_role`, `reader_goal_rationale`, and `why_this_section_matters`.
- Arrows should show evidence-to-goal and goal-to-section mapping.
- Include one small note: sections are linked by substantive answer support, not topical similarity.

## Figure 4: Multi-Persona Critic and Repair

### Draft Interpretation

No separate draft image is available for this figure. Its content comes from the hold design plan and the implementation audit. The figure should show that critic feedback and repair are coupled but separated by safety validation.

### Limited Example Reference

The examples suggest clean panels and readable badges. The final figure should use a left-to-right process with explicit separation between semantic critique and layout-safe repair.

### Generation Plan

- Left input block: rendered poster, structured artifacts, and QA items.
- Critic block: four personas with weights:
  domain expert 0.3, cross-field researcher 0.3, student 0.2, conference reviewer 0.2.
- Recovery tasks: entry recognition, narrative reconstruction, and evidence verification.
- Critic output block: strengths, failures, QA answerability, and semantic repair intents.
- Repair block: PosterRepairAgent converts intents to bounded proposals.
- Safety block: EvalAwareBalancerAgent tests copied storyboards through layout simulation and hard gates.
- Final branch: accept, reject, rescue, or rollback.
- The visual message must be: the critic decides what readers cannot recover; the repair subsystem decides what can be safely realized.

## Figure 5: Key Reader-Metric Chart

### Draft Interpretation

No draft image is available. The hold plan specifies a grouped horizontal bar chart, which is more suitable than copying the vertical grouped bar example because the metric names are long and reader-facing.

### Limited Example Reference

The bar-chart example is useful for pastel colors, value labels, visible grid lines, and clear legend placement. The final figure should avoid copying its exact vertical arrangement.

### Generation Plan

- Use a grouped horizontal bar chart.
- Rows are metrics:
  QA answerability, checklist fulfillment, scan understanding, readability, layout balance, and aesthetic coherence.
- Colors represent methods:
  GRASP-G, PosterGen, Paper2Poster, and Human GT.
- X-axis range: 0.75 to 1.00, because all plotted values lie in this range and the goal is to show relative differences.
- Label exact values at the end of bars.
- Mark the best automatic system in each row with a thin dark outline or small star.
- Keep Human GT visually distinct but do not treat it as the best automatic system.
