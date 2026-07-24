"""Eval-aware layout orchestration."""

from __future__ import annotations

import json
import copy
from pathlib import Path
from typing import Any, Dict

from eval_aware_poster_gen.generation.core.agents.eval_aware_balancer import EvalAwareBalancerAgent
from eval_aware_poster_gen.generation.core.agents.eval_metrics import PosterMetricEvaluator
from eval_aware_poster_gen.generation.core.agents.layout_agent import LayoutAgent
from eval_aware_poster_gen.generation.core.agents.metric_guided_optimizer import MetricGuidedLayoutOptimizer
from eval_aware_poster_gen.generation.core.agents.poster_repair_agent import PosterRepairAgent
from eval_aware_poster_gen.generation.core.agents.reader_critic_agent import MultiPassReaderCritic
from eval_aware_poster_gen.generation.core.agents.reader_state_agent import ReaderSimulationStateAgent
from eval_aware_poster_gen.generation.core.state.poster_state import PosterState
from eval_aware_poster_gen.utils.logging_utils import log_agent_error, log_agent_info, log_agent_success


class EvalAwareLayoutAgent:
    """Runs layout generation with reader-state, metric search, critic, and repair."""

    def __init__(self):
        self.name = "eval_aware_layout"
        self.layout_agent = LayoutAgent()
        self.reader_state_agent = ReaderSimulationStateAgent()
        self.metric_optimizer = MetricGuidedLayoutOptimizer()
        self.reader_critic = MultiPassReaderCritic()
        self.repair_agent = PosterRepairAgent()
        self.eval_aware_balancer = EvalAwareBalancerAgent()
        self.evaluator = PosterMetricEvaluator()

    def __call__(self, state: PosterState) -> PosterState:
        log_agent_info(self.name, "starting eval-aware layout pipeline")
        try:
            options = state.get("eval_aware_options") or {}
            initial_state = self.layout_agent(state, mode="initial")
            if initial_state.get("errors"):
                return initial_state

            enriched_state = self.reader_state_agent(initial_state)
            if options.get("disable_metric_optimizer"):
                log_agent_info(self.name, "metric optimizer disabled for ablation")
                enriched_state["optimized_story_board"] = enriched_state.get("story_board")
                enriched_state["metric_optimizer_trace"] = [{
                    "status": "skipped",
                    "reason": "disabled_by_eval_aware_options",
                }]
                enriched_state["metric_scores"] = self.evaluator.evaluate(enriched_state)
                optimized_state = enriched_state
            else:
                optimized_state = self.metric_optimizer(enriched_state)

            final_state = self.layout_agent(optimized_state, mode="final")
            if final_state.get("errors"):
                return final_state

            final_state["metric_scores"] = self.evaluator.evaluate(final_state)
            if options.get("disable_reader_critic"):
                log_agent_info(self.name, "reader critic disabled for ablation")
                final_state["reader_critic_report"] = {
                    "status": "skipped",
                    "reason": "disabled_by_eval_aware_options",
                }
                critiqued_state = final_state
            else:
                critiqued_state = self.reader_critic(final_state)

            if options.get("disable_repair"):
                log_agent_info(self.name, "poster repair disabled for ablation")
                critiqued_state["repair_proposals"] = []
                critiqued_state["repair_actions"] = []
                repaired_state = critiqued_state
            elif options.get("use_old_repair"):
                log_agent_info(self.name, "using legacy direct repair for ablation")
                repaired_state = self.repair_agent.apply_direct(critiqued_state)
                if repaired_state.get("repair_actions"):
                    log_agent_info(self.name, "legacy repairs applied; regenerating final layout")
                    repaired_state = self.layout_agent(repaired_state, mode="final")
                    repaired_state["metric_scores"] = self.evaluator.evaluate(repaired_state)
            else:
                pre_repair_story = copy.deepcopy(
                    critiqued_state.get("optimized_story_board") or critiqued_state.get("story_board")
                )
                pre_repair_metrics = copy.deepcopy(critiqued_state.get("metric_scores") or {})
                proposal_state = self.repair_agent(critiqued_state)
                repaired_state = self.eval_aware_balancer(proposal_state)
                if repaired_state.get("layout_safe_repair_report"):
                    log_agent_info(self.name, "layout-safe repair checked; regenerating final layout")
                    repaired_state = self.layout_agent(repaired_state, mode="final")
                    repaired_state["metric_scores"] = self.evaluator.evaluate(repaired_state)
                    if not self._accept_final_repair(pre_repair_metrics, repaired_state["metric_scores"]):
                        log_agent_info(self.name, "layout-safe repair failed final hard gate; rolling back")
                        repaired_state["optimized_story_board"] = pre_repair_story
                        repaired_state["story_board"] = pre_repair_story
                        repaired_state["repair_actions"] = []
                        report = repaired_state.get("layout_safe_repair_report") or {}
                        report["status"] = "rolled_back"
                        report["rollback_reason"] = "final_layout_hard_gate_failed"
                        report["rolled_back_from"] = self._metric_summary(repaired_state["metric_scores"])
                        report["rolled_back_to"] = self._metric_summary(pre_repair_metrics)
                        repaired_state["layout_safe_repair_report"] = report
                        repaired_state = self.layout_agent(repaired_state, mode="final")
                        repaired_state["metric_scores"] = self.evaluator.evaluate(repaired_state)
                        self.eval_aware_balancer._save_outputs(repaired_state)

            repaired_state["story_board"] = repaired_state.get("optimized_story_board") or repaired_state.get("story_board")
            repaired_state["current_agent"] = self.name
            if self._has_hard_layout_problem(repaired_state.get("metric_scores") or {}):
                summary = self._metric_summary(repaired_state.get("metric_scores") or {})
                message = (
                    "unresolved hard layout overflow after rescue "
                    f"(overflow_count={summary['overflow_count']}, "
                    f"max_column_utilization={summary['max_column_utilization']})"
                )
                log_agent_error(self.name, message)
                report = repaired_state.get("layout_safe_repair_report") or {}
                report["status"] = "failed_hard_layout_gate"
                report["final_hard_layout"] = summary
                repaired_state["layout_safe_repair_report"] = report
                repaired_state.setdefault("errors", []).append(f"{self.name}: {message}")
            self._save_summary(repaired_state)
            if repaired_state.get("errors"):
                return repaired_state
            log_agent_success(self.name, "eval-aware layout pipeline complete")
            return repaired_state

        except Exception as exc:
            log_agent_error(self.name, f"eval-aware layout error: {exc}")
            state["errors"].append(f"{self.name}: {exc}")
            return state

    def _accept_final_repair(self, before: Dict[str, Any], after: Dict[str, Any]) -> bool:
        before_overflow = int(before.get("layout", {}).get("overflow_count", 0))
        after_overflow = int(after.get("layout", {}).get("overflow_count", 0))
        before_health = float(before.get("layout", {}).get("layout_health", 0.0))
        after_health = float(after.get("layout", {}).get("layout_health", 0.0))

        if before_overflow == 0:
            return after_overflow == 0 and after_health + 0.02 >= before_health
        if after_overflow < before_overflow:
            return True
        if after_overflow == before_overflow and after_health >= before_health + 0.03:
            return True
        return False

    def _metric_summary(self, metrics: Dict[str, Any]) -> Dict[str, Any]:
        max_column_utilization = self._max_column_utilization(metrics)
        return {
            "overall_score": metrics.get("overall_score"),
            "layout_health": metrics.get("layout", {}).get("layout_health"),
            "overflow_count": metrics.get("layout", {}).get("overflow_count"),
            "max_column_utilization": round(max_column_utilization, 4),
            "column_utilization": metrics.get("layout", {}).get("column_utilization", {}),
        }

    def _has_hard_layout_problem(self, metrics: Dict[str, Any]) -> bool:
        layout = metrics.get("layout", {})
        return (
            int(layout.get("overflow_count", 0) or 0) > 0
            or self._max_column_utilization(metrics) > 1.02
        )

    def _max_column_utilization(self, metrics: Dict[str, Any]) -> float:
        utilization = metrics.get("layout", {}).get("column_utilization", {})
        values = [float(value or 0.0) for value in utilization.values()]
        return max(values) if values else 0.0

    def _save_summary(self, state: PosterState):
        output_dir = Path(state["output_dir"]) / "content"
        output_dir.mkdir(parents=True, exist_ok=True)
        summary = {
            "metric_scores": state.get("metric_scores", {}),
            "goal_coverage_report": state.get("goal_coverage_report") or {},
            "raw_goal_coverage_report": state.get("raw_goal_coverage_report") or {},
            "augmented_goal_coverage_report": state.get("augmented_goal_coverage_report") or {},
            "storyboard_self_critique": state.get("storyboard_self_critique") or {},
            "storyboard_validation_report": state.get("storyboard_validation_report") or {},
            "optimizer_rounds": len(state.get("metric_optimizer_trace") or []),
            "repair_count": len(state.get("repair_actions") or []),
            "repair_proposal_count": len(state.get("repair_proposals") or []),
            "repair_actions": state.get("repair_actions") or [],
            "layout_safe_repair_report": state.get("layout_safe_repair_report") or {},
            "reader_passes": (state.get("reader_critic_report") or {}).get("reader_passes", {}),
            "qa_coverage": (state.get("reader_critic_report") or {}).get("qa_coverage", {}),
            "reader_todos": (state.get("reader_critic_report") or {}).get("reader_todos", []),
        }
        with open(output_dir / "eval_aware_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)


def eval_aware_layout_node(state: PosterState) -> Dict[str, Any]:
    result = EvalAwareLayoutAgent()(state)
    return {
        **state,
        "story_board": result.get("story_board"),
        "optimized_story_board": result.get("optimized_story_board"),
        "design_layout": result.get("design_layout"),
        "optimized_column_assignment": result.get("optimized_column_assignment"),
        "reader_simulation_state": result.get("reader_simulation_state"),
        "source_evidence_graph": result.get("source_evidence_graph"),
        "raw_story_board": result.get("raw_story_board"),
        "storyboard_validation_report": result.get("storyboard_validation_report"),
        "goal_section_matrix": result.get("goal_section_matrix"),
        "layout_budget_report": result.get("layout_budget_report"),
        "storyboard_self_critique": result.get("storyboard_self_critique"),
        "raw_goal_coverage_report": result.get("raw_goal_coverage_report"),
        "augmented_goal_coverage_report": result.get("augmented_goal_coverage_report"),
        "goal_coverage_report": result.get("goal_coverage_report"),
        "metric_scores": result.get("metric_scores"),
        "metric_optimizer_trace": result.get("metric_optimizer_trace"),
        "reader_critic_report": result.get("reader_critic_report"),
        "qa_items": result.get("qa_items"),
        "repair_proposals": result.get("repair_proposals"),
        "repair_actions": result.get("repair_actions"),
        "layout_safe_repair_report": result.get("layout_safe_repair_report"),
        "tokens": result.get("tokens"),
        "current_agent": result.get("current_agent"),
        "errors": result.get("errors", []),
    }

