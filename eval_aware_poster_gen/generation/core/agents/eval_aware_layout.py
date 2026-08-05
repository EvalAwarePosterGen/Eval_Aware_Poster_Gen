"""Eval-aware layout orchestration."""

from __future__ import annotations

import json
import copy
from pathlib import Path
from typing import Any, Dict, List

from eval_aware_poster_gen.generation.core.agents.eval_aware_balancer import EvalAwareBalancerAgent
from eval_aware_poster_gen.generation.core.agents.eval_metrics import PosterMetricEvaluator
from eval_aware_poster_gen.generation.core.agents.layout_agent import LayoutAgent
from eval_aware_poster_gen.generation.core.agents.metric_guided_optimizer import MetricGuidedLayoutOptimizer
from eval_aware_poster_gen.generation.core.agents.poster_repair_agent import PosterRepairAgent
from eval_aware_poster_gen.generation.core.agents.reader_critic_agent import MultiPassReaderCritic
from eval_aware_poster_gen.generation.core.agents.reader_state_agent import ReaderSimulationStateAgent
from eval_aware_poster_gen.generation.core.layout.text_height_measurement import measure_text_height
from eval_aware_poster_gen.generation.core.state.poster_state import PosterState
from eval_aware_poster_gen.utils.logging_utils import log_agent_error, log_agent_info, log_agent_success, log_agent_warning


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
                critiqued_state["layout_safe_repair_report"] = {
                    "status": "skipped",
                    "reason": "disabled_by_eval_aware_options",
                    "repair_stack_enabled": False,
                    "hard_overflow_rescue_enabled": False,
                }
                self._save_repair_skip_outputs(critiqued_state)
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

            repaired_state = self._mark_unresolved_overflow_failure(repaired_state)
            repaired_state = self._apply_final_font_uplift(repaired_state)
            if not repaired_state.get("skip_rendering") and repaired_state.get("design_layout"):
                repaired_state["metric_scores"] = self.evaluator.evaluate(repaired_state)
            repaired_state["story_board"] = repaired_state.get("optimized_story_board") or repaired_state.get("story_board")
            repaired_state["current_agent"] = self.name
            self._save_summary(repaired_state)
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

        if after_overflow > 0:
            return False
        if before_overflow == 0:
            return after_overflow == 0 and after_health + 0.02 >= before_health
        if after_overflow < before_overflow:
            return True
        if after_overflow == before_overflow and after_health >= before_health + 0.03:
            return True
        return False

    def _apply_final_font_uplift(self, state: PosterState) -> PosterState:
        """Increase text font sizes after all layout geometry is frozen."""
        layout_data = state.get("design_layout") or []
        report: Dict[str, Any] = {
            "status": "skipped",
            "reason": None,
            "policy": "final_scale_only",
            "geometry_policy": "x/y/width/height are frozen; only text.font_size may increase",
            "text_element_count": 0,
            "accepted_count": 0,
            "no_box_geometry_changes": True,
            "items": [],
        }

        if state.get("skip_rendering"):
            report["reason"] = "skip_rendering_set_before_font_uplift"
            state["font_uplift_report"] = report
            self._save_font_uplift_outputs(state)
            return state
        if not layout_data:
            report["reason"] = "missing_design_layout"
            state["font_uplift_report"] = report
            self._save_font_uplift_outputs(state)
            return state

        before_geometry = self._layout_geometry_signature(layout_data)
        typo = self.layout_agent._typo(state)
        body_font = typo["fonts"].get("body_text", self.layout_agent.body_text_font_family)
        body_default = int(typo["sizes"].get("body_text", 44))
        bounds = self.layout_agent.config.get("typography", {}).get("size_bounds", {})
        min_body_size = int(self.layout_agent.config.get("typography", {}).get("sizes", {}).get("min_font_size", 36))
        body_bounds = bounds.get("body_text") or [min_body_size, 60]
        max_body_size = int(body_bounds[1])
        renderer_margin = float(self.layout_agent.layout_constants.get("text_margin_renderer", 0.3))
        uplift_config = (self.layout_agent.config.get("eval_aware") or {}).get("final_font_uplift", {})
        precision_pt = float(uplift_config.get("precision_pt", 0.5))
        height_guard = float(uplift_config.get("height_guard_inches", 0.05))

        for element in layout_data:
            if element.get("type") != "text":
                continue
            report["text_element_count"] += 1
            item = self._uplift_text_element_font(
                element=element,
                default_font=body_font,
                default_size=body_default,
                max_size=max_body_size,
                renderer_margin=renderer_margin,
                precision_pt=precision_pt,
                height_guard=height_guard,
            )
            if item.get("accepted"):
                report["accepted_count"] += 1
            report["items"].append(item)

        report["status"] = "complete"
        report["reason"] = None
        report["no_box_geometry_changes"] = before_geometry == self._layout_geometry_signature(layout_data)
        report["before_font_size_range"] = self._font_range(report["items"], "before_font_size")
        report["after_font_size_range"] = self._font_range(report["items"], "after_font_size")
        if not report["no_box_geometry_changes"]:
            log_agent_warning(self.name, "font uplift detected unexpected geometry mutation")

        state["design_layout"] = layout_data
        state["font_uplift_report"] = report
        self._save_font_uplift_outputs(state)
        log_agent_success(
            self.name,
            f"final font uplift accepted {report['accepted_count']}/{report['text_element_count']} text boxes",
        )
        return state

    def _uplift_text_element_font(
        self,
        element: Dict[str, Any],
        default_font: str,
        default_size: int,
        max_size: int,
        renderer_margin: float,
        precision_pt: float,
        height_guard: float,
    ) -> Dict[str, Any]:
        before_size = self._safe_font_size(element.get("font_size"), default_size)
        upper_size = max(before_size, max_size)
        content = str(element.get("content") or "")
        box_height = max(0.0, float(element.get("height", 0.0) or 0.0))
        measured_width = max(0.5, float(element.get("width", 0.0) or 0.0))
        rendered_text_width = max(0.5, measured_width - 2 * renderer_margin)
        font_name = str(element.get("font_family") or default_font)
        line_spacing = float(element.get("line_spacing", 1.0) or 1.0)
        section_id = self._section_id_for_element(element)
        item: Dict[str, Any] = {
            "element_id": element.get("id"),
            "section_id": section_id,
            "before_font_size": before_size,
            "after_font_size": before_size,
            "box_height": round(box_height, 4),
            "measured_text_height": None,
            "measured_width": round(measured_width, 4),
            "rendered_text_width": round(rendered_text_width, 4),
            "height_guard": round(height_guard, 4),
            "precision_pt": precision_pt,
            "accepted": False,
            "reason": "not_evaluated",
        }

        if not content.strip():
            item["reason"] = "empty_text"
            return item
        if box_height <= 0:
            item["reason"] = "non_positive_text_box_height"
            return item
        if upper_size <= before_size:
            item["reason"] = "already_at_max_font_size"
            try:
                item["measured_text_height"] = round(self._measure_safe_text_height(
                    content, measured_width, font_name, before_size, line_spacing, height_guard
                ), 4)
            except Exception as exc:
                item["reason"] = f"measurement_failed: {exc}"
            return item

        try:
            before_height = self._measure_safe_text_height(
                content, measured_width, font_name, before_size, line_spacing, height_guard
            )
        except Exception as exc:
            item["reason"] = f"measurement_failed: {exc}"
            return item

        item["measured_text_height"] = round(before_height, 4)
        if before_height > box_height + 0.01:
            item["reason"] = "original_font_exceeds_box_keep_layout_font"
            return item

        best_size = before_size
        best_height = before_height
        precision_pt = max(0.1, precision_pt)
        total_steps = int((upper_size - before_size) / precision_pt)
        low_step = 1
        high_step = max(1, total_steps)
        while low_step <= high_step:
            mid_step = (low_step + high_step) // 2
            candidate = before_size + mid_step * precision_pt
            try:
                candidate_height = self._measure_safe_text_height(
                    content, measured_width, font_name, candidate, line_spacing, height_guard
                )
            except Exception:
                high_step = mid_step - 1
                continue

            if candidate_height <= box_height + 0.01:
                best_size = candidate
                best_height = candidate_height
                low_step = mid_step + 1
            else:
                high_step = mid_step - 1

        if best_size > before_size + 0.01:
            best_size = round(best_size, 2)
            element["font_size"] = best_size
            item["after_font_size"] = best_size
            item["measured_text_height"] = round(best_height, 4)
            item["accepted"] = True
            item["reason"] = "safe_larger_font_found"
        else:
            item["reason"] = "no_safe_larger_font_size"
        return item

    def _measure_safe_text_height(
        self,
        content: str,
        width: float,
        font_name: str,
        font_size: float,
        line_spacing: float,
        height_guard: float,
    ) -> float:
        measurement = measure_text_height(
            text_content=content,
            width_inches=width,
            font_name=font_name,
            font_size=font_size,
            line_spacing=line_spacing,
        )
        # Final uplift measures against the already-frozen renderer text box.
        # Layout-time safety is intentionally more conservative because it has
        # to allocate box heights; here we only need a small render guard.
        return float(measurement["optimal_height"]) + max(0.0, height_guard)

    def _layout_geometry_signature(self, layout_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [
            {
                "id": element.get("id"),
                "type": element.get("type"),
                "section_id": element.get("section_id"),
                "visual_id": element.get("visual_id"),
                "x": element.get("x"),
                "y": element.get("y"),
                "width": element.get("width"),
                "height": element.get("height"),
            }
            for element in layout_data
        ]

    def _font_range(self, items: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
        values = [
            float(item[key])
            for item in items
            if isinstance(item.get(key), (int, float))
        ]
        if not values:
            return {"min": None, "max": None}
        return {"min": round(min(values), 2), "max": round(max(values), 2)}

    def _section_id_for_element(self, element: Dict[str, Any]) -> str:
        if element.get("section_id"):
            return str(element["section_id"])
        element_id = str(element.get("id") or "")
        if element_id.endswith("_text"):
            return element_id[:-5]
        return element_id

    def _safe_font_size(self, value: Any, fallback: int) -> float:
        try:
            return round(float(value), 2)
        except (TypeError, ValueError):
            return float(fallback)

    def _metric_summary(self, metrics: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "overall_score": metrics.get("overall_score"),
            "layout_health": metrics.get("layout", {}).get("layout_health"),
            "overflow_count": metrics.get("layout", {}).get("overflow_count"),
            "column_utilization": metrics.get("layout", {}).get("column_utilization", {}),
        }

    def _mark_unresolved_overflow_failure(self, state: PosterState) -> PosterState:
        metrics = state.get("metric_scores") or {}
        if int(metrics.get("layout", {}).get("overflow_count", 0) or 0) <= 0:
            return state

        report = state.get("layout_safe_repair_report") or {}
        report["status"] = "failed"
        report["failure_stage"] = "hard_overflow_rescue"
        report["failure_reason"] = "unresolved_hard_overflow_after_final_layout"
        report["unresolved_overflow"] = self._metric_summary(metrics)
        state["layout_safe_repair_report"] = report
        state["skip_rendering"] = True
        message = "unresolved hard layout overflow after rescue"
        if not any(message in str(error) for error in state.get("errors", [])):
            state["errors"].append(f"{self.name}: {message}")
        try:
            self.eval_aware_balancer._save_outputs(state)
        except Exception:
            pass
        return state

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
            "font_uplift_report": state.get("font_uplift_report") or {},
            "reader_passes": (state.get("reader_critic_report") or {}).get("reader_passes", {}),
            "qa_coverage": (state.get("reader_critic_report") or {}).get("qa_coverage", {}),
            "reader_todos": (state.get("reader_critic_report") or {}).get("reader_todos", []),
        }
        with open(output_dir / "eval_aware_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    def _save_repair_skip_outputs(self, state: PosterState):
        output_dir = Path(state["output_dir"]) / "content"
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "repair_proposals.json", "w", encoding="utf-8") as f:
            json.dump(state.get("repair_proposals") or [], f, indent=2)
        with open(output_dir / "repair_actions.json", "w", encoding="utf-8") as f:
            json.dump(state.get("repair_actions") or [], f, indent=2)
        with open(output_dir / "layout_safe_repair_report.json", "w", encoding="utf-8") as f:
            json.dump(state.get("layout_safe_repair_report") or {}, f, indent=2)

    def _save_font_uplift_outputs(self, state: PosterState):
        output_dir = Path(state["output_dir"]) / "content"
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "font_uplift_report.json", "w", encoding="utf-8") as f:
            json.dump(state.get("font_uplift_report") or {}, f, indent=2)
        if state.get("design_layout"):
            with open(output_dir / "final_design_layout.json", "w", encoding="utf-8") as f:
                json.dump(state.get("design_layout") or [], f, indent=2)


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
        "font_uplift_report": result.get("font_uplift_report"),
        "skip_rendering": result.get("skip_rendering", state.get("skip_rendering", False)),
        "tokens": result.get("tokens"),
        "current_agent": result.get("current_agent"),
        "errors": result.get("errors", []),
    }
