"""Layout-safe compiler for eval-aware reader repair proposals."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from eval_aware_poster_gen.generation.core.agents.eval_metrics import COLUMNS, PosterMetricEvaluator, section_words, word_count
from eval_aware_poster_gen.generation.core.agents.layout_agent import LayoutAgent
from eval_aware_poster_gen.generation.core.config.poster_config import load_config
from eval_aware_poster_gen.generation.core.state.poster_state import PosterState
from eval_aware_poster_gen.utils.logging_utils import log_agent_info, log_agent_success


LAYOUT_ONLY_REPAIR_ACTIONS = {"compress_section", "reduce_visual", "move_section"}


class EvalAwareBalancerAgent:
    """Applies reader-repair intent only when the resulting layout stays safe."""

    def __init__(self):
        self.name = "eval_aware_balancer"
        self.config = load_config()
        eval_config = self.config.get("eval_aware", {})
        repair_config = eval_config.get("repair", {})
        self.max_repairs = int(repair_config.get("max_repairs", 3))
        self.max_rescue_rounds = int(repair_config.get("max_rescue_rounds", 3))
        self.allow_cross_column_moves = bool(repair_config.get("allow_cross_column_moves", True))
        self.hard_utilization_limit = float(repair_config.get("hard_utilization_limit", 1.02))
        self.max_words_per_bullet = int(eval_config.get("max_words_per_bullet", 25))
        self.evaluator = PosterMetricEvaluator()
        self.layout_agent = LayoutAgent()

    def __call__(self, state: PosterState) -> PosterState:
        story_board = state.get("optimized_story_board") or state.get("story_board")
        if not story_board:
            return state

        raw_proposals = sorted(
            state.get("repair_proposals") or [],
            key=lambda item: int(item.get("priority", 5)),
        )
        current_story = copy.deepcopy(story_board)
        current_metrics = state.get("metric_scores") or self.evaluator.evaluate(state, story_board=current_story)

        blocked_proposals = []
        proposals = raw_proposals
        if self._needs_rescue(current_metrics):
            proposals = []
            for proposal in raw_proposals:
                if proposal.get("action") in LAYOUT_ONLY_REPAIR_ACTIONS:
                    proposals.append(proposal)
                else:
                    blocked_proposals.append(
                        self._reject(
                            proposal,
                            "blocked_until_hard_layout_safe",
                            current_metrics,
                        )
                    )

        report = {
            "status": "complete",
            "proposal_count": len(raw_proposals),
            "space_safe_proposal_count": len(proposals),
            "accepted": [],
            "rejected": blocked_proposals,
            "rescue_actions": [],
            "pre_repair": self._metric_summary(current_metrics),
        }

        log_agent_info(self.name, f"validating {len(proposals)} repair proposals with layout simulation")

        accepted_actions = []
        for proposal in proposals[: self.max_repairs]:
            candidate_story = self._apply_proposal(current_story, proposal)
            if not candidate_story:
                report["rejected"].append(self._reject(proposal, "proposal_not_applicable"))
                continue

            candidate_state, candidate_metrics = self._simulate_layout(
                state, candidate_story, f"proposal_{len(report['accepted']) + len(report['rejected']) + 1}"
            )
            if not candidate_metrics:
                report["rejected"].append(self._reject(proposal, "layout_simulation_failed"))
                continue

            if self._accept_candidate(current_metrics, candidate_metrics):
                action = self._action_from_proposal(proposal, candidate_metrics)
                accepted_actions.append(action)
                current_story = candidate_story
                current_metrics = candidate_metrics
                report["accepted"].append(action)
            else:
                report["rejected"].append(self._reject(
                    proposal,
                    "layout_hard_gate_failed",
                    candidate_metrics,
                ))

        if self._needs_rescue(current_metrics):
            current_story, current_metrics, rescue_actions = self._rescue_layout(
                state, current_story, current_metrics
            )
            accepted_actions.extend(rescue_actions)
            report["rescue_actions"] = rescue_actions

        report["post_repair"] = self._metric_summary(current_metrics)
        state["optimized_story_board"] = current_story
        state["story_board"] = current_story
        state["repair_actions"] = accepted_actions
        state["metric_scores"] = current_metrics
        state["layout_safe_repair_report"] = report
        state["current_agent"] = self.name
        self._save_outputs(state)

        log_agent_success(self.name, f"accepted {len(accepted_actions)} layout-safe repair actions")
        return state

    def _apply_proposal(
        self,
        story_board: Dict[str, Any],
        proposal: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        candidate = copy.deepcopy(story_board)
        section = self._find_section(candidate, proposal.get("section_id"))
        if not section:
            return None

        action = proposal.get("action")
        if action == "compress_section":
            target_text = proposal.get("target_text_content")
            if not target_text:
                return None
            section["text_content"] = target_text
            section["repair_note"] = "compressed_by_layout_safe_balancer"
            return self._normalize_story_order(candidate)

        if action == "move_section":
            if not self.allow_cross_column_moves:
                return None
            target = proposal.get("to")
            if target not in COLUMNS or target == section.get("column_assignment"):
                return None
            section["column_assignment"] = target
            section.setdefault("layout_budget", {})["target_column"] = target
            section["repair_note"] = f"moved_by_layout_safe_balancer_to_{target}"
            return self._normalize_story_order(candidate)

        if action == "emphasize_section":
            section["vertical_priority"] = proposal.get("target_vertical_priority", "top")
            section["importance_level"] = int(proposal.get("target_importance_level", 1))
            section["importance_score"] = float(proposal.get("target_importance_score", 0.85))
            section["repair_note"] = "emphasized_by_layout_safe_balancer"
            return self._normalize_story_order(candidate)

        if action == "add_takeaway":
            takeaway = proposal.get("takeaway_text")
            if not takeaway:
                return None
            bullets = list(section.get("text_content", []))
            if takeaway in bullets:
                return None
            bullets.append(takeaway)
            section["text_content"] = bullets
            if proposal.get("source_evidence"):
                section.setdefault("source_evidence", []).append(proposal["source_evidence"])
            section["repair_note"] = "takeaway_added_by_layout_safe_balancer"
            return self._normalize_story_order(candidate)

        if action == "reduce_visual":
            updates = {item.get("visual_id"): item for item in proposal.get("visual_updates", [])}
            if not updates:
                return None
            changed = False
            for visual in section.get("visual_assets", []):
                update = updates.get(visual.get("visual_id"))
                if update:
                    visual["scale_factor"] = update.get("new_scale", visual.get("scale_factor", 1.0))
                    changed = True
            if not changed:
                return None
            section["repair_note"] = "visual_scale_reduced_by_layout_safe_balancer"
            return self._normalize_story_order(candidate)

        return None

    def _simulate_layout(
        self,
        state: PosterState,
        story_board: Dict[str, Any],
        label: str,
    ) -> Tuple[Optional[PosterState], Optional[Dict[str, Any]]]:
        candidate_state = copy.deepcopy(state)
        candidate_state["optimized_story_board"] = copy.deepcopy(story_board)
        candidate_state["story_board"] = copy.deepcopy(story_board)
        candidate_state["output_dir"] = str(Path(state["output_dir"]) / "_layout_safe_candidates" / label)
        candidate_state["errors"] = []
        candidate_state = self.layout_agent(candidate_state, mode="final")
        if candidate_state.get("errors"):
            return None, None
        metrics = self.evaluator.evaluate(candidate_state)
        return candidate_state, metrics

    def _accept_candidate(self, current_metrics: Dict[str, Any], candidate_metrics: Dict[str, Any]) -> bool:
        current_overflow = self._overflow_count(current_metrics)
        candidate_overflow = self._overflow_count(candidate_metrics)
        current_health = self._layout_health(current_metrics)
        candidate_health = self._layout_health(candidate_metrics)
        current_max_util = self._max_column_utilization(current_metrics)
        candidate_max_util = self._max_column_utilization(candidate_metrics)
        current_needs_rescue = self._needs_rescue(current_metrics)

        if not current_needs_rescue:
            if candidate_overflow > 0:
                return False
            if candidate_max_util > max(self.hard_utilization_limit, current_max_util + 0.05):
                return False
            return candidate_health + 0.02 >= current_health

        if candidate_overflow > current_overflow:
            return False
        if candidate_overflow < current_overflow:
            return True
        if candidate_max_util <= self.hard_utilization_limit and candidate_health + 0.05 >= current_health:
            return True
        if candidate_max_util < current_max_util - 0.015 and candidate_health + 0.05 >= current_health:
            return True
        return candidate_health >= current_health + 0.03

    def _rescue_layout(
        self,
        state: PosterState,
        story_board: Dict[str, Any],
        metrics: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
        current_story = copy.deepcopy(story_board)
        current_metrics = metrics
        actions = []

        for round_index in range(self.max_rescue_rounds):
            if not self._needs_rescue(current_metrics):
                break

            candidate_story, action = self._build_rescue_candidate(current_story, current_metrics, round_index)
            if not candidate_story:
                break

            _, candidate_metrics = self._simulate_layout(state, candidate_story, f"rescue_{round_index + 1}")
            if not candidate_metrics:
                break

            if self._accept_candidate(current_metrics, candidate_metrics):
                current_story = candidate_story
                current_metrics = candidate_metrics
                actions.append(action)
            else:
                break

        return current_story, current_metrics, actions

    def _build_rescue_candidate(
        self,
        story_board: Dict[str, Any],
        metrics: Dict[str, Any],
        round_index: int,
    ) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
        candidate = copy.deepcopy(story_board)
        sections = candidate.get("spatial_content_plan", {}).get("sections", [])
        problem_section_ids = self._overflow_section_ids(metrics, sections)
        target_columns = self._overflow_columns(metrics)
        target_sections = [
            section for section in sections
            if section.get("section_id") in problem_section_ids
            or section.get("column_assignment", "left") in target_columns
        ] or sections
        target_sections.sort(key=lambda section: (
            0 if section.get("section_id") in problem_section_ids else 1,
            0 if section.get("layout_budget", {}).get("overflow_risk") else 1,
            float(section.get("importance_score", 0.5)),
            -int(section.get("importance_level", 2)),
            -(section_words(section) + 24 * len(section.get("visual_assets", []))),
        ))

        for section in target_sections:
            if round_index == 0:
                changed = self._compress_for_rescue(section, max_bullets=2, target_words=18)
                changed = self._reduce_visuals_for_rescue(section, figure_scale=0.72, table_scale=0.60) or changed
                changed = self._apply_section_compaction_scale(section, 0.72) or changed
                if changed:
                    return self._normalize_story_order(candidate), {
                        "action": "compress_section_for_layout_rescue",
                        "section_id": section.get("section_id", "unknown"),
                        "rationale": "Compressed text and reduced visuals to resolve layout overflow.",
                    }

            elif round_index == 1:
                removed = self._remove_low_priority_visual_for_rescue(section)
                if removed:
                    return self._normalize_story_order(candidate), {
                        "action": "remove_visual_for_layout_rescue",
                        "section_id": section.get("section_id", "unknown"),
                        "visual_id": removed.get("visual_id", "unknown"),
                        "rationale": "Converted a low-priority visual to text summary to resolve layout overflow.",
                    }

            else:
                changed = self._compress_for_rescue(section, max_bullets=1, target_words=16)
                changed = self._reduce_visuals_for_rescue(section, figure_scale=0.45, table_scale=0.45) or changed
                changed = self._apply_section_compaction_scale(section, 0.50) or changed
                if changed:
                    return self._normalize_story_order(candidate), {
                        "action": "severe_compaction_for_layout_rescue",
                        "section_id": section.get("section_id", "unknown"),
                        "rationale": "Applied final text and visual compaction to resolve layout overflow.",
                    }

            changed = self._compress_for_rescue(section, max_bullets=2, target_words=18)
            changed = self._reduce_visuals_for_rescue(section, figure_scale=0.72, table_scale=0.60) or changed
            if changed:
                return self._normalize_story_order(candidate), {
                    "action": "compress_section_for_layout_rescue",
                    "section_id": section.get("section_id", "unknown"),
                    "rationale": "Compressed text and reduced visuals to resolve layout overflow.",
                }

        return None, {}

    def _compress_for_rescue(
        self,
        section: Dict[str, Any],
        max_bullets: int = 2,
        target_words: int = 18,
    ) -> bool:
        original = list(section.get("text_content", []))
        if not original:
            return False
        max_bullets = max(1, int(max_bullets))
        target_words = max(8, min(int(target_words), self.max_words_per_bullet))
        compressed = [self._trim_bullet(bullet, target_words) for bullet in original[:max_bullets]]
        if compressed == original:
            return False
        section["text_content"] = compressed
        section["repair_note"] = "compressed_for_layout_rescue"
        return True

    def _reduce_visuals_for_rescue(
        self,
        section: Dict[str, Any],
        figure_scale: float = 0.72,
        table_scale: float = 0.60,
    ) -> bool:
        changed = False
        for visual in section.get("visual_assets", []):
            if visual.get("is_key_visual"):
                continue
            old_scale = float(visual.get("scale_factor", visual.get("scale", 1.0)))
            target_scale = table_scale if str(visual.get("visual_id", "")).startswith("table_") else figure_scale
            new_scale = min(old_scale * 0.8, target_scale) if old_scale > target_scale else old_scale
            if new_scale < old_scale:
                visual["scale_factor"] = round(new_scale, 3)
                changed = True
        if changed:
            section["repair_note"] = "visual_scale_reduced_for_layout_rescue"
        return changed

    def _apply_section_compaction_scale(self, section: Dict[str, Any], target_scale: float) -> bool:
        old_scale = float(section.get("_layout_compaction_scale", 1.0) or 1.0)
        new_scale = min(old_scale, target_scale)
        if new_scale >= old_scale:
            return False
        section["_layout_compaction_scale"] = round(new_scale, 3)
        section["repair_note"] = "section_scaled_for_layout_rescue"
        return True

    def _remove_low_priority_visual_for_rescue(self, section: Dict[str, Any]) -> Dict[str, Any]:
        visuals = list(section.get("visual_assets", []))
        candidates = []
        for index, visual in enumerate(visuals):
            if visual.get("is_key_visual"):
                continue
            visual_id = str(visual.get("visual_id", ""))
            candidates.append((
                0 if visual_id.startswith("table_") else 1,
                0 if visual.get("optimizer_added") else 1,
                index,
                visual,
            ))
        if not candidates:
            return {}

        _, _, index, removed = sorted(candidates)[0]
        del visuals[index]
        section["visual_assets"] = visuals

        summary = self._visual_summary_bullet(removed)
        if summary:
            text_content = list(section.get("text_content", []))
            if len(text_content) >= 2:
                text_content[1] = summary
            else:
                text_content.append(summary)
            section["text_content"] = text_content[:2]

        section["repair_note"] = "visual_removed_for_layout_rescue"
        return removed

    def _visual_summary_bullet(self, visual: Dict[str, Any]) -> str:
        source = visual.get("visual_purpose") or visual.get("placement_rationale") or ""
        source = re.sub(r"\s+", " ", str(source)).strip()
        if not source:
            return ""
        return self._trim_bullet(f"- Visual summary: {source}", 18)

    def _action_from_proposal(self, proposal: Dict[str, Any], metrics: Dict[str, Any]) -> Dict[str, Any]:
        action = {
            "action": proposal.get("action"),
            "section_id": proposal.get("section_id"),
            "rationale": proposal.get("rationale", ""),
            "layout_health": self._layout_health(metrics),
            "overflow_count": self._overflow_count(metrics),
        }
        for key in ("from", "to", "before_bullets", "after_bullets", "visual_updates"):
            if key in proposal:
                action[key] = proposal[key]
        return action

    def _reject(
        self,
        proposal: Dict[str, Any],
        reason: str,
        metrics: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        rejected = {
            "action": proposal.get("action"),
            "section_id": proposal.get("section_id"),
            "reason": reason,
        }
        if metrics:
            rejected["candidate"] = self._metric_summary(metrics)
        return rejected

    def _overflow_columns(self, metrics: Dict[str, Any]) -> List[str]:
        utilization = metrics.get("layout", {}).get("column_utilization", {})
        columns = [
            column for column, value in utilization.items()
            if float(value or 0.0) > self.hard_utilization_limit
        ]
        if columns:
            return columns
        overflow_columns = set()
        for item in metrics.get("layout", {}).get("overflow_elements", []):
            element_id = item.get("id", "")
            for column in COLUMNS:
                if column in element_id:
                    overflow_columns.add(column)
        return sorted(overflow_columns) or list(COLUMNS)

    def _overflow_section_ids(
        self,
        metrics: Dict[str, Any],
        sections: List[Dict[str, Any]],
    ) -> set[str]:
        overflow_ids = [
            str(item.get("id", ""))
            for item in metrics.get("layout", {}).get("overflow_elements", [])
        ]
        section_ids = {str(section.get("section_id", "")) for section in sections}
        matched = set()
        for overflow_id in overflow_ids:
            for section_id in section_ids:
                if overflow_id == section_id or overflow_id.startswith(f"{section_id}_"):
                    matched.add(section_id)
        return matched

    def _find_section(self, story_board: Dict[str, Any], section_id: str) -> Dict[str, Any]:
        for section in story_board.get("spatial_content_plan", {}).get("sections", []):
            if section.get("section_id") == section_id:
                return section
        return {}

    def _normalize_story_order(self, story_board: Dict[str, Any]) -> Dict[str, Any]:
        sections = story_board.get("spatial_content_plan", {}).get("sections", [])
        priority_rank = {"top": 0, "middle": 1, "bottom": 2}
        column_rank = {"left": 0, "middle": 1, "right": 2}
        sections.sort(key=lambda section: (
            column_rank.get(section.get("column_assignment", "left"), 0),
            priority_rank.get(section.get("vertical_priority", "middle"), 1),
            -float(section.get("importance_score", 0.5)),
            section.get("read_order_index", 999),
        ))
        return story_board

    def _trim_bullet(self, text: str, max_words: int) -> str:
        dangling_words = {
            "and", "or", "but", "with", "within", "without", "to", "for",
            "of", "in", "on", "at", "by", "from", "as", "using", "than",
            "while", "through", "under", "over", "the", "a", "an", "this",
            "that", "these", "those", "such", "same",
        }
        words = (text or "").split()
        if (
            word_count(text) <= max_words
            and not (words and words[-1].strip(" ,;:()[]{}\"'").lower() in dangling_words)
        ):
            return text
        kept = words[:max(6, max_words)]
        while kept and kept[-1].strip(" ,;:()[]{}\"'").lower() in dangling_words:
            kept.pop()
        result = " ".join(kept).rstrip(" ,;:")
        if result and not re.search(r"[.!?]\)?[\"']?$", result):
            result += "."
        return result

    def _layout_health(self, metrics: Dict[str, Any]) -> float:
        return float(metrics.get("layout", {}).get("layout_health", 0.0))

    def _overflow_count(self, metrics: Dict[str, Any]) -> int:
        return int(metrics.get("layout", {}).get("overflow_count", 0))

    def _max_column_utilization(self, metrics: Dict[str, Any]) -> float:
        utilization = metrics.get("layout", {}).get("column_utilization", {})
        values = [float(value or 0.0) for value in utilization.values()]
        return max(values) if values else 0.0

    def _needs_rescue(self, metrics: Dict[str, Any]) -> bool:
        return (
            self._overflow_count(metrics) > 0
            or self._max_column_utilization(metrics) > self.hard_utilization_limit
        )

    def _metric_summary(self, metrics: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "overall_score": metrics.get("overall_score"),
            "layout_health": self._layout_health(metrics),
            "overflow_count": self._overflow_count(metrics),
            "max_column_utilization": round(self._max_column_utilization(metrics), 4),
            "column_utilization": metrics.get("layout", {}).get("column_utilization", {}),
        }

    def _save_outputs(self, state: PosterState):
        output_dir = Path(state["output_dir"]) / "content"
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "layout_safe_repair_report.json", "w", encoding="utf-8") as f:
            json.dump(state.get("layout_safe_repair_report") or {}, f, indent=2)
        with open(output_dir / "repair_actions.json", "w", encoding="utf-8") as f:
            json.dump(state.get("repair_actions") or [], f, indent=2)
        with open(output_dir / "repaired_story_board.json", "w", encoding="utf-8") as f:
            json.dump(state.get("optimized_story_board") or {}, f, indent=2)


