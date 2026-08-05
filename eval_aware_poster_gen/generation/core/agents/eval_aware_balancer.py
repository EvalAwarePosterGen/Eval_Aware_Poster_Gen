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
        self.max_words_per_bullet = int(eval_config.get("max_words_per_bullet", 25))
        self.evaluator = PosterMetricEvaluator()
        self.layout_agent = LayoutAgent()

    def __call__(self, state: PosterState) -> PosterState:
        story_board = state.get("optimized_story_board") or state.get("story_board")
        if not story_board:
            return state

        proposals = sorted(
            state.get("repair_proposals") or [],
            key=lambda item: int(item.get("priority", 5)),
        )
        current_story = copy.deepcopy(story_board)
        current_metrics = state.get("metric_scores") or self.evaluator.evaluate(state, story_board=current_story)
        report = {
            "status": "complete",
            "proposal_count": len(proposals),
            "accepted": [],
            "rejected": [],
            "rescue_actions": [],
            "pre_repair": self._metric_summary(current_metrics),
        }

        log_agent_info(self.name, f"validating {len(proposals)} repair proposals with layout simulation")

        if not proposals and self._overflow_count(current_metrics) <= 0:
            report.update({
                "status": "skipped",
                "reason": "no_repair_proposals",
                "post_repair": self._metric_summary(current_metrics),
            })
            state["optimized_story_board"] = current_story
            state["story_board"] = current_story
            state["repair_actions"] = []
            state["metric_scores"] = current_metrics
            state["layout_safe_repair_report"] = report
            state["current_agent"] = self.name
            self._save_outputs(state)
            log_agent_success(self.name, "skipped layout-safe repair: no proposals")
            return state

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

            if self._content_addition_would_crowd(proposal, current_metrics, candidate_metrics):
                report["rejected"].append(self._reject(
                    proposal,
                    "semantic_addition_too_tight",
                    candidate_metrics,
                ))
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

        if self._overflow_count(current_metrics) > 0 or self._max_column_utilization(current_metrics) > 1.02:
            current_story, current_metrics, rescue_actions = self._rescue_layout(
                state, current_story, current_metrics
            )
            accepted_actions.extend(rescue_actions)
            report["rescue_actions"] = rescue_actions

        if self._overflow_count(current_metrics) > 0:
            report["status"] = "failed"
            report["failure_stage"] = "hard_overflow_rescue"
            report["failure_reason"] = "unresolved_hard_overflow_after_rescue"
            report["unresolved_overflow"] = self._metric_summary(current_metrics)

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

        if current_overflow == 0:
            if candidate_overflow > 0:
                return False
            if candidate_max_util > max(1.02, current_max_util + 0.05):
                return False
            return candidate_health + 0.02 >= current_health

        if candidate_overflow > current_overflow:
            return False
        if candidate_overflow < current_overflow:
            return True
        return candidate_health >= current_health + 0.03

    def _content_addition_would_crowd(
        self,
        proposal: Dict[str, Any],
        current_metrics: Dict[str, Any],
        candidate_metrics: Dict[str, Any],
    ) -> bool:
        """Reject semantic additions when the simulated poster is already tight."""
        if proposal.get("action") not in {"add_takeaway", "emphasize_section"}:
            return False
        if self._overflow_count(current_metrics) > 0:
            return False

        current_max_util = self._max_column_utilization(current_metrics)
        candidate_max_util = self._max_column_utilization(candidate_metrics)
        whitespace = float(candidate_metrics.get("design", {}).get("whitespace_ratio", 1.0) or 1.0)
        return (
            candidate_max_util > 0.88
            or (current_max_util > 0.84 and candidate_max_util > current_max_util + 0.01)
            or whitespace < 0.28
        )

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
            if self._overflow_count(current_metrics) == 0:
                break

            candidate_story, action = self._build_rescue_candidate(current_story, current_metrics, round_index)
            if not candidate_story:
                continue

            _, candidate_metrics = self._simulate_layout(state, candidate_story, f"rescue_{round_index + 1}")
            if not candidate_metrics:
                continue

            if self._accept_rescue_candidate(current_metrics, candidate_metrics):
                current_story = candidate_story
                current_metrics = candidate_metrics
                actions.append(action)
            else:
                continue

        return current_story, current_metrics, actions

    def _accept_rescue_candidate(self, current_metrics: Dict[str, Any], candidate_metrics: Dict[str, Any]) -> bool:
        current_overflow = self._overflow_count(current_metrics)
        candidate_overflow = self._overflow_count(candidate_metrics)
        if candidate_overflow == 0:
            return True
        if candidate_overflow > current_overflow:
            return False
        current_max_util = self._max_column_utilization(current_metrics)
        candidate_max_util = self._max_column_utilization(candidate_metrics)
        if candidate_overflow < current_overflow:
            return True
        if candidate_max_util < current_max_util - 0.02:
            return True
        return self._layout_health(candidate_metrics) >= self._layout_health(current_metrics) + 0.01

    def _build_rescue_candidate(
        self,
        story_board: Dict[str, Any],
        metrics: Dict[str, Any],
        round_index: int,
    ) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
        candidate = copy.deepcopy(story_board)
        sections = candidate.get("spatial_content_plan", {}).get("sections", [])
        target_sections = self._target_sections_for_rescue(sections, metrics)
        changed_sections: List[str] = []

        if round_index == 0:
            for section in target_sections:
                changed = self._compress_for_rescue(section, round_index)
                changed = self._reduce_visuals_for_rescue(section, round_index) or changed
                if changed:
                    changed_sections.append(section.get("section_id", "unknown"))

        elif round_index == 1:
            for section in target_sections:
                changed = self._remove_visual_for_rescue(section)
                changed = self._compress_for_rescue(section, round_index) or changed
                changed = self._reduce_visuals_for_rescue(section, round_index) or changed
                if changed:
                    changed_sections.append(section.get("section_id", "unknown"))
                    break

        else:
            for section in target_sections:
                changed = self._compress_for_rescue(section, round_index)
                changed = self._reduce_visuals_for_rescue(section, round_index) or changed
                if changed:
                    changed_sections.append(section.get("section_id", "unknown"))
            if not changed_sections:
                for section in target_sections:
                    if self._can_remove_section(section):
                        sections.remove(section)
                        return self._normalize_story_order(candidate), {
                            "action": "remove_section_for_layout_rescue",
                            "section_id": section.get("section_id", "unknown"),
                            "round": round_index + 1,
                            "rationale": "Removed low-importance section to resolve hard layout overflow.",
                        }

        if changed_sections:
            return self._normalize_story_order(candidate), {
                "action": "hard_overflow_rescue_round",
                "section_id": changed_sections[0],
                "changed_sections": changed_sections,
                "round": round_index + 1,
                "rationale": "Applied deterministic content/visual compaction to resolve hard layout overflow.",
            }

        return None, {}

    def _target_sections_for_rescue(
        self,
        sections: List[Dict[str, Any]],
        metrics: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        overflow_section_ids = self._overflow_section_ids(sections, metrics)
        if overflow_section_ids:
            target_sections = [
                section for section in sections
                if section.get("section_id") in overflow_section_ids
            ]
        else:
            target_columns = self._overflow_columns(metrics)
            target_sections = [
                section for section in sections
                if section.get("column_assignment", "left") in target_columns
            ] or sections

        target_sections.sort(key=lambda section: (
            0 if section.get("section_id") in overflow_section_ids else 1,
            -len(section.get("visual_assets", []) or []),
            float(section.get("importance_score", 0.5)),
            -int(section.get("importance_level", 2)),
            -section_words(section),
        ))
        return target_sections

    def _overflow_section_ids(
        self,
        sections: List[Dict[str, Any]],
        metrics: Dict[str, Any],
    ) -> List[str]:
        section_ids = [section.get("section_id") for section in sections if section.get("section_id")]
        matched = []
        for item in metrics.get("layout", {}).get("overflow_elements", []):
            element_id = str(item.get("id", ""))
            for section_id in section_ids:
                if element_id == section_id or element_id.startswith(f"{section_id}_"):
                    if section_id not in matched:
                        matched.append(section_id)
        return matched

    def _compress_for_rescue(self, section: Dict[str, Any], round_index: int = 0) -> bool:
        original = list(section.get("text_content", []))
        if not original:
            return False
        if round_index >= 2:
            max_bullets = 1
            target_words = 14
        else:
            max_bullets = 2
            target_words = min(18, max(14, self.max_words_per_bullet - 7))
        compressed = [self._trim_bullet(bullet, target_words) for bullet in original[:max_bullets]]
        if compressed == original:
            return False
        section["text_content"] = compressed
        section["repair_note"] = "compressed_for_layout_rescue"
        return True

    def _reduce_visuals_for_rescue(self, section: Dict[str, Any], round_index: int = 0) -> bool:
        changed = False
        for visual in section.get("visual_assets", []):
            if visual.get("is_key_visual"):
                continue
            old_scale = float(visual.get("scale_factor", visual.get("scale", 1.0)))
            if round_index >= 2:
                cap = 0.45
            elif str(visual.get("visual_id", "")).startswith("table_"):
                cap = 0.60
            else:
                cap = 0.72
            new_scale = min(old_scale, cap)
            if new_scale < old_scale:
                visual["scale_factor"] = round(new_scale, 3)
                changed = True
        if changed:
            section["repair_note"] = "visual_scale_reduced_for_layout_rescue"
        return changed

    def _remove_visual_for_rescue(self, section: Dict[str, Any]) -> bool:
        visuals = section.get("visual_assets", [])
        if not visuals:
            return False
        removable = [
            (index, visual)
            for index, visual in enumerate(visuals)
            if not visual.get("is_key_visual")
        ]
        if not removable:
            return False
        removable.sort(key=lambda item: (
            float(item[1].get("importance_score", item[1].get("priority", 0.5)) or 0.5),
            0 if str(item[1].get("visual_id", "")).startswith("table_") else 1,
        ))
        index, removed = removable[0]
        visuals.pop(index)
        section["repair_note"] = "visual_removed_for_layout_rescue"
        section.setdefault("removed_visuals_for_layout", []).append({
            "visual_id": removed.get("visual_id"),
            "visual_purpose": removed.get("visual_purpose"),
            "placement_rationale": removed.get("placement_rationale"),
        })
        return True

    def _can_remove_section(self, section: Dict[str, Any]) -> bool:
        if any(visual.get("is_key_visual") for visual in section.get("visual_assets", [])):
            return False
        if int(section.get("importance_level", 2)) <= 1:
            return False
        return float(section.get("importance_score", 0.5)) < 0.65 or int(section.get("importance_level", 2)) >= 3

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
        columns = [column for column, value in utilization.items() if float(value or 0.0) > 1.0]
        if columns:
            return columns
        overflow_columns = set()
        for item in metrics.get("layout", {}).get("overflow_elements", []):
            element_id = item.get("id", "")
            for column in COLUMNS:
                if column in element_id:
                    overflow_columns.add(column)
        return sorted(overflow_columns) or list(COLUMNS)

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

    def _metric_summary(self, metrics: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "overall_score": metrics.get("overall_score"),
            "layout_health": self._layout_health(metrics),
            "overflow_count": self._overflow_count(metrics),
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


