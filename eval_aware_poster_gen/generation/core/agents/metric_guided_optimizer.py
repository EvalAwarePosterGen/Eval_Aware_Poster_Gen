"""Metric-guided story-board optimizer for scientific posters."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

from eval_aware_poster_gen.generation.core.agents.eval_metrics import COLUMNS, ROLE_TARGET_COLUMNS, PosterMetricEvaluator, section_words, word_count
from eval_aware_poster_gen.generation.core.config.poster_config import load_config
from eval_aware_poster_gen.generation.core.state.poster_state import PosterState
from eval_aware_poster_gen.utils.logging_utils import log_agent_info, log_agent_success


class MetricGuidedLayoutOptimizer:
    """Generates candidate edits and keeps the highest scoring storyboard."""

    def __init__(self):
        self.name = "metric_guided_optimizer"
        self.config = load_config()
        self.eval_config = self.config.get("eval_aware", {})
        self.max_rounds = self.eval_config.get("optimizer", {}).get("max_rounds", 3)
        self.top_k = self.eval_config.get("optimizer", {}).get("top_k", 3)
        self.min_improvement = self.eval_config.get("optimizer", {}).get("min_improvement", 0.01)
        self.max_words_per_bullet = self.eval_config.get("max_words_per_bullet", 25)
        self.evaluator = PosterMetricEvaluator()

    def __call__(self, state: PosterState) -> PosterState:
        source_story = state.get("story_board")
        if not source_story:
            return state

        log_agent_info(self.name, "starting metric-guided candidate search")
        current_story = copy.deepcopy(source_story)
        trace: List[Dict[str, Any]] = []
        current_metrics = self.evaluator.evaluate(
            state,
            story_board=current_story,
            layout_data=state.get("initial_layout_data"),
            column_analysis=state.get("column_analysis"),
        )

        for round_index in range(self.max_rounds):
            candidates = self._generate_candidates(current_story, current_metrics, state)
            if not candidates:
                break

            scored = []
            for candidate in candidates:
                metrics = self.evaluator.evaluate(state, story_board=candidate["story_board"])
                scored.append({
                    "name": candidate["name"],
                    "action": candidate["action"],
                    "story_board": candidate["story_board"],
                    "metrics": metrics,
                })

            scored.sort(key=lambda item: item["metrics"]["overall_score"], reverse=True)
            top_candidates = scored[: self.top_k]
            best = top_candidates[0]
            improvement = best["metrics"]["overall_score"] - current_metrics["overall_score"]

            trace.append({
                "round": round_index + 1,
                "current_score": current_metrics["overall_score"],
                "top_candidates": [
                    {
                        "name": item["name"],
                        "action": item["action"],
                        "score": item["metrics"]["overall_score"],
                        "subscores": item["metrics"]["subscores"],
                    }
                    for item in top_candidates
                ],
                "selected": best["name"] if improvement >= self.min_improvement else "no_change",
                "improvement": round(improvement, 4),
            })

            if improvement < self.min_improvement:
                break

            current_story = best["story_board"]
            current_metrics = best["metrics"]

        current_story = self._normalize_story_order(current_story)
        final_metrics = self.evaluator.evaluate(state, story_board=current_story)

        state["optimized_story_board"] = current_story
        state["story_board"] = current_story
        state["metric_scores"] = final_metrics
        state["metric_optimizer_trace"] = trace
        state["current_agent"] = self.name
        self._save_outputs(state)

        log_agent_success(self.name, f"optimized storyboard score={final_metrics['overall_score']:.3f}")
        return state

    def _generate_candidates(
        self,
        story_board: Dict[str, Any],
        metrics: Dict[str, Any],
        state: PosterState,
    ) -> List[Dict[str, Any]]:
        candidates = []
        builders = [
            self._candidate_trim_dense_text,
            self._candidate_balance_columns,
            self._candidate_promote_reader_path,
            self._candidate_visual_coverage,
        ]
        for builder in builders:
            result = builder(story_board, metrics, state)
            if result:
                candidates.append(result)
        return candidates

    def _candidate_trim_dense_text(
        self,
        story_board: Dict[str, Any],
        metrics: Dict[str, Any],
        state: PosterState,
    ) -> Dict[str, Any]:
        candidate = copy.deepcopy(story_board)
        changed = []
        for section in self._sections(candidate):
            budget = section.get("layout_budget", {})
            max_bullets = int(budget.get("max_bullets", 4))
            max_words = int(budget.get("max_words_per_bullet", self.max_words_per_bullet))
            original = list(section.get("text_content", []))
            trimmed = [self._trim_bullet(text, max_words) for text in original[:max_bullets]]
            if trimmed != original:
                section["text_content"] = trimmed
                section["optimizer_note"] = "compressed_for_readability"
                changed.append(section.get("section_id", "unknown"))
        if not changed:
            return {}
        return {
            "name": "trim_dense_text",
            "action": {"type": "compress_sections", "section_ids": changed},
            "story_board": candidate,
        }

    def _candidate_balance_columns(
        self,
        story_board: Dict[str, Any],
        metrics: Dict[str, Any],
        state: PosterState,
    ) -> Dict[str, Any]:
        candidate = copy.deepcopy(story_board)
        sections = self._sections(candidate)
        loads = self._story_column_loads(sections)
        source_column = max(loads, key=loads.get)
        target_column = min(loads, key=loads.get)

        if loads[source_column] - loads[target_column] < 0.18:
            return {}

        movable = [
            section for section in sections
            if section.get("column_assignment") == source_column
            and self._is_movable(section, target_column)
        ]
        if not movable:
            return self._compress_column(candidate, source_column)

        movable.sort(key=lambda section: (
            abs(self._target_column_penalty(section, target_column)),
            float(section.get("importance_score", 0.5)),
            section_words(section),
        ))
        chosen = movable[0]
        old_column = chosen.get("column_assignment")
        chosen["column_assignment"] = target_column
        chosen["optimizer_note"] = f"moved_from_{old_column}_to_{target_column}_for_metric_balance"
        if "layout_budget" in chosen:
            chosen["layout_budget"]["target_column"] = target_column

        return {
            "name": "balance_columns",
            "action": {
                "type": "move_section",
                "section_id": chosen.get("section_id", "unknown"),
                "from": old_column,
                "to": target_column,
            },
            "story_board": candidate,
        }

    def _candidate_promote_reader_path(
        self,
        story_board: Dict[str, Any],
        metrics: Dict[str, Any],
        state: PosterState,
    ) -> Dict[str, Any]:
        candidate = copy.deepcopy(story_board)
        changed = []
        for section in self._sections(candidate):
            role = section.get("design_role")
            target_column = ROLE_TARGET_COLUMNS.get(role)
            if target_column and section.get("column_assignment") != target_column and self._is_movable(section, target_column):
                section["column_assignment"] = target_column
                changed.append({
                    "section_id": section.get("section_id", "unknown"),
                    "target_column": target_column,
                })
            if float(section.get("importance_score", 0.0)) >= 0.78:
                section["vertical_priority"] = "top"
                section["importance_level"] = 1

        candidate = self._normalize_story_order(candidate)
        if not changed:
            return {}
        return {
            "name": "promote_reader_path",
            "action": {"type": "align_roles_to_reader_path", "changes": changed},
            "story_board": candidate,
        }

    def _candidate_visual_coverage(
        self,
        story_board: Dict[str, Any],
        metrics: Dict[str, Any],
        state: PosterState,
    ) -> Dict[str, Any]:
        candidate = copy.deepcopy(story_board)
        sections = self._sections(candidate)
        visual_counts = {column: 0 for column in COLUMNS}
        for section in sections:
            visual_counts[section.get("column_assignment", "left")] += len(section.get("visual_assets", []))

        empty_columns = [column for column, count in visual_counts.items() if count == 0]
        if not empty_columns:
            return {}

        changes = []
        for target_column in empty_columns:
            visual_sections = [
                section for section in sections
                if len(section.get("visual_assets", [])) > 0
                and visual_counts.get(section.get("column_assignment", "left"), 0) > 1
                and self._is_movable(section, target_column)
            ]
            if not visual_sections:
                continue
            visual_sections.sort(key=lambda section: (
                self._target_column_penalty(section, target_column),
                -float(section.get("importance_score", 0.5)),
            ))
            chosen = visual_sections[0]
            old_column = chosen.get("column_assignment", "left")
            chosen["column_assignment"] = target_column
            visual_counts[old_column] -= len(chosen.get("visual_assets", []))
            visual_counts[target_column] += len(chosen.get("visual_assets", []))
            changes.append({
                "section_id": chosen.get("section_id", "unknown"),
                "from": old_column,
                "to": target_column,
            })

        if not changes:
            return {}
        return {
            "name": "visual_coverage",
            "action": {"type": "redistribute_visual_sections", "changes": changes},
            "story_board": candidate,
        }

    def _compress_column(self, story_board: Dict[str, Any], column: str) -> Dict[str, Any]:
        changed = []
        for section in self._sections(story_board):
            if section.get("column_assignment") != column:
                continue
            if float(section.get("importance_score", 0.5)) >= 0.9:
                continue
            original = list(section.get("text_content", []))
            max_bullets = min(len(original), 3)
            section["text_content"] = [self._trim_bullet(text, self.max_words_per_bullet - 4) for text in original[:max_bullets]]
            if section["text_content"] != original:
                changed.append(section.get("section_id", "unknown"))
        if not changed:
            return {}
        return {
            "name": "compress_overloaded_column",
            "action": {"type": "compress_column", "column": column, "section_ids": changed},
            "story_board": story_board,
        }

    def _story_column_loads(self, sections: List[Dict[str, Any]]) -> Dict[str, float]:
        loads = {column: 0.0 for column in COLUMNS}
        for section in sections:
            column = section.get("column_assignment", "left")
            visual_load = 0.12 * len(section.get("visual_assets", []))
            text_load = min(section_words(section) / 140.0, 0.55)
            title_load = 0.06
            loads[column] += title_load + text_load + visual_load
        max_load = max(loads.values()) if loads else 1.0
        return {column: value / max(max_load, 0.1) for column, value in loads.items()}

    def _is_movable(self, section: Dict[str, Any], target_column: str) -> bool:
        budget = section.get("layout_budget", {})
        if budget.get("allow_cross_column_move") is False and target_column != section.get("column_assignment"):
            return False
        if any(visual.get("is_key_visual") for visual in section.get("visual_assets", [])):
            return target_column == "middle"
        if float(section.get("importance_score", 0.5)) >= 0.92:
            return target_column == ROLE_TARGET_COLUMNS.get(section.get("design_role"), target_column)
        return True

    def _target_column_penalty(self, section: Dict[str, Any], target_column: str) -> float:
        expected = ROLE_TARGET_COLUMNS.get(section.get("design_role"))
        if expected == target_column:
            return 0.0
        if expected is None:
            return 0.15
        return 0.35

    def _normalize_story_order(self, story_board: Dict[str, Any]) -> Dict[str, Any]:
        candidate = copy.deepcopy(story_board)
        sections = candidate.get("spatial_content_plan", {}).get("sections", [])
        priority_rank = {"top": 0, "middle": 1, "bottom": 2}
        column_rank = {"left": 0, "middle": 1, "right": 2}
        sections.sort(key=lambda section: (
            column_rank.get(section.get("column_assignment", "left"), 0),
            priority_rank.get(section.get("vertical_priority", "middle"), 1),
            -float(section.get("importance_score", 0.5)),
            section.get("read_order_index", 999),
        ))
        return candidate

    def _sections(self, story_board: Dict[str, Any]) -> List[Dict[str, Any]]:
        return story_board.get("spatial_content_plan", {}).get("sections", [])

    def _trim_bullet(self, text: str, max_words: int) -> str:
        if word_count(text) <= max_words:
            return text
        bullet_prefix = ""
        stripped = text.strip()
        for prefix in ("•", "-", "*", "◦"):
            if stripped.startswith(prefix):
                bullet_prefix = prefix + " "
                stripped = stripped[len(prefix):].strip()
                break

        bold_label = ""
        match = re.match(r"(\*\*[^*]+\*\*:?)\s*(.*)", stripped)
        if match:
            bold_label = match.group(1) + " "
            stripped = match.group(2)

        words = stripped.split()
        keep = max(6, max_words - word_count(bold_label))
        trimmed = " ".join(words[:keep]).rstrip(" ,;:")
        return f"{bullet_prefix}{bold_label}{trimmed}"

    def _save_outputs(self, state: PosterState):
        output_dir = Path(state["output_dir"]) / "content"
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "metric_scores.json", "w", encoding="utf-8") as f:
            json.dump(state.get("metric_scores", {}), f, indent=2)
        with open(output_dir / "metric_optimizer_trace.json", "w", encoding="utf-8") as f:
            json.dump(state.get("metric_optimizer_trace", []), f, indent=2)
        with open(output_dir / "optimized_story_board.json", "w", encoding="utf-8") as f:
            json.dump(state.get("optimized_story_board", {}), f, indent=2)


