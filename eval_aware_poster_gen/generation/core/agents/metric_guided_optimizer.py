"""Metric-guided story-board optimizer for scientific posters."""

from __future__ import annotations

import copy
import json
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from eval_aware_poster_gen.generation.core.agents.eval_metrics import (
    COLUMNS,
    ROLE_TARGET_COLUMNS,
    PosterMetricEvaluator,
    section_words,
    word_count,
)
from eval_aware_poster_gen.generation.core.agents.layout_agent import LayoutAgent
from eval_aware_poster_gen.generation.core.config.poster_config import load_config
from eval_aware_poster_gen.generation.core.state.poster_state import PosterState
from eval_aware_poster_gen.utils.logging_utils import log_agent_info, log_agent_success, log_agent_warning


class MetricGuidedLayoutOptimizer:
    """Generates candidate edits and keeps the best exact-layout storyboard."""

    def __init__(self):
        self.name = "metric_guided_optimizer"
        self.config = load_config()
        self.eval_config = self.config.get("eval_aware", {})
        optimizer_config = self.eval_config.get("optimizer", {})
        self.max_rounds = optimizer_config.get("max_rounds", 3)
        self.top_k = optimizer_config.get("top_k", 3)
        self.beam_width = optimizer_config.get("beam_width", self.top_k)
        self.proxy_candidate_budget = optimizer_config.get("proxy_candidate_budget", 40)
        self.exact_candidate_budget = optimizer_config.get(
            "exact_candidate_budget", max(self.top_k * 4, 8)
        )
        self.min_improvement = optimizer_config.get("min_improvement", 0.002)
        self.max_words_per_bullet = self.eval_config.get("max_words_per_bullet", 25)
        self.max_content_drop = optimizer_config.get("max_content_drop", 0.02)
        self.max_reader_drop = optimizer_config.get("max_reader_drop", 0.03)
        self.allow_overflow_regression = optimizer_config.get(
            "allow_overflow_regression", False
        )
        self.allow_overlap_regression = optimizer_config.get(
            "allow_overlap_regression", False
        )
        # Anti-collapse gates: prevent the optimizer from over-trimming text.
        # These act as additional hard constraints beyond the metric score.
        self.min_word_retention = optimizer_config.get("min_word_retention", 0.92)
        self.min_bullet_retention = optimizer_config.get("min_bullet_retention", 0.85)
        self.min_section_bullet_retention = optimizer_config.get(
            "min_section_bullet_retention", 0.75
        )
        # Compression is only allowed when there is genuine overcrowding.
        self.compression_max_util = optimizer_config.get("compression_max_util", 0.98)
        self.compression_min_whitespace = optimizer_config.get(
            "compression_min_whitespace", 0.30
        )
        self.allow_visual_fill = optimizer_config.get("allow_visual_fill", True)
        self.visual_fill_min_whitespace = optimizer_config.get(
            "visual_fill_min_whitespace", 0.34
        )
        self.visual_fill_max_assets_per_section = int(
            optimizer_config.get("visual_fill_max_assets_per_section", 2)
        )
        self.prevent_visual_shrink_underfilled = optimizer_config.get(
            "prevent_visual_shrink_underfilled", True
        )
        self.visual_underfill_target_fraction = float(
            optimizer_config.get("visual_underfill_target_fraction", 0.70)
        )
        self.max_visual_area_drop_underfilled = float(
            optimizer_config.get("max_visual_area_drop_underfilled", 0.002)
        )
        self.enable_single_section_moves = optimizer_config.get(
            "enable_single_section_moves", True
        )
        self.enable_pairwise_swaps = optimizer_config.get(
            "enable_pairwise_swaps", True
        )
        self.enable_visual_scales = optimizer_config.get(
            "enable_visual_scales", True
        )
        self.enable_trim_dense_text = optimizer_config.get(
            "enable_trim_dense_text", True
        )
        self.enable_balance_columns = optimizer_config.get(
            "enable_balance_columns", True
        )
        self.enable_promote_reader_path = optimizer_config.get(
            "enable_promote_reader_path", True
        )
        self.enable_visual_coverage = optimizer_config.get(
            "enable_visual_coverage", True
        )
        self.enable_low_priority_compression = optimizer_config.get(
            "enable_low_priority_compression", True
        )
        self.evaluator = PosterMetricEvaluator()
        self.layout_agent = LayoutAgent()
        # Track source content volume for anti-collapse gate.
        self._source_word_count = 0
        self._source_bullet_count = 0
        self._source_section_bullet_counts: Dict[str, int] = {}

    def __call__(self, state: PosterState) -> PosterState:
        source_story = state.get("story_board")
        if not source_story:
            return state

        log_agent_info(self.name, "starting layout-simulated metric search")
        current_story = self._normalize_story_order(copy.deepcopy(source_story))

        # Snapshot source content volume for anti-collapse gates.
        self._snapshot_source_volume(current_story)

        trace: List[Dict[str, Any]] = []

        current_layout_state, current_metrics = self._simulate_layout(
            state, current_story, "round0_current"
        )
        if current_metrics is None:
            log_agent_warning(
                self.name,
                "exact layout simulation failed; falling back to existing layout metrics",
            )
            current_metrics = self.evaluator.evaluate(
                state,
                story_board=current_story,
                layout_data=state.get("initial_layout_data"),
                column_analysis=state.get("column_analysis"),
            )
            current_layout_state = None

        for round_index in range(self.max_rounds):
            raw_candidates = self._generate_candidates(
                current_story, current_metrics, state
            )
            candidates = self._dedupe_candidates(raw_candidates)[
                : self.proxy_candidate_budget
            ]
            if not candidates:
                break

            proxy_ranked = self._rank_proxy_candidates(state, candidates)
            exact_inputs = proxy_ranked[: self.exact_candidate_budget]
            exact_scored = []

            for candidate_index, candidate in enumerate(exact_inputs, start=1):
                label = (
                    f"round{round_index + 1}_cand{candidate_index}_{candidate['name']}"
                )
                candidate_state, metrics = self._simulate_layout(
                    state, candidate["story_board"], label
                )
                if metrics is None:
                    exact_scored.append(
                        {
                            **candidate,
                            "metrics": None,
                            "score": 0.0,
                            "score_delta": -999.0,
                            "accepted_by_hard_gates": False,
                            "reject_reason": "layout_simulation_failed",
                        }
                    )
                    continue

                gate_ok, reject_reason = self._passes_hard_gates(
                    current_metrics, metrics, candidate["story_board"]
                )
                score_delta = (
                    metrics["overall_score"] - current_metrics["overall_score"]
                )
                exact_scored.append(
                    {
                        **candidate,
                        "candidate_state": candidate_state,
                        "metrics": metrics,
                        "score": metrics["overall_score"],
                        "score_delta": round(score_delta, 4),
                        "accepted_by_hard_gates": gate_ok,
                        "reject_reason": reject_reason,
                    }
                )

            viable = [
                item for item in exact_scored if item["accepted_by_hard_gates"]
            ]
            viable.sort(key=lambda item: item["score"], reverse=True)
            trace_candidates = sorted(
                exact_scored, key=lambda item: item["score"], reverse=True
            )
            best = viable[0] if viable else None
            best_delta = best["score_delta"] if best else -999.0
            accept_best = bool(best and best_delta >= self.min_improvement)
            selected_name = best["name"] if accept_best else "no_change"

            trace.append(
                {
                    "round": round_index + 1,
                    "current_score": current_metrics["overall_score"],
                    "current_layout": self._metric_summary(current_metrics),
                    "generated_candidates": len(raw_candidates),
                    "deduped_candidates": len(candidates),
                    "exact_evaluated": len(exact_scored),
                    "top_candidates": [
                        self._trace_candidate(item)
                        for item in trace_candidates[: self.beam_width]
                    ],
                    "selected": selected_name,
                    "accept_reason": (
                        "overall_score_improvement" if accept_best else "below_threshold"
                    ),
                    "score_delta": round(best_delta, 4) if best else None,
                }
            )

            if not accept_best:
                break

            current_story = self._normalize_story_order(best["story_board"])
            current_metrics = best["metrics"]
            current_layout_state = best.get("candidate_state")

        current_story = self._normalize_story_order(current_story)
        if current_layout_state is not None:
            final_metrics = self.evaluator.evaluate(current_layout_state)
        else:
            final_metrics = self.evaluator.evaluate(
                state, story_board=current_story
            )

        state["optimized_story_board"] = current_story
        state["story_board"] = current_story
        state["metric_scores"] = final_metrics
        state["metric_optimizer_trace"] = trace
        state["current_agent"] = self.name
        self._save_outputs(state)

        log_agent_success(
            self.name,
            f"optimized storyboard score={final_metrics['overall_score']:.3f}",
        )
        return state

    # ------------------------------------------------------------------
    # Source volume snapshot (for anti-collapse gates)
    # ------------------------------------------------------------------

    def _snapshot_source_volume(self, story_board: Dict[str, Any]) -> None:
        """Remember the source storyboard content volume before optimization."""
        sections = self._sections(story_board)
        self._source_word_count = sum(section_words(s) for s in sections)
        self._source_bullet_count = sum(
            len(s.get("text_content", [])) for s in sections
        )
        self._source_section_bullet_counts = {
            s.get("section_id", f"sec_{i}"): len(s.get("text_content", []))
            for i, s in enumerate(sections)
        }

    def _compute_content_volume(
        self, story_board: Dict[str, Any]
    ) -> Tuple[int, int, Dict[str, int]]:
        """Return (total_words, total_bullets, {section_id: bullet_count})."""
        sections = self._sections(story_board)
        total_words = sum(section_words(s) for s in sections)
        total_bullets = sum(len(s.get("text_content", [])) for s in sections)
        per_section = {
            s.get("section_id", f"sec_{i}"): len(s.get("text_content", []))
            for i, s in enumerate(sections)
        }
        return total_words, total_bullets, per_section

    # ------------------------------------------------------------------
    # Candidate generation
    # ------------------------------------------------------------------

    def _generate_candidates(
        self,
        story_board: Dict[str, Any],
        metrics: Dict[str, Any],
        state: PosterState,
    ) -> List[Dict[str, Any]]:
        candidates: List[Dict[str, Any]] = []
        builders = []
        if self.enable_trim_dense_text:
            builders.append(self._candidate_trim_dense_text)
        if self.enable_balance_columns:
            builders.append(self._candidate_balance_columns)
        if self.enable_promote_reader_path:
            builders.append(self._candidate_promote_reader_path)
        if self.enable_visual_coverage:
            builders.append(self._candidate_visual_coverage)
        for builder in builders:
            result = builder(story_board, metrics, state)
            if result:
                candidates.append(result)

        if self.enable_single_section_moves:
            candidates.extend(self._candidate_single_section_moves(story_board))
        if self.enable_pairwise_swaps:
            candidates.extend(self._candidate_pairwise_swaps(story_board))
        candidates.extend(self._candidate_add_unused_visuals(story_board, metrics, state))
        if self.enable_visual_scales:
            candidates.extend(self._candidate_visual_scales(story_board, metrics))

        # Compression candidates are only generated when there is genuine
        # overcrowding — prevents the optimizer from trimming text in
        # posters that already have enough whitespace.
        layout = metrics.get("layout", {})
        util_values = layout.get("column_utilization", {}).values()
        max_util = max(util_values) if util_values else 0.0
        design = metrics.get("design", {})
        whitespace = design.get("whitespace_ratio", 0.5)
        if (
            self.enable_low_priority_compression
            and (max_util > self.compression_max_util or whitespace < self.compression_min_whitespace)
        ):
            candidates.extend(
                self._candidate_low_priority_compression(story_board)
            )

        return [c for c in candidates if c.get("story_board")]

    def _candidate_trim_dense_text(
        self,
        story_board: Dict[str, Any],
        metrics: Dict[str, Any],
        state: PosterState,
    ) -> Dict[str, Any]:
        if not self._allow_text_compression(metrics, story_board):
            return {}

        candidate = copy.deepcopy(story_board)
        changed = []
        for section in self._sections(candidate):
            budget = section.get("layout_budget", {})
            max_bullets = int(budget.get("max_bullets", 4))
            max_words = int(
                budget.get("max_words_per_bullet", self.max_words_per_bullet)
            )
            original = list(section.get("text_content", []))
            trimmed = [
                self._trim_bullet(text, max_words) for text in original[:max_bullets]
            ]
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
            section
            for section in sections
            if section.get("column_assignment") == source_column
            and self._is_movable(section, target_column)
        ]
        if not movable:
            return self._compress_column(candidate, source_column, metrics)

        movable.sort(
            key=lambda section: (
                abs(self._target_column_penalty(section, target_column)),
                float(section.get("importance_score", 0.5)),
                section_words(section),
            )
        )
        chosen = movable[0]
        old_column = chosen.get("column_assignment")
        chosen["column_assignment"] = target_column
        chosen["optimizer_note"] = (
            f"moved_from_{old_column}_to_{target_column}_for_metric_balance"
        )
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
            if (
                target_column
                and section.get("column_assignment") != target_column
                and self._is_movable(section, target_column)
            ):
                section["column_assignment"] = target_column
                changed.append(
                    {
                        "section_id": section.get("section_id", "unknown"),
                        "target_column": target_column,
                    }
                )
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
            visual_counts[section.get("column_assignment", "left")] += len(
                section.get("visual_assets", [])
            )

        empty_columns = [
            column for column, count in visual_counts.items() if count == 0
        ]
        if not empty_columns:
            return {}

        changes = []
        for target_column in empty_columns:
            visual_sections = [
                section
                for section in sections
                if len(section.get("visual_assets", [])) > 0
                and visual_counts.get(
                    section.get("column_assignment", "left"), 0
                )
                > 1
                and self._is_movable(section, target_column)
            ]
            if not visual_sections:
                continue
            visual_sections.sort(
                key=lambda section: (
                    self._target_column_penalty(section, target_column),
                    -float(section.get("importance_score", 0.5)),
                )
            )
            chosen = visual_sections[0]
            old_column = chosen.get("column_assignment", "left")
            chosen["column_assignment"] = target_column
            visual_counts[old_column] -= len(chosen.get("visual_assets", []))
            visual_counts[target_column] += len(
                chosen.get("visual_assets", [])
            )
            changes.append(
                {
                    "section_id": chosen.get("section_id", "unknown"),
                    "from": old_column,
                    "to": target_column,
                }
            )

        if not changes:
            return {}
        return {
            "name": "visual_coverage",
            "action": {
                "type": "redistribute_visual_sections",
                "changes": changes,
            },
            "story_board": candidate,
        }

    # ------------------------------------------------------------------
    # New candidate types (from optimizer branch, with fixes)
    # ------------------------------------------------------------------

    def _candidate_single_section_moves(
        self, story_board: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        candidates = []
        for section in self._sections(story_board):
            old_column = section.get("column_assignment", "left")
            section_id = section.get("section_id", "unknown")
            for target_column in COLUMNS:
                if target_column == old_column or not self._is_movable(
                    section, target_column
                ):
                    continue
                candidate = copy.deepcopy(story_board)
                target = self._find_section(candidate, section_id)
                if not target:
                    continue
                target["column_assignment"] = target_column
                target["optimizer_note"] = (
                    f"exact_sim_move_from_{old_column}_to_{target_column}"
                )
                if "layout_budget" in target:
                    target["layout_budget"]["target_column"] = target_column
                candidates.append(
                    {
                        "name": f"move_{section_id}_to_{target_column}",
                        "action": {
                            "type": "move_section",
                            "section_id": section_id,
                            "from": old_column,
                            "to": target_column,
                        },
                        "story_board": self._normalize_story_order(candidate),
                    }
                )
        return candidates

    def _candidate_pairwise_swaps(
        self, story_board: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        candidates = []
        sections = self._sections(story_board)
        for first_index, first in enumerate(sections):
            first_column = first.get("column_assignment", "left")
            first_id = first.get("section_id", "unknown")
            for second in sections[first_index + 1 :]:
                second_column = second.get("column_assignment", "left")
                second_id = second.get("section_id", "unknown")
                if first_column == second_column:
                    continue
                if not (
                    self._is_movable(first, second_column)
                    and self._is_movable(second, first_column)
                ):
                    continue
                candidate = copy.deepcopy(story_board)
                candidate_first = self._find_section(candidate, first_id)
                candidate_second = self._find_section(candidate, second_id)
                if not candidate_first or not candidate_second:
                    continue
                candidate_first["column_assignment"] = second_column
                candidate_second["column_assignment"] = first_column
                candidate_first["optimizer_note"] = (
                    f"exact_sim_swap_with_{second_id}"
                )
                candidate_second["optimizer_note"] = (
                    f"exact_sim_swap_with_{first_id}"
                )
                candidates.append(
                    {
                        "name": f"swap_{first_id}_{second_id}",
                        "action": {
                            "type": "swap_sections",
                            "section_ids": [first_id, second_id],
                        },
                        "story_board": self._normalize_story_order(candidate),
                    }
                )
        return candidates

    def _candidate_add_unused_visuals(
        self,
        story_board: Dict[str, Any],
        metrics: Dict[str, Any],
        state: PosterState,
    ) -> List[Dict[str, Any]]:
        if not self.allow_visual_fill:
            return []

        design = metrics.get("design", {}) if metrics else {}
        whitespace = float(design.get("whitespace_ratio", 0.0))
        visual_ratio = float(design.get("visual_area_ratio", 0.0))
        target_visual = float(self.eval_config.get("target_visual_area_ratio", 0.40))
        if whitespace < self.visual_fill_min_whitespace or visual_ratio >= target_visual:
            return []

        used = {
            visual.get("visual_id")
            for section in self._sections(story_board)
            for visual in section.get("visual_assets", [])
            if visual.get("visual_id")
        }
        candidates = []
        for visual_id, role in self._unused_visual_fill_order(state, used):
            target_sections = self._visual_fill_target_sections(story_board, role)
            for section in target_sections:
                section_id = section.get("section_id", "unknown")
                if len(section.get("visual_assets", [])) >= self.visual_fill_max_assets_per_section:
                    continue
                candidate = copy.deepcopy(story_board)
                target = self._find_section(candidate, section_id)
                if not target:
                    continue
                target.setdefault("visual_assets", []).append({
                    "visual_id": visual_id,
                    "visual_purpose": self._visual_fill_purpose(role),
                    "placement_rationale": (
                        "Added by metric optimizer only because the visual supports "
                        "an already selected content or evidence section."
                    ),
                    "optimizer_added": True,
                    "visual_role": role,
                })
                target["optimizer_note"] = f"added_unused_visual_{visual_id}_for_fill"
                candidates.append({
                    "name": f"add_visual_{visual_id}_to_{section_id}",
                    "action": {
                        "type": "add_visual",
                        "section_id": section_id,
                        "visual_id": visual_id,
                        "visual_role": role,
                    },
                    "story_board": candidate,
                })
        return candidates

    def _unused_visual_fill_order(
        self, state: PosterState, used: set
    ) -> List[Tuple[str, str]]:
        classified = state.get("classified_visuals") or {}
        rejected_ids = self._rejected_visual_ids(state)
        ordered_roles = [
            "main_results",
            "comparative_results",
            "method_workflow",
            "problem_illustration",
            "supporting",
        ]
        pairs: List[Tuple[str, str]] = []
        for role in ordered_roles:
            for visual_id in classified.get(role, []) or []:
                if visual_id and visual_id not in used and visual_id not in rejected_ids:
                    pairs.append((visual_id, role))
        # Include any valid assets omitted by the classifier, after classified
        # assets, so visual fill stays evidence-first but robust.
        valid_ids = [f"figure_{key}" for key in (state.get("images") or {}).keys()]
        valid_ids.extend(f"table_{key}" for key in (state.get("tables") or {}).keys())
        seen = {visual_id for visual_id, _ in pairs} | set(used)
        for visual_id in valid_ids:
            if visual_id not in seen and visual_id not in rejected_ids:
                fallback_role = "main_results" if visual_id.startswith("table_") else "supporting"
                pairs.append((visual_id, fallback_role))
        return pairs

    @staticmethod
    def _rejected_visual_ids(state: PosterState) -> set:
        report = state.get("visual_grounding_filter_report") or {}
        values = report.get("rejected_visual_ids") or []
        return {str(value) for value in values if value}

    def _visual_fill_target_sections(
        self, story_board: Dict[str, Any], role: str
    ) -> List[Dict[str, Any]]:
        sections = self._sections(story_board)

        def text(section: Dict[str, Any]) -> str:
            return " ".join([
                str(section.get("section_title", "")),
                str(section.get("content_type", "")),
                str(section.get("column_assignment", "")),
                str(section.get("section_id", "")),
            ]).lower()

        if role in {"main_results", "comparative_results"}:
            preferred = [
                section for section in sections
                if (
                    section.get("column_assignment") == "right"
                    or "result" in text(section)
                    or "performance" in text(section)
                    or "comparison" in text(section)
                    or "analysis" in text(section)
                )
            ]
        elif role in {"method_workflow", "key_visual"}:
            preferred = [
                section for section in sections
                if (
                    section.get("column_assignment") == "middle"
                    or "method" in text(section)
                    or "approach" in text(section)
                    or "work" in text(section)
                )
            ]
        elif role == "problem_illustration":
            preferred = [
                section for section in sections
                if (
                    section.get("column_assignment") == "left"
                    or "problem" in text(section)
                    or "motivation" in text(section)
                    or "related" in text(section)
                )
            ]
        else:
            preferred = sections

        content_supported = [
            section for section in preferred
            if section.get("source_evidence")
            or section.get("answers_reader_goals")
            or section.get("design_role") in {"problem", "method", "result", "impact"}
        ]
        preferred = content_supported or preferred

        preferred.sort(
            key=lambda section: (
                len(section.get("visual_assets", [])),
                0 if section.get("column_assignment") in {"right", "middle"} else 1,
                section.get("section_id", ""),
            )
        )
        return preferred

    @staticmethod
    def _visual_fill_purpose(role: str) -> str:
        return {
            "main_results": "Additional result evidence to improve visual coverage and reduce unused space.",
            "comparative_results": "Comparative result evidence to clarify robustness or ablation findings.",
            "method_workflow": "Additional method/workflow evidence to support the technical explanation.",
            "problem_illustration": "Additional context visual to support the problem framing.",
        }.get(role, "Additional paper visual selected to improve evidence coverage.")

    def _candidate_visual_scales(
        self, story_board: Dict[str, Any], metrics: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        candidates = []
        design = metrics.get("design", {}) if metrics else {}
        target_visual = float(self.eval_config.get("target_visual_area_ratio", 0.40))
        visual_ratio = float(design.get("visual_area_ratio", 0.0))
        allow_downscale = (
            not self.prevent_visual_shrink_underfilled
            or visual_ratio >= target_visual * self.visual_underfill_target_fraction
        )
        if not allow_downscale:
            return candidates
        for section in self._sections(story_board):
            section_id = section.get("section_id", "unknown")
            visuals = section.get("visual_assets", [])
            if not visuals:
                continue
            for scale in (0.9, 0.8, 0.7):
                candidate = copy.deepcopy(story_board)
                target = self._find_section(candidate, section_id)
                if not target:
                    continue
                changed = False
                for visual in target.get("visual_assets", []):
                    if visual.get("is_key_visual") and scale < 0.9:
                        continue
                    # FIXED: use scale_factor — the field layout_agent and
                    # renderer actually read (optimizer_scale was never consumed).
                    visual["scale_factor"] = round(
                        float(visual.get("scale_factor", 1.0)) * scale, 3
                    )
                    changed = True
                if changed:
                    candidates.append(
                        {
                            "name": f"scale_visuals_{section_id}_{scale}",
                            "action": {
                                "type": "scale_visuals",
                                "section_id": section_id,
                                "scale": scale,
                            },
                            "story_board": candidate,
                        }
                    )
        return candidates

    def _candidate_low_priority_compression(
        self, story_board: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        candidates = []
        for section in self._sections(story_board):
            importance = float(section.get("importance_score", 0.5))
            bullets = list(section.get("text_content", []))
            if importance >= 0.78 or len(bullets) <= 2:
                continue
            section_id = section.get("section_id", "unknown")
            candidate = copy.deepcopy(story_board)
            target = self._find_section(candidate, section_id)
            if not target:
                continue
            target["text_content"] = [
                self._trim_bullet(text, max(10, self.max_words_per_bullet - 5))
                for text in bullets[:2]
            ]
            target["optimizer_note"] = "low_priority_text_compressed_for_layout"
            if target["text_content"] != bullets:
                candidates.append(
                    {
                        "name": f"compress_low_priority_{section_id}",
                        "action": {
                            "type": "compress_section",
                            "section_id": section_id,
                            "max_bullets": 2,
                        },
                        "story_board": candidate,
                    }
                )
        return candidates

    # ------------------------------------------------------------------
    # Proxy ranking, exact layout simulation, hard gates
    # ------------------------------------------------------------------

    def _rank_proxy_candidates(
        self, state: PosterState, candidates: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        ranked = []
        for candidate in candidates:
            story_board = candidate["story_board"]
            proxy_metrics = self.evaluator.evaluate(
                state, story_board=story_board
            )
            load_summary = self._story_column_loads(self._sections(story_board))
            load_gap = (
                max(load_summary.values()) - min(load_summary.values())
                if load_summary
                else 0.0
            )
            target_error = (
                sum(abs(value - 0.9) for value in load_summary.values())
                / max(len(load_summary), 1)
            )
            proxy_score = (
                proxy_metrics["overall_score"]
                - 0.05 * load_gap
                - 0.03 * target_error
            )
            ranked.append(
                {
                    **candidate,
                    "proxy_score": round(proxy_score, 4),
                    "proxy_metrics": proxy_metrics,
                }
            )
        ranked.sort(key=lambda item: item["proxy_score"], reverse=True)
        return ranked

    def _simulate_layout(
        self,
        state: PosterState,
        story_board: Dict[str, Any],
        label: str,
    ) -> Tuple[Optional[PosterState], Optional[Dict[str, Any]]]:
        """Run LayoutAgent in 'final' mode on a candidate storyboard.

        The simulation happens on a deep-copied state and writes any mandatory
        LayoutAgent JSON side effects to a temporary directory, not to the real
        experiment output tree.
        """
        candidate_state = copy.deepcopy(state)
        candidate_state["story_board"] = story_board
        candidate_state["optimized_story_board"] = story_board
        candidate_state["errors"] = []
        try:
            with tempfile.TemporaryDirectory(prefix=f"eapg_optimizer_{self._safe_label(label)}_") as tmp_dir:
                candidate_state["output_dir"] = tmp_dir
                self.layout_agent(candidate_state, mode="final")
                if candidate_state.get("errors"):
                    return candidate_state, None
                metrics = self.evaluator.evaluate(candidate_state)
                return candidate_state, metrics
        except Exception as exc:
            log_agent_warning(
                self.name, f"layout simulation failed for {label}: {exc}"
            )
            return candidate_state, None

    def _passes_hard_gates(
        self,
        current: Dict[str, Any],
        candidate: Dict[str, Any],
        candidate_story: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, str]:
        """Check all hard constraints on candidate acceptance.

        Gate order:
        1. No overflow regression (unless allow_overflow_regression is True)
        2. No overlap regression (unless allow_overlap_regression is True)
        3. Content fidelity must not drop more than max_content_drop
        4. Reader coverage must not drop more than max_reader_drop
        5. Content volume must stay above min_word_retention (anti-collapse)
        """
        current_layout = current.get("layout", {})
        candidate_layout = candidate.get("layout", {})
        if not self.allow_overflow_regression and candidate_layout.get(
            "overflow_count", 0
        ) > current_layout.get("overflow_count", 0):
            return False, "overflow_regression"
        if not self.allow_overlap_regression and candidate_layout.get(
            "overlap_count", 0
        ) > current_layout.get("overlap_count", 0):
            return False, "overlap_regression"

        current_sub = current.get("subscores", {})
        candidate_sub = candidate.get("subscores", {})
        if (
            current_sub.get("content_fidelity", 0)
            - candidate_sub.get("content_fidelity", 0)
            > self.max_content_drop
        ):
            return False, "content_fidelity_drop"
        if (
            current_sub.get("paperquiz_coverage", 0)
            - candidate_sub.get("paperquiz_coverage", 0)
            > self.max_reader_drop
        ):
            return False, "reader_coverage_drop"

        if self.prevent_visual_shrink_underfilled:
            current_design = current.get("design", {})
            candidate_design = candidate.get("design", {})
            target_visual = float(self.eval_config.get("target_visual_area_ratio", 0.40))
            current_visual = float(current_design.get("visual_area_ratio", 0.0))
            candidate_visual = float(candidate_design.get("visual_area_ratio", 0.0))
            if (
                current_visual < target_visual * self.visual_underfill_target_fraction
                and candidate_visual < current_visual - self.max_visual_area_drop_underfilled
            ):
                return False, "visual_area_drop_on_underfilled_poster"

        # Anti-collapse gate: total word count must not drop below threshold.
        if self._source_word_count > 0 and candidate_story is not None:
            cand_words, cand_bullets, cand_section_bullets = (
                self._compute_content_volume(candidate_story)
            )
            if (
                cand_words
                < self._source_word_count * self.min_word_retention
            ):
                return False, "content_volume_drop_below_min_word_retention"
            if (
                cand_bullets
                < self._source_bullet_count * self.min_bullet_retention
            ):
                return False, "content_volume_drop_below_min_bullet_retention"
            # Per-section floor
            for sec_id, orig_count in self._source_section_bullet_counts.items():
                new_count = cand_section_bullets.get(sec_id, 0)
                if new_count < orig_count * self.min_section_bullet_retention:
                    return (
                        False,
                        f"section_bullet_drop_{sec_id}",
                    )

        return True, "ok"

    # ------------------------------------------------------------------
    # Trace helpers
    # ------------------------------------------------------------------

    def _trace_candidate(self, item: Dict[str, Any]) -> Dict[str, Any]:
        metrics = item.get("metrics")
        return {
            "name": item.get("name"),
            "action": item.get("action"),
            "proxy_score": item.get("proxy_score"),
            "score": metrics.get("overall_score") if metrics else None,
            "score_delta": item.get("score_delta"),
            "accepted_by_hard_gates": item.get("accepted_by_hard_gates", False),
            "reject_reason": item.get("reject_reason"),
            "layout": self._metric_summary(metrics) if metrics else {},
        }

    def _metric_summary(
        self, metrics: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        if not metrics:
            return {}
        layout = metrics.get("layout", {})
        subscores = metrics.get("subscores", {})
        return {
            "overall_score": metrics.get("overall_score"),
            "layout_health": subscores.get("layout_health"),
            "paperquiz_coverage": subscores.get("paperquiz_coverage"),
            "readability": subscores.get("readability"),
            "aesthetic_proxy": subscores.get("aesthetic_proxy"),
            "overflow_count": layout.get("overflow_count"),
            "overlap_count": layout.get("overlap_count"),
            "column_balance_gap": layout.get("column_balance_gap"),
            "target_utilization_error": layout.get("target_utilization_error"),
            "column_utilization": layout.get("column_utilization", {}),
        }

    # ------------------------------------------------------------------
    # Utility methods
    # ------------------------------------------------------------------

    def _dedupe_candidates(
        self, candidates: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        seen = set()
        deduped = []
        for candidate in candidates:
            story_board = candidate.get("story_board")
            if not story_board:
                continue
            key = json.dumps(
                story_board.get("spatial_content_plan", {}).get("sections", []),
                sort_keys=True,
                ensure_ascii=False,
            )
            if key in seen:
                continue
            seen.add(key)
            deduped.append(candidate)
        return deduped

    def _compress_column(
        self,
        story_board: Dict[str, Any],
        column: str,
        metrics: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Compress sections in an overloaded column.

        Only fires when the column is genuinely overcrowded (util > threshold
        or whitespace below minimum).
        """
        # Gate: skip compression unless the column is actually overcrowded.
        if metrics:
            layout = metrics.get("layout", {})
            col_util = layout.get("column_utilization", {}).get(column, 0.0)
            design = metrics.get("design", {})
            whitespace = design.get("whitespace_ratio", 0.5)
            if (
                col_util <= self.compression_max_util
                and whitespace >= self.compression_min_whitespace
            ):
                return {}

        changed = []
        for section in self._sections(story_board):
            if section.get("column_assignment") != column:
                continue
            if float(section.get("importance_score", 0.5)) >= 0.9:
                continue
            original = list(section.get("text_content", []))
            max_bullets = min(len(original), 3)
            section["text_content"] = [
                self._trim_bullet(text, self.max_words_per_bullet - 4)
                for text in original[:max_bullets]
            ]
            if section["text_content"] != original:
                changed.append(section.get("section_id", "unknown"))
        if not changed:
            return {}
        return {
            "name": "compress_overloaded_column",
            "action": {
                "type": "compress_column",
                "column": column,
                "section_ids": changed,
            },
            "story_board": story_board,
        }

    def _allow_text_compression(
        self, metrics: Dict[str, Any], story_board: Dict[str, Any]
    ) -> bool:
        """Only propose text trimming when text is genuinely causing risk.

        Readability is partly a content-volume proxy here: trimming text often
        improves the score while making the poster visually sparse. Keep this
        candidate available for real overflow/density problems, but do not let
        it compete on already-underfilled layouts.
        """
        layout = metrics.get("layout", {}) if metrics else {}
        design = metrics.get("design", {}) if metrics else {}
        if layout.get("overflow_count", 0) > 0 or layout.get("overlap_count", 0) > 0:
            return True
        util_values = list((layout.get("column_utilization") or {}).values())
        if util_values and max(util_values) > self.compression_max_util:
            return True
        if design.get("whitespace_ratio", 1.0) < self.compression_min_whitespace:
            return True

        # Allow cleanup of truly excessive bullets even without geometric
        # pressure; this handles pathological text while preventing routine
        # 25-word trimming from creating bottom whitespace.
        extreme_limit = int(self.max_words_per_bullet * 1.5)
        return any(
            word_count(text) > extreme_limit
            for section in self._sections(story_board)
            for text in section.get("text_content", [])
        )

    def _story_column_loads(
        self, sections: List[Dict[str, Any]]
    ) -> Dict[str, float]:
        loads = {column: 0.0 for column in COLUMNS}
        for section in sections:
            column = section.get("column_assignment", "left")
            visual_load = 0.12 * len(section.get("visual_assets", []))
            text_load = min(section_words(section) / 140.0, 0.55)
            title_load = 0.06
            loads[column] += title_load + text_load + visual_load
        max_load = max(loads.values()) if loads else 1.0
        return {
            column: value / max(max_load, 0.1)
            for column, value in loads.items()
        }

    def _is_movable(
        self, section: Dict[str, Any], target_column: str
    ) -> bool:
        budget = section.get("layout_budget", {})
        if (
            budget.get("allow_cross_column_move") is False
            and target_column != section.get("column_assignment")
        ):
            return False
        if any(
            visual.get("is_key_visual")
            for visual in section.get("visual_assets", [])
        ):
            return target_column == "middle"
        if float(section.get("importance_score", 0.5)) >= 0.92:
            return target_column == ROLE_TARGET_COLUMNS.get(
                section.get("design_role"), target_column
            )
        return True

    def _target_column_penalty(
        self, section: Dict[str, Any], target_column: str
    ) -> float:
        expected = ROLE_TARGET_COLUMNS.get(section.get("design_role"))
        if expected == target_column:
            return 0.0
        if expected is None:
            return 0.15
        return 0.35

    def _normalize_story_order(
        self, story_board: Dict[str, Any]
    ) -> Dict[str, Any]:
        candidate = copy.deepcopy(story_board)
        sections = candidate.get("spatial_content_plan", {}).get("sections", [])
        priority_rank = {"top": 0, "middle": 1, "bottom": 2}
        column_rank = {"left": 0, "middle": 1, "right": 2}
        sections.sort(
            key=lambda section: (
                column_rank.get(
                    section.get("column_assignment", "left"), 0
                ),
                priority_rank.get(
                    section.get("vertical_priority", "middle"), 1
                ),
                -float(section.get("importance_score", 0.5)),
                section.get("read_order_index", 999),
            )
        )
        return candidate

    def _sections(
        self, story_board: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        return (
            story_board.get("spatial_content_plan", {}).get("sections", [])
        )

    def _find_section(
        self, story_board: Dict[str, Any], section_id: str
    ) -> Optional[Dict[str, Any]]:
        for section in self._sections(story_board):
            if section.get("section_id") == section_id:
                return section
        return None

    def _trim_bullet(self, text: str, max_words: int) -> str:
        dangling_words = {
            "and", "or", "but", "with", "within", "without", "to", "for",
            "of", "in", "on", "at", "by", "from", "as", "using", "than",
            "while", "through", "under", "over", "the", "a", "an", "this",
            "that", "these", "those", "such", "same",
        }
        original_words = (text or "").split()
        if (
            word_count(text) <= max_words
            and not (
                original_words
                and original_words[-1].strip(" ,;:()[]{}\"'").lower() in dangling_words
            )
        ):
            return text
        bullet_prefix = ""
        stripped = text.strip()
        for prefix in ("•", "-", "*", "◦"):
            if stripped.startswith(prefix):
                bullet_prefix = prefix + " "
                stripped = stripped[len(prefix) :].strip()
                break

        bold_label = ""
        match = re.match(r"(\*\*[^*]+\*\*:?)\s*(.*)", stripped)
        if match:
            bold_label = match.group(1) + " "
            stripped = match.group(2)

        words = stripped.split()
        keep = max(6, max_words - word_count(bold_label))
        kept = words[:keep]
        while kept and kept[-1].strip(" ,;:()[]{}\"'").lower() in dangling_words:
            kept.pop()
        trimmed = " ".join(kept).rstrip(" ,;:")
        if trimmed and not re.search(r"[.!?]\)?[\"']?$", trimmed):
            trimmed += "."
        return f"{bullet_prefix}{bold_label}{trimmed}"

    def _safe_label(self, label: str) -> str:
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", label)[:120]

    def _save_outputs(self, state: PosterState):
        output_dir = Path(state["output_dir"]) / "content"
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(
            output_dir / "metric_scores.json", "w", encoding="utf-8"
        ) as f:
            json.dump(state.get("metric_scores", {}), f, indent=2)
        with open(
            output_dir / "metric_optimizer_trace.json", "w", encoding="utf-8"
        ) as f:
            json.dump(state.get("metric_optimizer_trace", []), f, indent=2)
        with open(
            output_dir / "optimized_story_board.json", "w", encoding="utf-8"
        ) as f:
            json.dump(state.get("optimized_story_board", {}), f, indent=2)
