"""Reader-simulation state enrichment for poster story boards."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

from eval_aware_poster_gen.reader_pass_rubric import reader_pass_trace
from eval_aware_poster_gen.generation.core.agents.eval_metrics import ROLE_TARGET_COLUMNS, word_count
from eval_aware_poster_gen.generation.core.config.poster_config import load_config
from eval_aware_poster_gen.generation.core.state.poster_state import PosterState
from eval_aware_poster_gen.utils.logging_utils import log_agent_info, log_agent_success, log_agent_warning


class ReaderSimulationStateAgent:
    """Adds source grounding and reader-facing design metadata to sections."""

    def __init__(self):
        self.name = "reader_simulation_state"
        self.config = load_config()
        self.eval_config = self.config.get("eval_aware", {})
        self.max_words_per_bullet = self.eval_config.get("max_words_per_bullet", 25)

    def __call__(self, state: PosterState) -> PosterState:
        story_board = state.get("story_board")
        if not story_board:
            log_agent_warning(self.name, "missing story_board; skipping reader state")
            return state

        if (state.get("eval_aware_options") or {}).get("disable_reader_state_agent"):
            log_agent_info(self.name, "reader simulation state disabled for ablation")
            return self._skip_for_ablation(state)

        log_agent_info(self.name, "building source-grounded reader state")
        raw_story = copy.deepcopy(story_board)
        enriched_story = copy.deepcopy(story_board)
        sections = enriched_story.get("spatial_content_plan", {}).get("sections", [])
        evidence_index = self._build_evidence_index(state)
        visual_index = self._build_visual_index(state)
        layout_index = self._build_layout_index(state)
        reader_goals = state.get("reader_goals") or {}
        goal_conditioning_disabled = bool((state.get("eval_aware_options") or {}).get("disable_goal_conditioning"))

        for read_index, section in enumerate(sections):
            role = self._infer_design_role(section, evidence_index)
            matched_evidence = self._match_source_evidence(section, evidence_index)
            visual_evidence, visual_role = self._match_visual_evidence(section, visual_index, state)

            source_evidence = matched_evidence + visual_evidence
            section["design_role"] = role
            section["visual_role"] = visual_role
            section["source_evidence"] = source_evidence[:4]
            importance_score = self._importance_score(section, role, visual_role, state)
            reader_question = self._reader_question(role, section)

            section["reader_question"] = reader_question
            section["importance_score"] = round(importance_score, 3)
            section["bullet_evidence"] = self._attach_bullet_evidence(section, source_evidence)
            section["layout_budget"] = self._layout_budget(
                section,
                role,
                importance_score,
                state,
                layout_index.get(section.get("section_id", ""), {}),
            )
            section["read_order_index"] = read_index
            section["annotation_confidence"] = self._annotation_confidence(section)

        validation_report = self._validate_storyboard(
            enriched_story,
            evidence_index,
            visual_index,
            reader_goals,
            state,
            goal_conditioning_disabled,
        )
        self._attach_content_units(enriched_story, reader_goals, validation_report, goal_conditioning_disabled)
        validation_report["schema_completeness_score"] = self._schema_completeness_score(sections)
        reader_state = self._summarize_reader_state(enriched_story, evidence_index, reader_goals)
        goal_section_matrix = self._goal_section_matrix(enriched_story, reader_goals)
        layout_budget_report = self._layout_budget_report(enriched_story)
        self_critique = self._self_critique(
            enriched_story,
            validation_report,
            reader_state,
            layout_budget_report,
            reader_goals,
        )
        reader_state["storyboard_self_critique"] = self_critique

        raw_coverage = state.get("raw_goal_coverage_report") or state.get("goal_coverage_report") or {}
        augmented_coverage = self._deterministic_goal_coverage(reader_goals, enriched_story)

        state["raw_story_board"] = raw_story
        state["story_board"] = enriched_story
        state["reader_simulation_state"] = reader_state
        state["source_evidence_graph"] = {
            "paper_sections": evidence_index,
            "visual_assets": visual_index,
        }
        state["storyboard_validation_report"] = validation_report
        state["goal_section_matrix"] = goal_section_matrix
        state["layout_budget_report"] = layout_budget_report
        state["storyboard_self_critique"] = self_critique
        state["raw_goal_coverage_report"] = raw_coverage
        state["augmented_goal_coverage_report"] = augmented_coverage
        state["goal_coverage_report"] = augmented_coverage
        state["current_agent"] = self.name
        self._save_outputs(state)

        log_agent_success(self.name, f"enriched {len(sections)} sections with reader-state metadata")
        return state

    def _skip_for_ablation(self, state: PosterState) -> PosterState:
        story_board = state.get("story_board") or {}
        sections = story_board.get("spatial_content_plan", {}).get("sections", [])
        raw_coverage = state.get("raw_goal_coverage_report") or state.get("goal_coverage_report") or {}
        reader_goals = state.get("reader_goals") or {}
        goal_count = len(reader_goals.get("reader_goals", [])) if isinstance(reader_goals, dict) else 0
        skipped_report = {
            "status": "skipped",
            "reason": "disabled_by_eval_aware_options",
            "source": self.name,
        }
        state["raw_story_board"] = copy.deepcopy(story_board)
        state["reader_simulation_state"] = {
            **skipped_report,
            "section_count": len(sections),
            "reader_goal_count": goal_count,
            "reader_passes": reader_pass_trace(),
        }
        state["source_evidence_graph"] = skipped_report
        state["storyboard_validation_report"] = skipped_report
        state["goal_section_matrix"] = {
            **skipped_report,
            "goal_count": goal_count,
            "rows": [],
        }
        state["layout_budget_report"] = {
            **skipped_report,
            "section_count": len(sections),
            "sections": [],
        }
        state["storyboard_self_critique"] = {
            **skipped_report,
            "reader_goal_count": goal_count,
        }
        state["raw_goal_coverage_report"] = raw_coverage
        state["augmented_goal_coverage_report"] = raw_coverage
        state["goal_coverage_report"] = raw_coverage
        state["current_agent"] = self.name
        self._save_outputs(state)
        log_agent_success(self.name, "skipped reader-state enrichment for ablation")
        return state

    def _build_evidence_index(self, state: PosterState) -> List[Dict[str, Any]]:
        structured = state.get("structured_sections") or {}
        raw_sections = structured.get("paper_sections", [])
        evidence = []
        for index, section in enumerate(raw_sections):
            content = section.get("content", "")
            evidence.append({
                "evidence_id": f"paper_section_{index + 1}",
                "section_name": section.get("section_name", f"Section {index + 1}"),
                "section_type": section.get("section_type", "unknown"),
                "content": content,
                "snippet": self._snippet(content),
                "keywords": self._keywords(" ".join([
                    section.get("section_name", ""),
                    section.get("section_type", ""),
                    content,
                ])),
            })
        return evidence

    def _build_visual_index(self, state: PosterState) -> Dict[str, Dict[str, Any]]:
        index = {}
        for image_id, image in (state.get("images") or {}).items():
            index[f"figure_{image_id}"] = {
                "source_type": "figure",
                "visual_id": f"figure_{image_id}",
                "caption": image.get("caption", ""),
                "aspect": image.get("aspect", 1.0),
                "path": image.get("path"),
            }
        for table_id, table in (state.get("tables") or {}).items():
            index[f"table_{table_id}"] = {
                "source_type": "table",
                "visual_id": f"table_{table_id}",
                "caption": table.get("caption", ""),
                "aspect": table.get("aspect", 1.0),
                "path": table.get("path"),
            }
        return index

    def _build_layout_index(self, state: PosterState) -> Dict[str, Dict[str, Any]]:
        layout_data = state.get("initial_layout_data") or []
        index: Dict[str, Dict[str, Any]] = {}
        for element in layout_data:
            if element.get("type") == "section_container":
                section_id = str(element.get("section_id") or "")
                if section_id:
                    index[section_id] = {
                        "container": element,
                        "text_area": 0.0,
                        "visual_area": 0.0,
                        "overflow_risk": self._element_overflows(element, state),
                    }

        for element in layout_data:
            element_id = str(element.get("id") or "")
            section_id = str(element.get("section_id") or "")
            if not section_id:
                for candidate_id in index:
                    if element_id.startswith(f"{candidate_id}_"):
                        section_id = candidate_id
                        break
            if not section_id or section_id not in index:
                continue
            area = float(element.get("width", 0.0)) * float(element.get("height", 0.0))
            if element.get("type") == "text":
                index[section_id]["text_area"] += area
            elif element.get("type") == "visual":
                index[section_id]["visual_area"] += area
            index[section_id]["overflow_risk"] = bool(
                index[section_id]["overflow_risk"] or self._element_overflows(element, state)
            )
        return index

    def _element_overflows(self, element: Dict[str, Any], state: PosterState) -> bool:
        right = float(element.get("x", 0.0)) + float(element.get("width", 0.0))
        bottom = float(element.get("y", 0.0)) + float(element.get("height", 0.0))
        poster_height = float(state.get("poster_height", 36))
        bottom_margin = float(
            self.config.get("layout_constants", {}).get(
                "section_bottom_margin",
                self.config.get("layout", {}).get("poster_margin", 1.0),
            )
        )
        body_bottom_limit = max(0.1, poster_height - max(0.0, bottom_margin))
        return (
            right > float(state.get("poster_width", 54))
            or bottom > poster_height
            or (
                bottom > body_bottom_limit
                and element.get("type") not in {"title", "aff_logo", "conf_logo", "background_band"}
            )
        )

    def _infer_design_role(self, section: Dict[str, Any], evidence_index: List[Dict[str, Any]]) -> str:
        text = " ".join([
            section.get("section_title", ""),
            " ".join(section.get("text_content", [])),
            section.get("column_assignment", ""),
        ]).lower()

        role_keywords = {
            "problem": ("problem", "motivation", "challenge", "background", "introduction", "gap"),
            "method": ("method", "approach", "framework", "model", "algorithm", "architecture", "pipeline"),
            "result": ("result", "experiment", "evaluation", "performance", "benchmark", "analysis"),
            "impact": ("conclusion", "impact", "future", "takeaway", "application", "finding"),
        }
        for role, keywords in role_keywords.items():
            if any(keyword in text for keyword in keywords):
                return role

        column = section.get("column_assignment", "left")
        return {"left": "problem", "middle": "method", "right": "result"}.get(column, "context")

    def _match_source_evidence(self, section: Dict[str, Any], evidence_index: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        section_text = " ".join([section.get("section_title", ""), " ".join(section.get("text_content", []))])
        section_keywords = self._keywords(section_text)
        scored: List[Tuple[float, Dict[str, Any]]] = []
        for evidence in evidence_index:
            overlap = section_keywords.intersection(evidence.get("keywords", set()))
            score = len(overlap) / max(len(section_keywords), 1)
            if evidence.get("section_type", "").lower() in section_text.lower():
                score += 0.10
            if score > 0:
                scored.append((score, evidence))

        scored.sort(key=lambda item: item[0], reverse=True)
        output = []
        for score, evidence in scored[:3]:
            output.append({
                "source_type": "paper_section",
                "evidence_id": evidence["evidence_id"],
                "section_name": evidence["section_name"],
                "section_type": evidence["section_type"],
                "evidence_text": evidence["snippet"],
                "match_score": round(score, 3),
            })
        return output

    def _match_visual_evidence(
        self,
        section: Dict[str, Any],
        visual_index: Dict[str, Dict[str, Any]],
        state: PosterState,
    ) -> Tuple[List[Dict[str, Any]], str]:
        classified = state.get("classified_visuals") or {}
        key_visual = classified.get("key_visual")
        visual_role = "none"
        evidence = []

        role_lookup = {}
        for role, value in classified.items():
            if isinstance(value, list):
                for visual_id in value:
                    role_lookup[visual_id] = role
            elif isinstance(value, str):
                role_lookup[value] = role

        for visual in section.get("visual_assets", []):
            visual_id = visual.get("visual_id")
            if not visual_id or visual_id not in visual_index:
                continue
            role = role_lookup.get(visual_id, "supporting")
            if visual_id == key_visual:
                visual["is_key_visual"] = True
                role = "key_visual"
            visual_role = self._merge_visual_role(visual_role, role)
            item = visual_index[visual_id]
            evidence.append({
                "source_type": item["source_type"],
                "visual_id": visual_id,
                "visual_role": role,
                "evidence_text": item.get("caption", ""),
                "match_score": 1.0,
            })
        return evidence, visual_role

    def _merge_visual_role(self, current: str, new_role: str) -> str:
        rank = {
            "none": 0,
            "supporting": 1,
            "problem_illustration": 2,
            "method_workflow": 3,
            "comparative_results": 3,
            "main_results": 4,
            "key_visual": 5,
        }
        selected = new_role if rank.get(new_role, 1) >= rank.get(current, 0) else current
        if selected == "key_visual" and new_role in {"method_workflow", "main_results"}:
            return f"key_{'method' if new_role == 'method_workflow' else 'result'}"
        if selected == "key_visual":
            return "key_visual"
        return selected

    def _importance_score(self, section: Dict[str, Any], role: str, visual_role: str, state: PosterState) -> float:
        base = {1: 0.90, 2: 0.65, 3: 0.45}.get(int(section.get("importance_level", 2)), 0.60)
        task_counts = self._reader_task_counts(section, state)
        content_answer_count = task_counts.get("understand_30s", 0) + task_counts.get("deep_read", 0)
        visual_entry_only = task_counts.get("skim_5s", 0) > 0 and content_answer_count == 0

        if role in {"problem", "method", "result", "impact"}:
            base += 0.08
        if content_answer_count:
            base += min(0.10, 0.04 * content_answer_count)
        if section.get("source_evidence"):
            base += 0.04
        if visual_role.startswith("key") or visual_role in {"main_results", "method_workflow"}:
            base += 0.04 if not visual_entry_only else 0.02
        if section.get("vertical_priority") == "top":
            base += 0.04
        if visual_entry_only:
            base = min(base, 0.72)
        return min(base, 1.0)

    def _reader_question(self, role: str, section: Dict[str, Any]) -> str:
        title = section.get("section_title", "this section")
        templates = {
            "problem": f"What research gap or challenge does {title} establish?",
            "context": f"What background should a reader retain from {title}?",
            "method": f"How does {title} explain the core technical idea?",
            "result": f"What evidence in {title} proves the method works?",
            "impact": f"What should a reader remember after {title}?",
            "takeaway": f"What is the final takeaway from {title}?",
        }
        return templates.get(role, f"What should a reader learn from {title}?")

    def _attach_bullet_evidence(self, section: Dict[str, Any], source_evidence: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        evidence = []
        for bullet in section.get("text_content", []):
            matched = self._best_bullet_source(bullet, source_evidence)
            evidence.append({
                "bullet": bullet,
                "source_evidence": matched,
                "traceability": "direct" if matched else "section_level",
            })
        return evidence

    def _best_bullet_source(self, bullet: str, evidence: List[Dict[str, Any]]) -> Dict[str, Any]:
        bullet_keywords = self._keywords(bullet)
        best_score = 0.0
        best = {}
        for item in evidence:
            item_keywords = self._keywords(item.get("evidence_text", ""))
            score = len(bullet_keywords.intersection(item_keywords)) / max(len(bullet_keywords), 1)
            if score > best_score:
                best_score = score
                best = item
        return best if best_score > 0 else (evidence[0] if evidence else {})

    def _layout_budget(
        self,
        section: Dict[str, Any],
        role: str,
        importance_score: float,
        state: PosterState,
        layout_stats: Dict[str, Any],
    ) -> Dict[str, Any]:
        text_word_count = sum(word_count(text) for text in section.get("text_content", []))
        task_counts = self._reader_task_counts(section, state)
        content_answer_count = task_counts.get("understand_30s", 0) + task_counts.get("deep_read", 0)
        visual_entry_only = task_counts.get("skim_5s", 0) > 0 and content_answer_count == 0
        poster_area = max(float(state.get("poster_width", 54)) * float(state.get("poster_height", 36)), 1.0)
        container = layout_stats.get("container") or {}
        width = float(container.get("width", 0.0))
        height = float(container.get("height", 0.0))
        section_area = max(width * height, 0.0)
        text_area = float(layout_stats.get("text_area", 0.0))
        visual_area = float(layout_stats.get("visual_area", 0.0))
        max_bullets = 5 if importance_score >= 0.75 else 4
        if visual_entry_only:
            max_bullets = min(max_bullets, 3)
        elif content_answer_count >= 2 and importance_score >= 0.70:
            max_bullets = max(max_bullets, 5)
        fallback_capacity = max_bullets * self.max_words_per_bullet
        estimated_text_capacity = int(max(fallback_capacity, text_area * 8)) if text_area else fallback_capacity
        overflow_risk = bool(layout_stats.get("overflow_risk")) or text_word_count > estimated_text_capacity
        pressure_ratio = text_word_count / max(float(estimated_text_capacity), 1.0)
        if overflow_risk or pressure_ratio >= 0.95:
            layout_pressure = "high"
        elif pressure_ratio >= 0.70:
            layout_pressure = "medium"
        else:
            layout_pressure = "low"

        return {
            "target_column": ROLE_TARGET_COLUMNS.get(role, section.get("column_assignment", "left")),
            "max_bullets": max_bullets,
            "max_words_per_bullet": self.max_words_per_bullet,
            "target_utilization": "85-95%",
            "allow_cross_column_move": importance_score < 0.9 or visual_entry_only,
            "bbox": {
                "x": round(float(container.get("x", 0.0)), 3),
                "y": round(float(container.get("y", 0.0)), 3),
                "width": round(width, 3),
                "height": round(height, 3),
            } if container else {},
            "area_ratio": round(section_area / poster_area, 4),
            "text_word_count": text_word_count,
            "estimated_text_capacity": estimated_text_capacity,
            "visual_count": len(section.get("visual_assets", [])),
            "visual_area_ratio": round(visual_area / max(section_area, 1.0), 4) if section_area else 0.0,
            "layout_pressure": layout_pressure,
            "overflow_risk": overflow_risk,
        }

    def _annotation_confidence(self, section: Dict[str, Any]) -> float:
        confidence = 0.45
        if section.get("source_evidence"):
            confidence += 0.25
        if section.get("answers_reader_goals"):
            confidence += 0.15
        if section.get("visual_assets"):
            confidence += 0.10
        if section.get("reader_goal_rationale"):
            confidence += 0.05
        return round(min(confidence, 1.0), 3)

    def _reader_task_counts(self, section: Dict[str, Any], state: PosterState) -> Dict[str, int]:
        reader_goals = state.get("reader_goals") or {}
        goals = reader_goals.get("reader_goals", []) if isinstance(reader_goals, dict) else []
        goal_stage = {
            str(goal.get("goal_id")): goal.get("stage", "understand_30s")
            for goal in goals
            if goal.get("goal_id")
        }
        counts = {"skim_5s": 0, "understand_30s": 0, "deep_read": 0}
        for goal_id in self._as_list(section.get("answers_reader_goals")):
            stage = goal_stage.get(str(goal_id))
            if stage in counts:
                counts[stage] += 1
        return counts

    def _validate_storyboard(
        self,
        story_board: Dict[str, Any],
        evidence_index: List[Dict[str, Any]],
        visual_index: Dict[str, Dict[str, Any]],
        reader_goals: Dict[str, Any],
        state: PosterState,
        goal_conditioning_disabled: bool,
    ) -> Dict[str, Any]:
        sections = story_board.get("spatial_content_plan", {}).get("sections", [])
        goals = reader_goals.get("reader_goals", []) if isinstance(reader_goals, dict) else []
        valid_goal_ids = {str(goal.get("goal_id")) for goal in goals if goal.get("goal_id")}
        goal_priority = {str(goal.get("goal_id")): goal.get("priority", "should") for goal in goals if goal.get("goal_id")}
        valid_evidence_ids = {item.get("evidence_id") for item in evidence_index if item.get("evidence_id")}
        valid_visual_ids = set(visual_index.keys())
        valid_source_ids = valid_evidence_ids | valid_visual_ids

        report: Dict[str, Any] = {
            "status": "complete",
            "section_count": len(sections),
            "missing_fields_fixed": 0,
            "invalid_goal_links_removed": [],
            "invalid_visual_links_removed": [],
            "invalid_evidence_links_removed": [],
            "must_goal_downgrades": [],
            "low_importance_annotations_removed": [],
            "importance_level_fixes": [],
        }

        seen_ids = set()
        for index, section in enumerate(sections):
            original_id = section.get("section_id")
            if not original_id or original_id in seen_ids:
                section["section_id"] = f"sec_{index + 1}"
                report["missing_fields_fixed"] += 1
            seen_ids.add(section["section_id"])

            defaults = {
                "answers_reader_goals": [],
                "goal_coverage_role": "none",
                "reader_question": self._reader_question(section.get("design_role", "context"), section),
                "design_role": section.get("design_role") or "context",
                "importance_score": float(section.get("importance_score", 0.5) or 0.5),
                "source_evidence": [],
                "bullet_evidence": [],
                "layout_budget": {},
            }
            for key, default in defaults.items():
                if key not in section or section.get(key) is None:
                    section[key] = copy.deepcopy(default)
                    report["missing_fields_fixed"] += 1

            section["visual_assets"] = self._clean_visual_assets(section, valid_visual_ids, report)
            section["source_evidence"] = self._clean_source_evidence(section, valid_source_ids, report)

            original_answers = self._as_list(section.get("answers_reader_goals"))
            if goal_conditioning_disabled:
                if original_answers:
                    report["invalid_goal_links_removed"].append({
                        "section_id": section["section_id"],
                        "removed": original_answers,
                        "reason": "goal_conditioning_disabled",
                    })
                answers: List[str] = []
            else:
                answers = [goal_id for goal_id in original_answers if goal_id in valid_goal_ids]
                removed = sorted(set(original_answers) - set(answers))
                if removed:
                    report["invalid_goal_links_removed"].append({
                        "section_id": section["section_id"],
                        "removed": removed,
                        "reason": "unknown_goal_id",
                    })

            if not section.get("source_evidence"):
                advisory_priority_answers = [goal_id for goal_id in answers if goal_priority.get(goal_id) == "must"]
                if advisory_priority_answers:
                    report["must_goal_downgrades"].append({
                        "section_id": section["section_id"],
                        "flagged": advisory_priority_answers,
                        "reason": "advisory_priority_goal_without_source_evidence",
                    })

            is_key_visual = self._is_key_visual_section(section, state)
            if float(section.get("importance_score", 0.0)) < 0.45 and answers and not is_key_visual:
                report["low_importance_annotations_removed"].append({
                    "section_id": section["section_id"],
                    "removed": answers,
                    "reason": "low_importance_section",
                })
                answers = []

            section["answers_reader_goals"] = answers
            if not answers:
                section["goal_coverage_role"] = "none"
            elif section.get("goal_coverage_role") not in {"primary", "supporting"}:
                section["goal_coverage_role"] = "primary" if float(section.get("importance_score", 0.0)) >= 0.75 else "supporting"
            section["annotation_confidence"] = self._annotation_confidence(section)

        self._normalize_importance_levels(sections, state, report)
        report["schema_completeness_score"] = self._schema_completeness_score(sections)
        report["valid_goal_link_rate"] = self._valid_goal_link_rate(sections, valid_goal_ids)
        report["evidence_grounding_score"] = round(
            sum(1 for section in sections if section.get("source_evidence")) / max(len(sections), 1),
            4,
        )
        return report

    def _clean_visual_assets(
        self,
        section: Dict[str, Any],
        valid_visual_ids: set,
        report: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        cleaned = []
        removed = []
        for visual in section.get("visual_assets") or []:
            visual_id = visual.get("visual_id") if isinstance(visual, dict) else None
            if visual_id in valid_visual_ids:
                cleaned.append(visual)
            elif visual_id:
                removed.append(visual_id)
        if removed:
            report["invalid_visual_links_removed"].append({
                "section_id": section.get("section_id"),
                "removed": removed,
            })
        return cleaned

    def _clean_source_evidence(
        self,
        section: Dict[str, Any],
        valid_source_ids: set,
        report: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        cleaned = []
        removed = []
        for evidence in section.get("source_evidence") or []:
            if not isinstance(evidence, dict):
                continue
            source_id = evidence.get("evidence_id") or evidence.get("visual_id")
            if source_id in valid_source_ids:
                cleaned.append(evidence)
            elif source_id:
                removed.append(source_id)
        if removed:
            report["invalid_evidence_links_removed"].append({
                "section_id": section.get("section_id"),
                "removed": removed,
            })
        return cleaned

    def _is_key_visual_section(self, section: Dict[str, Any], state: PosterState) -> bool:
        key_visual = (state.get("classified_visuals") or {}).get("key_visual")
        return any(
            visual.get("is_key_visual") or visual.get("visual_id") == key_visual
            for visual in section.get("visual_assets", [])
            if isinstance(visual, dict)
        )

    def _normalize_importance_levels(
        self,
        sections: List[Dict[str, Any]],
        state: PosterState,
        report: Dict[str, Any],
    ) -> None:
        if not sections:
            return
        content_candidates = [
            section for section in sections
            if section.get("design_role") in {"problem", "method", "result", "impact"}
            or section.get("source_evidence")
            or (
                self._reader_task_counts(section, state).get("understand_30s", 0)
                + self._reader_task_counts(section, state).get("deep_read", 0)
                > 0
            )
        ]
        candidates = content_candidates or sections
        chosen = max(candidates, key=lambda section: float(section.get("importance_score", 0.0)))
        chosen_id = chosen.get("section_id")
        for section in sections:
            old_level = section.get("importance_level", 2)
            try:
                old_level_int = int(old_level)
            except (TypeError, ValueError):
                old_level_int = 2
            new_level = 1 if section.get("section_id") == chosen_id else max(old_level_int, 2)
            if old_level_int != new_level:
                report["importance_level_fixes"].append({
                    "section_id": section.get("section_id"),
                    "from": old_level,
                    "to": new_level,
                })
            section["importance_level"] = new_level

    def _attach_content_units(
        self,
        story_board: Dict[str, Any],
        reader_goals: Dict[str, Any],
        report: Dict[str, Any],
        goal_conditioning_disabled: bool,
    ) -> None:
        goals = reader_goals.get("reader_goals", []) if isinstance(reader_goals, dict) else []
        goal_lookup = {str(goal.get("goal_id")): goal for goal in goals if goal.get("goal_id")}
        for section in story_board.get("spatial_content_plan", {}).get("sections", []):
            units = []
            bullets = section.get("text_content") or []
            bullet_evidence = section.get("bullet_evidence") or []
            section_answers = [] if goal_conditioning_disabled else self._as_list(section.get("answers_reader_goals"))
            for index, bullet in enumerate(bullets):
                evidence_ref = {}
                if index < len(bullet_evidence) and isinstance(bullet_evidence[index], dict):
                    evidence_ref = bullet_evidence[index].get("source_evidence") or {}
                units.append({
                    "unit_id": f"{section.get('section_id', 'section')}_u{index + 1}",
                    "text": bullet,
                    "unit_role": self._content_unit_role(bullet, section),
                    "answers_reader_goals": self._matched_unit_goals(bullet, section_answers, goal_lookup),
                    "source_evidence": evidence_ref,
                })
            if "content_units" not in section:
                report["missing_fields_fixed"] += 1
            section["content_units"] = units

    def _content_unit_role(self, text: str, section: Dict[str, Any]) -> str:
        lowered = (text or "").lower()
        if any(token in lowered for token in ("outperform", "improve", "result", "accuracy", "score", "%")):
            return "evidence"
        if any(token in lowered for token in ("step", "first", "second", "algorithm", "framework", "model")):
            return "method_detail"
        if section.get("design_role") == "problem":
            return "motivation"
        if section.get("design_role") == "impact":
            return "takeaway"
        return "claim"

    def _matched_unit_goals(
        self,
        text: str,
        section_answers: List[str],
        goal_lookup: Dict[str, Dict[str, Any]],
    ) -> List[str]:
        if not section_answers:
            return []
        if len(section_answers) == 1:
            return section_answers
        text_tokens = self._keywords(text)
        matched = []
        for goal_id in section_answers:
            goal = goal_lookup.get(goal_id, {})
            goal_tokens = self._keywords(" ".join([
                goal.get("question", ""),
                goal.get("expected_answer", ""),
                goal.get("answer_type", ""),
            ]))
            if goal_tokens and len(text_tokens.intersection(goal_tokens)) / max(len(goal_tokens), 1) >= 0.12:
                matched.append(goal_id)
        return matched

    def _schema_completeness_score(self, sections: List[Dict[str, Any]]) -> float:
        required = {
            "answers_reader_goals",
            "goal_coverage_role",
            "reader_question",
            "design_role",
            "importance_score",
            "source_evidence",
            "bullet_evidence",
            "layout_budget",
            "content_units",
        }
        total = len(sections) * len(required)
        if total == 0:
            return 0.0
        present = sum(1 for section in sections for key in required if key in section and section.get(key) is not None)
        return round(present / total, 4)

    def _valid_goal_link_rate(self, sections: List[Dict[str, Any]], valid_goal_ids: set) -> float:
        links = []
        for section in sections:
            links.extend(self._as_list(section.get("answers_reader_goals")))
        if not links:
            return 1.0
        return round(sum(1 for goal_id in links if goal_id in valid_goal_ids) / len(links), 4)

    def _summarize_reader_state(
        self,
        story_board: Dict[str, Any],
        evidence_index: List[Dict[str, Any]],
        reader_goals: Dict[str, Any],
    ) -> Dict[str, Any]:
        sections = story_board.get("spatial_content_plan", {}).get("sections", [])
        roles = sorted({section.get("design_role", "unknown") for section in sections})
        goals = reader_goals.get("reader_goals", []) if isinstance(reader_goals, dict) else []
        goal_ids = {str(goal.get("goal_id")) for goal in goals if goal.get("goal_id")}
        covered_goal_ids = set()
        stage_counts: Dict[str, Dict[str, int]] = {}

        for goal in goals:
            stage = goal.get("stage", "understand_30s")
            stage_counts.setdefault(stage, {"covered": 0, "total": 0})
            stage_counts[stage]["total"] += 1

        for section in sections:
            answers = section.get("answers_reader_goals") or []
            if isinstance(answers, str):
                answers = [answers]
            for goal_id in answers:
                goal_id = str(goal_id)
                if goal_id in goal_ids:
                    covered_goal_ids.add(goal_id)

        goal_stage_lookup = {
            str(goal.get("goal_id")): goal.get("stage", "understand_30s")
            for goal in goals
            if goal.get("goal_id")
        }
        for goal_id in covered_goal_ids:
            stage = goal_stage_lookup.get(goal_id)
            if stage in stage_counts:
                stage_counts[stage]["covered"] += 1

        return {
            "reader_passes": reader_pass_trace(),
            "covered_design_roles": roles,
            "section_count": len(sections),
            "evidence_source_count": len(evidence_index),
            "traceable_section_count": sum(1 for section in sections if section.get("source_evidence")),
            "reader_goal_count": len(goal_ids),
            "covered_reader_goal_count": len(covered_goal_ids),
            "goal_coverage_ratio": round(len(covered_goal_ids) / max(len(goal_ids), 1), 4),
            "missing_reader_goals": sorted(goal_ids - covered_goal_ids),
            "stage_goal_coverage": {
                stage: round(counts["covered"] / max(counts["total"], 1), 4)
                for stage, counts in stage_counts.items()
            },
        }

    def _goal_section_matrix(self, story_board: Dict[str, Any], reader_goals: Dict[str, Any]) -> Dict[str, Any]:
        goals = reader_goals.get("reader_goals", []) if isinstance(reader_goals, dict) else []
        sections = story_board.get("spatial_content_plan", {}).get("sections", [])
        rows = []
        for goal in goals:
            goal_id = str(goal.get("goal_id", ""))
            linked_sections = []
            for section in sections:
                if goal_id not in self._as_list(section.get("answers_reader_goals")):
                    continue
                evidence_ids = []
                for evidence in section.get("source_evidence") or []:
                    if isinstance(evidence, dict):
                        source_id = evidence.get("evidence_id") or evidence.get("visual_id")
                        if source_id:
                            evidence_ids.append(source_id)
                linked_sections.append({
                    "section_id": section.get("section_id"),
                    "section_title": section.get("section_title"),
                    "goal_coverage_role": section.get("goal_coverage_role"),
                    "design_role": section.get("design_role"),
                    "content_units": [
                        unit.get("unit_id")
                        for unit in section.get("content_units", [])
                        if goal_id in self._as_list(unit.get("answers_reader_goals"))
                    ],
                    "source_evidence": evidence_ids,
                    "layout_pressure": (section.get("layout_budget") or {}).get("layout_pressure"),
                })
            rows.append({
                "goal_id": goal_id,
                "stage": goal.get("stage"),
                "priority": goal.get("priority"),
                "question": goal.get("question"),
                "sections": linked_sections,
                "status": "covered" if linked_sections else "missing",
            })
        return {
            "status": "complete",
            "goal_count": len(goals),
            "rows": rows,
        }

    def _layout_budget_report(self, story_board: Dict[str, Any]) -> Dict[str, Any]:
        sections = story_board.get("spatial_content_plan", {}).get("sections", [])
        rows = []
        pressure_counts = {"low": 0, "medium": 0, "high": 0}
        for section in sections:
            budget = section.get("layout_budget") or {}
            pressure = budget.get("layout_pressure", "unknown")
            if pressure in pressure_counts:
                pressure_counts[pressure] += 1
            rows.append({
                "section_id": section.get("section_id"),
                "section_title": section.get("section_title"),
                "importance_level": section.get("importance_level"),
                "importance_score": section.get("importance_score"),
                "bbox": budget.get("bbox", {}),
                "area_ratio": budget.get("area_ratio", 0.0),
                "text_word_count": budget.get("text_word_count", 0),
                "estimated_text_capacity": budget.get("estimated_text_capacity", 0),
                "visual_count": budget.get("visual_count", 0),
                "visual_area_ratio": budget.get("visual_area_ratio", 0.0),
                "layout_pressure": pressure,
                "overflow_risk": budget.get("overflow_risk", False),
            })
        return {
            "status": "complete",
            "section_count": len(sections),
            "pressure_counts": pressure_counts,
            "high_pressure_sections": [row["section_id"] for row in rows if row["layout_pressure"] == "high"],
            "sections": rows,
        }

    def _self_critique(
        self,
        story_board: Dict[str, Any],
        validation_report: Dict[str, Any],
        reader_state: Dict[str, Any],
        layout_budget_report: Dict[str, Any],
        reader_goals: Dict[str, Any],
    ) -> Dict[str, Any]:
        sections = story_board.get("spatial_content_plan", {}).get("sections", [])
        schema_score = float(validation_report.get("schema_completeness_score", 0.0))
        evidence_score = float(validation_report.get("evidence_grounding_score", 0.0))
        goal_score = float(reader_state.get("goal_coverage_ratio", 0.0))
        high_pressure = len(layout_budget_report.get("high_pressure_sections", []))
        layout_score = round(1.0 - high_pressure / max(len(sections), 1), 4)

        issues = []
        if validation_report.get("invalid_goal_links_removed"):
            issues.append("Removed invalid reader-goal links.")
        if validation_report.get("must_goal_downgrades"):
            issues.append("Flagged advisory priority goals without source evidence.")
        if reader_state.get("missing_reader_goals"):
            issues.append(f"Missing reader goals: {', '.join(reader_state.get('missing_reader_goals', []))}.")
        if high_pressure:
            issues.append(f"{high_pressure} sections have high layout pressure.")
        if not issues:
            issues.append("No major deterministic storyboard issues detected.")

        return {
            "status": "complete",
            "schema_score": round(schema_score, 4),
            "evidence_grounding_score": round(evidence_score, 4),
            "reader_goal_alignment_score": round(goal_score, 4),
            "layout_feasibility_score": layout_score,
            "overall_self_critique_score": round(
                0.25 * schema_score + 0.30 * evidence_score + 0.30 * goal_score + 0.15 * layout_score,
                4,
            ),
            "reader_goal_count": len(reader_goals.get("reader_goals", [])) if isinstance(reader_goals, dict) else 0,
            "main_issues": issues,
        }

    def _deterministic_goal_coverage(self, reader_goals: Dict[str, Any], story_board: Dict[str, Any]) -> Dict[str, Any]:
        goals = reader_goals.get("reader_goals") or []
        sections = story_board.get("spatial_content_plan", {}).get("sections", [])
        if not goals:
            return {
                "status": "skipped",
                "reason": "missing_reader_goals",
                "source": "deterministic_augmented_storyboard",
            }

        goal_map: Dict[str, List[str]] = {}
        for section in sections:
            for goal_id in self._as_list(section.get("answers_reader_goals")):
                goal_map.setdefault(goal_id, []).append(section.get("section_id", "unknown"))

        covered = []
        weak = []
        missing = []
        stage_scores: Dict[str, Dict[str, float]] = {}
        for goal in goals:
            goal_id = str(goal.get("goal_id", ""))
            stage = goal.get("stage", "understand_30s")
            stage_scores.setdefault(stage, {"score": 0.0, "total": 0.0})
            stage_scores[stage]["total"] += 1.0
            if goal_id in goal_map:
                covered.append(goal_id)
                stage_scores[stage]["score"] += 1.0
            elif self._goal_text_matches(goal, sections):
                weak.append(goal_id)
                stage_scores[stage]["score"] += 0.5
            else:
                missing.append(goal_id)

        must_ids = {str(goal.get("goal_id")) for goal in goals if goal.get("priority") == "must" and goal.get("goal_id")}
        must_score = 1.0
        if must_ids:
            must_score = (
                sum(1.0 for goal_id in covered if goal_id in must_ids)
                + sum(0.5 for goal_id in weak if goal_id in must_ids)
            ) / len(must_ids)
        overall_score = (len(covered) + 0.5 * len(weak)) / max(len(goals), 1)
        goal_judgments = []
        for goal in goals:
            goal_id = str(goal.get("goal_id", ""))
            if goal_id in covered:
                status = "covered"
                evidence_check = "grounded"
            elif goal_id in weak:
                status = "weakly_covered"
                evidence_check = "weak"
            else:
                status = "missing"
                evidence_check = "missing"
            goal_judgments.append({
                "goal_id": goal_id,
                "status": status,
                "supporting_sections": goal_map.get(goal_id, []),
                "evidence_check": evidence_check,
                "rationale": "Deterministic augmented-storyboard goal matching.",
            })
        return {
            "status": "complete",
            "overall_score": round(overall_score, 4),
            "must_goal_coverage": round(must_score, 4),
            "stage_scores": {
                stage: round(values["score"] / max(values["total"], 1.0), 4)
                for stage, values in stage_scores.items()
            },
            "covered_goals": covered,
            "weakly_covered_goals": weak,
            "missing_goals": missing,
            "section_goal_map": goal_map,
            "goal_judgments": goal_judgments,
            "revision_suggestions": self._revision_suggestions(missing, goals),
            "source": "deterministic_augmented_storyboard",
        }

    def _goal_text_matches(self, goal: Dict[str, Any], sections: List[Dict[str, Any]]) -> bool:
        goal_tokens = self._keywords(" ".join([
            goal.get("question", ""),
            goal.get("expected_answer", ""),
            goal.get("answer_type", ""),
        ]))
        if not goal_tokens:
            return False
        for section in sections:
            section_tokens = self._keywords(" ".join([
                section.get("section_title", ""),
                " ".join(section.get("text_content", [])),
            ]))
            if len(goal_tokens.intersection(section_tokens)) / max(len(goal_tokens), 1) >= 0.25:
                return True
        return False

    def _revision_suggestions(self, missing: List[str], goals: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        lookup = {str(goal.get("goal_id", "")): goal for goal in goals}
        suggestions = []
        for goal_id in missing[:5]:
            goal = lookup.get(goal_id, {})
            suggestions.append({
                "type": "add_or_strengthen_goal_coverage",
                "goal_id": goal_id,
                "stage": goal.get("stage"),
                "priority": goal.get("priority"),
                "suggested_section_role": goal.get("answer_type"),
                "rationale": "No augmented storyboard section explicitly covers this reader goal.",
            })
        return suggestions

    def _as_list(self, value: Any) -> List[str]:
        if value is None:
            return []
        if isinstance(value, list):
            return [str(item) for item in value if item]
        return [str(value)]

    def _keywords(self, text: str) -> set:
        words = {
            token.lower()
            for token in re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}", text or "")
            if token.lower() not in self._stopwords()
        }
        return words

    def _stopwords(self) -> set:
        return {
            "the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
            "using", "used", "into", "than", "then", "their", "our", "can", "has",
            "have", "between", "through", "based", "paper", "section",
        }

    def _snippet(self, text: str, max_words: int = 45) -> str:
        tokens = (text or "").split()
        if len(tokens) <= max_words:
            return " ".join(tokens)
        return " ".join(tokens[:max_words])

    def _save_outputs(self, state: PosterState):
        output_dir = Path(state["output_dir"]) / "content"
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "raw_story_board.json", "w", encoding="utf-8") as f:
            json.dump(state.get("raw_story_board") or {}, f, indent=2)
        with open(output_dir / "reader_simulation_state.json", "w", encoding="utf-8") as f:
            json.dump(state.get("reader_simulation_state", {}), f, indent=2)
        with open(output_dir / "source_evidence_graph.json", "w", encoding="utf-8") as f:
            json.dump(state.get("source_evidence_graph", {}), f, indent=2, default=list)
        with open(output_dir / "reader_augmented_story_board.json", "w", encoding="utf-8") as f:
            json.dump(state.get("story_board", {}), f, indent=2)
        with open(output_dir / "storyboard_validation_report.json", "w", encoding="utf-8") as f:
            json.dump(state.get("storyboard_validation_report", {}), f, indent=2)
        with open(output_dir / "goal_section_matrix.json", "w", encoding="utf-8") as f:
            json.dump(state.get("goal_section_matrix", {}), f, indent=2)
        with open(output_dir / "layout_budget_report.json", "w", encoding="utf-8") as f:
            json.dump(state.get("layout_budget_report", {}), f, indent=2)
        with open(output_dir / "storyboard_self_critique.json", "w", encoding="utf-8") as f:
            json.dump(state.get("storyboard_self_critique", {}), f, indent=2)
        with open(output_dir / "goal_coverage_report_raw.json", "w", encoding="utf-8") as f:
            json.dump(state.get("raw_goal_coverage_report") or {}, f, indent=2)
        with open(output_dir / "goal_coverage_report_augmented.json", "w", encoding="utf-8") as f:
            json.dump(state.get("augmented_goal_coverage_report") or {}, f, indent=2)
        with open(output_dir / "goal_coverage_report.json", "w", encoding="utf-8") as f:
            json.dump(state.get("goal_coverage_report") or {}, f, indent=2)


