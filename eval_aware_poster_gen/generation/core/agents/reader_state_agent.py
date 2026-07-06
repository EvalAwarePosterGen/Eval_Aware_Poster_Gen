"""Reader-simulation state enrichment for poster story boards."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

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

        log_agent_info(self.name, "building source-grounded reader state")
        enriched_story = copy.deepcopy(story_board)
        sections = enriched_story.get("spatial_content_plan", {}).get("sections", [])
        evidence_index = self._build_evidence_index(state)
        visual_index = self._build_visual_index(state)

        for read_index, section in enumerate(sections):
            role = self._infer_design_role(section, evidence_index)
            matched_evidence = self._match_source_evidence(section, evidence_index)
            visual_evidence, visual_role = self._match_visual_evidence(section, visual_index, state)

            source_evidence = matched_evidence + visual_evidence
            importance_score = self._importance_score(section, role, visual_role, state)
            reader_question = self._reader_question(role, section)

            section["design_role"] = role
            section["reader_question"] = reader_question
            section["visual_role"] = visual_role
            section["importance_score"] = round(importance_score, 3)
            section["source_evidence"] = source_evidence[:4]
            section["bullet_evidence"] = self._attach_bullet_evidence(section, source_evidence)
            section["layout_budget"] = self._layout_budget(section, role, importance_score)
            section["read_order_index"] = read_index

        reader_state = self._summarize_reader_state(enriched_story, evidence_index, state.get("reader_goals") or {})
        state["story_board"] = enriched_story
        state["reader_simulation_state"] = reader_state
        state["source_evidence_graph"] = {
            "paper_sections": evidence_index,
            "visual_assets": visual_index,
        }
        state["current_agent"] = self.name
        self._save_outputs(state)

        log_agent_success(self.name, f"enriched {len(sections)} sections with reader-state metadata")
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
        if role in {"method", "result"}:
            base += 0.08
        if visual_role.startswith("key") or visual_role in {"main_results", "method_workflow"}:
            base += 0.12
        if section.get("vertical_priority") == "top":
            base += 0.04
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

    def _layout_budget(self, section: Dict[str, Any], role: str, importance_score: float) -> Dict[str, Any]:
        return {
            "target_column": ROLE_TARGET_COLUMNS.get(role, section.get("column_assignment", "left")),
            "max_bullets": 5 if importance_score >= 0.75 else 4,
            "max_words_per_bullet": self.max_words_per_bullet,
            "target_utilization": "85-95%",
            "allow_cross_column_move": importance_score < 0.9,
        }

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
            "reader_passes": [
                {
                    "name": "skim_5s",
                    "goal": "Identify title, main problem, core method, and strongest visual anchor.",
                },
                {
                    "name": "understand_30s",
                    "goal": "Recover the problem-method-result story and main contribution.",
                },
                {
                    "name": "deep_read",
                    "goal": "Verify how visual evidence supports method and results.",
                },
            ],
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
        with open(output_dir / "reader_simulation_state.json", "w", encoding="utf-8") as f:
            json.dump(state.get("reader_simulation_state", {}), f, indent=2)
        with open(output_dir / "source_evidence_graph.json", "w", encoding="utf-8") as f:
            json.dump(state.get("source_evidence_graph", {}), f, indent=2, default=list)
        with open(output_dir / "reader_augmented_story_board.json", "w", encoding="utf-8") as f:
            json.dump(state.get("story_board", {}), f, indent=2)


