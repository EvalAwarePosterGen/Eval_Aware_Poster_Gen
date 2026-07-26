"""Global reader-goal planning and storyboard coverage evaluation."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List

from jinja2 import Template

from eval_aware_poster_gen.generation.core.state.poster_state import PosterState
from eval_aware_poster_gen.utils.langgraph_utils import LangGraphAgent, extract_json, load_prompt
from eval_aware_poster_gen.utils.logging_utils import (
    log_agent_info,
    log_agent_success,
    log_agent_warning,
)


class ReaderGoalPlanner:
    """Builds global reader goals before storyboard curation."""

    def __init__(self):
        self.name = "reader_goal_planner"
        self.prompt = load_prompt("config/prompts/reader_goal_planner.txt")

    def __call__(self, state: PosterState) -> PosterState:
        structured_sections = state.get("structured_sections") or {}
        narrative_content = state.get("narrative_content") or {}
        classified_visuals = state.get("classified_visuals") or {}
        options = state.get("eval_aware_options") or {}

        if options.get("disable_reader_goal_planner"):
            log_agent_info(self.name, "reader goal planner disabled for ablation")
            state["reader_goals"] = {
                "status": "skipped",
                "reason": "disabled_by_eval_aware_options",
                "reader_goal_summary": "",
                "reader_goals": [],
            }
            state["curator_reader_goals"] = {}
            state["current_agent"] = self.name
            self._save_outputs(state)
            return state

        if state.get("reader_goals") and options.get("reader_goals_oracle_path"):
            log_agent_info(self.name, "using preloaded reader goals oracle; skipping planner LLM")
            state["current_agent"] = self.name
            self._save_outputs(state)
            return state

        if not structured_sections:
            log_agent_warning(self.name, "missing structured_sections; using fallback reader goals")
            state["reader_goals"] = self._fallback_goals(state)
            state["current_agent"] = self.name
            self._save_outputs(state)
            return state

        log_agent_info(self.name, "planning global reader goals")
        fallback = self._fallback_goals(state)
        try:
            agent = LangGraphAgent(
                "reader-centered scientific poster goal planner",
                state["text_model"],
                state,
                self.name,
            )
            prompt = Template(self.prompt).render(
                structured_sections=json.dumps(self._paper_context(structured_sections), indent=2),
                narrative_content=json.dumps(narrative_content, indent=2),
                classified_visuals=json.dumps(classified_visuals, indent=2),
                available_visuals=json.dumps(self._visual_context(state), indent=2),
            )
            response = agent.step(prompt)
            state["tokens"].add_text(response.input_tokens, response.output_tokens)
            reader_goals = self._normalize_goals(extract_json(response.content), fallback)
        except Exception as exc:
            log_agent_warning(self.name, f"goal planning failed, using fallback goals: {exc}")
            reader_goals = fallback

        state["reader_goals"] = reader_goals
        state["current_agent"] = self.name
        self._save_outputs(state)
        log_agent_success(self.name, f"planned {len(reader_goals.get('reader_goals', []))} reader goals")
        return state

    def _paper_context(self, structured_sections: Dict[str, Any]) -> Dict[str, Any]:
        paper_sections = []
        for idx, section in enumerate(structured_sections.get("paper_sections", [])[:12]):
            content = section.get("content", "")
            paper_sections.append({
                "source_id": f"paper_section_{idx + 1}",
                "section_name": section.get("section_name", f"Section {idx + 1}"),
                "section_type": section.get("section_type", "unknown"),
                "content_excerpt": self._truncate(content, 140),
            })
        return {
            "title": structured_sections.get("title", ""),
            "abstract": self._truncate(structured_sections.get("abstract", ""), 180),
            "paper_sections": paper_sections,
        }

    def _visual_context(self, state: PosterState) -> Dict[str, Any]:
        visuals: Dict[str, Any] = {}
        for image_id, image in (state.get("images") or {}).items():
            visuals[f"figure_{image_id}"] = {
                "type": "figure",
                "caption": image.get("caption", ""),
                "aspect": image.get("aspect", 1.0),
            }
        for table_id, table in (state.get("tables") or {}).items():
            visuals[f"table_{table_id}"] = {
                "type": "table",
                "caption": table.get("caption", ""),
                "aspect": table.get("aspect", 1.0),
            }
        return visuals

    def _fallback_goals(self, state: PosterState) -> Dict[str, Any]:
        narrative = state.get("narrative_content") or {}
        classified = state.get("classified_visuals") or {}
        key_visual = classified.get("key_visual")
        goals = [
            self._goal("g1", "skim_5s", "problem", "must",
                       "What research problem does this paper address?",
                       narrative.get("because") or narrative.get("Because") or "The poster should make the research problem explicit.",
                       ["paper_section_1"], []),
            self._goal("g2", "skim_5s", "method", "must",
                       "What is the core technical idea?",
                       narrative.get("therefore") or narrative.get("Therefore") or "The poster should summarize the core method.",
                       ["paper_section_2"], [key_visual] if key_visual else []),
            self._goal("g3", "understand_30s", "result", "must",
                       "What evidence shows that the method works?",
                       "The poster should expose the main experimental evidence and strongest result.",
                       ["paper_section_3"], []),
            self._goal("g4", "understand_30s", "contribution", "should",
                       "What is the paper's main contribution?",
                       narrative.get("and_but_therefore") or "The poster should communicate the paper's main contribution.",
                       ["paper_section_1"], [key_visual] if key_visual else []),
            self._goal("g5", "deep_read", "evidence", "should",
                       "Which figure or table supports the main claim?",
                       "The poster should connect claims to visible figures or tables.",
                       ["paper_section_4"], []),
        ]
        return {
            "reader_goal_summary": "Fallback reader goals derived from narrative and visual metadata.",
            "reader_goals": goals,
        }

    def _goal(
        self,
        goal_id: str,
        stage: str,
        answer_type: str,
        priority: str,
        question: str,
        expected_answer: str,
        source_evidence: List[str],
        required_visuals: List[str],
    ) -> Dict[str, Any]:
        return {
            "goal_id": goal_id,
            "stage": stage,
            "question": question,
            "expected_answer": expected_answer,
            "answer_type": answer_type,
            "priority": priority,
            "source_evidence": [item for item in source_evidence if item],
            "required_visuals": [item for item in required_visuals if item],
            "poster_design_hint": "Make this answer directly recoverable from a poster section.",
        }

    def _normalize_goals(self, parsed: Dict[str, Any], fallback: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(parsed, dict):
            return fallback

        raw_goals = parsed.get("reader_goals") or parsed.get("goals") or []
        if not isinstance(raw_goals, list):
            raw_goals = []

        normalized = []
        for idx, goal in enumerate(raw_goals[:15]):
            if not isinstance(goal, dict):
                continue
            stage = goal.get("stage") or "understand_30s"
            if stage not in {"skim_5s", "understand_30s", "deep_read"}:
                stage = "understand_30s"
            priority = goal.get("priority") or "should"
            if priority not in {"must", "should", "nice"}:
                priority = "should"
            goal_id = str(goal.get("goal_id") or f"g{idx + 1}")
            normalized.append({
                "goal_id": goal_id,
                "stage": stage,
                "question": str(goal.get("question") or ""),
                "expected_answer": str(goal.get("expected_answer") or ""),
                "answer_type": str(goal.get("answer_type") or "unknown"),
                "priority": priority,
                "source_evidence": self._as_list(goal.get("source_evidence") or goal.get("evidence_ids")),
                "required_visuals": self._as_list(goal.get("required_visuals") or goal.get("visual_ids")),
                "poster_design_hint": str(goal.get("poster_design_hint") or ""),
            })

        if len(normalized) < 5:
            return fallback
        return {
            "reader_goal_summary": parsed.get("reader_goal_summary") or parsed.get("summary") or "",
            "reader_goals": normalized,
            "coverage_requirements": parsed.get("coverage_requirements") or {},
        }

    def _as_list(self, value: Any) -> List[str]:
        if value is None:
            return []
        if isinstance(value, list):
            return [str(item) for item in value if item]
        return [str(value)]

    def _truncate(self, text: str, max_words: int) -> str:
        words = (text or "").split()
        if len(words) <= max_words:
            return " ".join(words)
        return " ".join(words[:max_words])

    def _save_outputs(self, state: PosterState):
        output_dir = Path(state["output_dir"]) / "content"
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "reader_goals.json", "w", encoding="utf-8") as f:
            json.dump(state.get("reader_goals") or {}, f, indent=2)


class GoalCoverageEvaluator:
    """Scores how well the curator storyboard covers global reader goals."""

    def __init__(self):
        self.name = "goal_coverage_evaluator"
        self.prompt = load_prompt("config/prompts/goal_coverage_evaluator.txt")

    def __call__(self, state: PosterState) -> PosterState:
        reader_goals = state.get("reader_goals") or {}
        story_board = state.get("story_board") or {}
        goals = reader_goals.get("reader_goals") if isinstance(reader_goals, dict) else []
        if not reader_goals or not goals or not story_board:
            report = {
                "status": "skipped",
                "reason": "missing_or_empty_reader_goals_or_story_board",
                "source": "goal_coverage_evaluator",
            }
            state["goal_coverage_report"] = report
            state["raw_goal_coverage_report"] = report
            self._save_outputs(state)
            return state

        log_agent_info(self.name, "evaluating storyboard coverage of reader goals")
        deterministic = self._deterministic_report(reader_goals, story_board)
        try:
            agent = LangGraphAgent(
                "VLM-style reader-goal coverage judge for scientific poster storyboards",
                state.get("vision_model") or state["text_model"],
                state,
                self.name,
            )
            prompt = Template(self.prompt).render(
                reader_goals=json.dumps(reader_goals, indent=2),
                paper_context=json.dumps(self._paper_context(state), indent=2),
                story_board=json.dumps(story_board, indent=2),
                deterministic_coverage=json.dumps(deterministic, indent=2),
            )
            response = agent.step(prompt)
            state["tokens"].add_text(response.input_tokens, response.output_tokens)
            parsed = extract_json(response.content)
            report = self._merge_report(parsed, deterministic)
        except Exception as exc:
            log_agent_warning(self.name, f"coverage evaluation failed, using deterministic report: {exc}")
            report = deterministic

        state["goal_coverage_report"] = report
        report["overall_score"] = round(self._as_float(report.get("overall_score"), 0.0), 4)
        report["must_goal_coverage"] = round(self._as_float(report.get("must_goal_coverage"), 0.0), 4)
        state["raw_goal_coverage_report"] = report
        state["current_agent"] = self.name
        self._save_outputs(state)
        log_agent_success(self.name, f"goal coverage score={report.get('overall_score', 0):.3f}")
        return state

    def _paper_context(self, state: PosterState) -> Dict[str, Any]:
        structured = state.get("structured_sections") or {}
        sections = []
        for idx, section in enumerate(structured.get("paper_sections", [])[:8]):
            sections.append({
                "source_id": f"paper_section_{idx + 1}",
                "section_name": section.get("section_name", f"Section {idx + 1}"),
                "section_type": section.get("section_type", "unknown"),
                "content_excerpt": self._truncate(section.get("content", ""), 80),
            })
        return {
            "title": structured.get("title", ""),
            "abstract": self._truncate(structured.get("abstract", ""), 120),
            "paper_sections": sections,
        }

    def _deterministic_report(self, reader_goals: Dict[str, Any], story_board: Dict[str, Any]) -> Dict[str, Any]:
        goals = reader_goals.get("reader_goals") or []
        sections = story_board.get("spatial_content_plan", {}).get("sections", [])
        goal_map = {}
        for section in sections:
            for goal_id in self._as_list(section.get("answers_reader_goals")):
                goal_map.setdefault(goal_id, []).append(section.get("section_id", "unknown"))

        covered = []
        weak = []
        missing = []
        stage_counts: Dict[str, Dict[str, int]] = {}
        for goal in goals:
            goal_id = str(goal.get("goal_id", ""))
            stage = goal.get("stage", "understand_30s")
            stage_counts.setdefault(stage, {"covered": 0, "total": 0})
            stage_counts[stage]["total"] += 1
            if goal_id and goal_id in goal_map:
                covered.append(goal_id)
                stage_counts[stage]["covered"] += 1
            elif self._goal_text_matches(goal, sections):
                weak.append(goal_id)
                stage_counts[stage]["covered"] += 1
            else:
                missing.append(goal_id)

        must_goals = [g for g in goals if g.get("priority") == "must"]
        must_ids = {str(g.get("goal_id", "")) for g in must_goals}
        must_covered = [gid for gid in covered + weak if gid in must_ids]
        overall = len(covered) + 0.5 * len(weak)
        overall_score = overall / max(len(goals), 1)
        must_score = len(must_covered) / max(len(must_goals), 1)
        stage_scores = {
            stage: round(v["covered"] / max(v["total"], 1), 4)
            for stage, v in stage_counts.items()
        }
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
                "rationale": "Deterministic goal-id and keyword matching.",
            })
        return {
            "status": "complete",
            "overall_score": round(overall_score, 4),
            "must_goal_coverage": round(must_score, 4),
            "stage_scores": stage_scores,
            "covered_goals": covered,
            "weakly_covered_goals": weak,
            "missing_goals": missing,
            "section_goal_map": goal_map,
            "goal_judgments": goal_judgments,
            "revision_suggestions": self._revision_suggestions(missing, goals),
            "source": "deterministic_goal_id_and_keyword_match",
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
                "rationale": "No storyboard section explicitly covers this reader goal.",
            })
        return suggestions

    def _merge_report(self, parsed: Dict[str, Any], deterministic: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(parsed, dict):
            return deterministic

        report = dict(deterministic)
        for key in (
            "overall_score",
            "must_goal_coverage",
            "stage_scores",
            "covered_goals",
            "weakly_covered_goals",
            "missing_goals",
            "section_goal_map",
            "goal_judgments",
            "revision_suggestions",
        ):
            if key in parsed:
                report[key] = parsed[key]
        report["status"] = parsed.get("status", "complete")
        report["llm_rationale"] = parsed.get("rationale") or parsed.get("summary") or ""
        report["deterministic_coverage"] = deterministic
        report["source"] = "llm_goal_coverage_judge"
        return report

    def _as_float(self, value: Any, default: float) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    def _as_list(self, value: Any) -> List[str]:
        if value is None:
            return []
        if isinstance(value, list):
            return [str(item) for item in value if item]
        return [str(value)]

    def _keywords(self, text: str) -> set:
        stopwords = {
            "the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
            "using", "used", "into", "than", "then", "their", "our", "can", "has",
            "have", "between", "through", "based", "paper", "section", "what", "which",
        }
        return {
            token.lower()
            for token in re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}", text or "")
            if token.lower() not in stopwords
        }

    def _truncate(self, text: str, max_words: int) -> str:
        words = (text or "").split()
        if len(words) <= max_words:
            return " ".join(words)
        return " ".join(words[:max_words])

    def _save_outputs(self, state: PosterState):
        output_dir = Path(state["output_dir"]) / "content"
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "goal_coverage_report.json", "w", encoding="utf-8") as f:
            json.dump(state.get("goal_coverage_report") or {}, f, indent=2)
        with open(output_dir / "goal_coverage_report_raw.json", "w", encoding="utf-8") as f:
            json.dump(state.get("raw_goal_coverage_report") or state.get("goal_coverage_report") or {}, f, indent=2)


def reader_goal_planner_node(state: PosterState) -> Dict[str, Any]:
    result = ReaderGoalPlanner()(state)
    return {
        **state,
        "reader_goals": result.get("reader_goals"),
        "tokens": result.get("tokens"),
        "current_agent": result.get("current_agent"),
        "errors": result.get("errors", []),
    }


def goal_coverage_evaluator_node(state: PosterState) -> Dict[str, Any]:
    result = GoalCoverageEvaluator()(state)
    return {
        **state,
        "goal_coverage_report": result.get("goal_coverage_report"),
        "raw_goal_coverage_report": result.get("raw_goal_coverage_report"),
        "tokens": result.get("tokens"),
        "current_agent": result.get("current_agent"),
        "errors": result.get("errors", []),
    }
