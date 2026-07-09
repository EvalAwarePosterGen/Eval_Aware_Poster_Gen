"""Multi-pass reader critic for eval-aware poster generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from jinja2 import Template

from eval_aware_poster_gen.generation.core.agents.eval_metrics import PosterMetricEvaluator, word_count
from eval_aware_poster_gen.generation.core.state.poster_state import PosterState
from eval_aware_poster_gen.utils.langgraph_utils import LangGraphAgent, extract_json, load_prompt
from eval_aware_poster_gen.utils.logging_utils import log_agent_info, log_agent_success, log_agent_warning
from eval_aware_poster_gen.utils.qa_utils import generate_qa_with_state


class MultiPassReaderCritic:
    """Scores a poster from skim, understanding, and deep-read views.

    The critic supports multi-persona reader simulation and optional PaperQuiz
    grounding. When disabled, it falls back to the original single-reviewer
    prompt or the deterministic metric-derived report.
    """

    def __init__(self):
        self.name = "reader_critic"
        self.evaluator = PosterMetricEvaluator()
        self.prompt = load_prompt("config/prompts/reader_critic.txt")
        self.persona_prompt = load_prompt("config/prompts/reader_critic_persona.txt")

    def __call__(self, state: PosterState) -> PosterState:
        log_agent_info(self.name, "running multi-pass reader simulation")
        metric_scores = self.evaluator.evaluate(state)
        state["metric_scores"] = metric_scores
        fallback_report = self._deterministic_report(state, metric_scores)

        report = fallback_report
        if self._should_use_llm(state):
            try:
                if self._should_use_personas(state):
                    report = self._persona_report(state, metric_scores, fallback_report)
                else:
                    report = self._llm_report(state, metric_scores, fallback_report)
            except Exception as exc:
                log_agent_warning(self.name, f"LLM reader critic failed, using deterministic report: {exc}")

        report["reader_todos"] = self._reader_todos(report)
        state["reader_critic_report"] = report
        state["current_agent"] = self.name
        self._save_outputs(state)
        log_agent_success(
            self.name,
            f"reader critic complete, paperquiz={report.get('overall_scores', {}).get('paperquiz_readiness', 0):.2f}",
        )
        return state

    def _reader_critic_config(self) -> Dict[str, Any]:
        return self.evaluator.config.get("eval_aware", {}).get("reader_critic", {})

    def _should_use_llm(self, state: PosterState) -> bool:
        options = state.get("eval_aware_options") or {}
        if options.get("disable_llm_reader_critic"):
            return False
        return bool(self._reader_critic_config().get("use_llm", True))

    def _should_use_personas(self, state: PosterState) -> bool:
        options = state.get("eval_aware_options") or {}
        if options.get("disable_reader_personas"):
            return False
        config = self._reader_critic_config()
        return bool(config.get("use_personas", True)) and bool(config.get("personas"))

    def _should_use_qa(self, state: PosterState) -> bool:
        options = state.get("eval_aware_options") or {}
        if options.get("disable_qa_grounding"):
            return False
        return bool(self._reader_critic_config().get("use_qa_grounding", True))

    def _personas(self) -> List[Dict[str, Any]]:
        return list(self._reader_critic_config().get("personas") or [])

    def _ensure_qa_items(self, state: PosterState) -> List[Dict[str, Any]]:
        """Return PaperQuiz items, preferring preloaded questions."""
        existing = state.get("qa_items")
        if existing:
            return existing.get("questions", []) if isinstance(existing, dict) else existing
        if not self._should_use_qa(state):
            return []
        sections = state.get("structured_sections")
        if not sections:
            log_agent_warning(self.name, "no structured_sections available for QA grounding; skipping QA")
            return []
        try:
            paper_text = json.dumps(sections, indent=2)[:28000]
            qa = generate_qa_with_state(paper_text, state, agent_name=self.name)
            state["qa_items"] = qa
            questions = qa.get("questions", []) if isinstance(qa, dict) else []
            log_agent_info(self.name, f"generated {len(questions)} PaperQuiz questions for grounding")
            return questions
        except Exception as exc:
            log_agent_warning(self.name, f"QA generation failed, continuing without QA grounding: {exc}")
            return []

    def _layout_context(self, state: PosterState) -> Dict[str, Any]:
        """Compact current layout JSON for critic prompts."""
        layout = state.get("styled_layout") or state.get("design_layout") or []
        fields = {
            "id",
            "type",
            "section_id",
            "x",
            "y",
            "width",
            "height",
            "font_family",
            "font_size",
            "font_color",
            "section_title",
            "visual_id",
            "importance_level",
            "priority",
        }
        compact_layout = [{k: v for k, v in element.items() if k in fields} for element in layout]
        return {
            "poster_size": {
                "width": state.get("poster_width"),
                "height": state.get("poster_height"),
            },
            "layout_json": compact_layout,
            "style_spec": state.get("style_spec") or {},
            "color_scheme": state.get("color_scheme") or {},
            "theme_colors": state.get("theme_colors") or {},
            "column_analysis": state.get("final_column_analysis") or state.get("column_analysis") or {},
        }

    def _persona_report(
        self,
        state: PosterState,
        metric_scores: Dict[str, Any],
        fallback_report: Dict[str, Any],
    ) -> Dict[str, Any]:
        personas = self._personas()
        qa_items = self._ensure_qa_items(state)
        story_board = json.dumps(state.get("optimized_story_board") or state.get("story_board") or {}, indent=2)
        layout_context = json.dumps(self._layout_context(state), indent=2)
        metrics_json = json.dumps(metric_scores, indent=2)
        reader_state = json.dumps(state.get("reader_simulation_state") or {}, indent=2)
        qa_json = json.dumps(qa_items, indent=2) if qa_items else ""

        persona_reports: Dict[str, Any] = {}
        for persona in personas:
            persona_id = str(persona.get("id", "reader"))
            try:
                persona_reports[persona_id] = self._run_persona(
                    state,
                    persona,
                    story_board,
                    layout_context,
                    metrics_json,
                    reader_state,
                    qa_json,
                )
            except Exception as exc:
                log_agent_warning(self.name, f"persona '{persona_id}' failed: {exc}")

        if not persona_reports:
            log_agent_warning(self.name, "all personas failed; using deterministic report")
            return fallback_report

        return self._aggregate_personas(persona_reports, personas, qa_items, fallback_report)

    def _run_persona(
        self,
        state: PosterState,
        persona: Dict[str, Any],
        story_board: str,
        layout_context: str,
        metrics_json: str,
        reader_state: str,
        qa_json: str,
    ) -> Dict[str, Any]:
        persona_id = str(persona.get("id", "reader"))
        agent = LangGraphAgent(
            f"scientific poster reader simulation critic role-playing a {persona_id}",
            state["text_model"],
            state,
            self.name,
        )
        prompt = Template(self.persona_prompt).render(
            persona_id=persona_id,
            persona_needs=persona.get("needs", ""),
            story_board=story_board,
            layout_context=layout_context,
            metric_scores=metrics_json,
            reader_state=reader_state,
            qa_items=qa_json,
        )
        response = agent.step(prompt)
        state["tokens"].add_text(response.input_tokens, response.output_tokens)
        return extract_json(response.content)

    def _aggregate_personas(
        self,
        persona_reports: Dict[str, Any],
        personas: List[Dict[str, Any]],
        qa_items: List[Dict[str, Any]],
        fallback_report: Dict[str, Any],
    ) -> Dict[str, Any]:
        weights = {str(p.get("id", "reader")): float(p.get("weight", 1.0)) for p in personas}
        pass_keys = ["skim_5s", "understand_30s", "deep_read"]
        overall_keys = ["paperquiz_readiness", "content_fidelity", "visual_hierarchy", "readability"]

        agg_passes: Dict[str, Any] = {}
        for pass_key in pass_keys:
            score = self._weighted_avg(persona_reports, weights, ["reader_passes", pass_key, "score"])
            agg_passes[pass_key] = {
                "score": round(score, 3),
                "strengths": self._collect_list(persona_reports, ["reader_passes", pass_key, "strengths"]),
                "failures": self._collect_list(persona_reports, ["reader_passes", pass_key, "failures"]),
            }

        agg_overall = {
            key: round(self._weighted_avg(persona_reports, weights, ["overall_scores", key]), 3)
            for key in overall_keys
        }

        qa_coverage = self._aggregate_qa_coverage(persona_reports, weights, qa_items)
        if qa_items:
            agg_overall["paperquiz_readiness"] = round(self._qa_coverage_score(qa_coverage), 3)

        suggestions = self._merge_suggestions(persona_reports)
        return {
            "reader_passes": agg_passes,
            "overall_scores": agg_overall,
            "qa_coverage": qa_coverage,
            "persona_reports": persona_reports,
            "repair_suggestions": (suggestions + fallback_report.get("repair_suggestions", []))[:6],
            "deterministic_metrics": fallback_report.get("deterministic_metrics", {}),
        }

    def _weighted_avg(self, reports: Dict[str, Any], weights: Dict[str, float], path: List[str]) -> float:
        total_weight, acc = 0.0, 0.0
        for persona_id, report in reports.items():
            value: Any = report
            for key in path:
                value = value.get(key, {}) if isinstance(value, dict) else {}
            if isinstance(value, (int, float)):
                weight = weights.get(persona_id, 1.0)
                acc += weight * float(value)
                total_weight += weight
        return acc / total_weight if total_weight else 0.0

    def _collect_list(self, reports: Dict[str, Any], path: List[str]) -> List[str]:
        seen, out = set(), []
        for report in reports.values():
            value: Any = report
            for key in path:
                value = value.get(key, []) if isinstance(value, dict) else []
            for item in value if isinstance(value, list) else []:
                text = str(item).strip()
                if text and text.lower() not in seen:
                    seen.add(text.lower())
                    out.append(text)
        return out[:5]

    def _merge_suggestions(self, reports: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Merge persona repair suggestions, keeping highest priority per action/section."""
        best: Dict[tuple, Dict[str, Any]] = {}
        for report in reports.values():
            for suggestion in report.get("repair_suggestions", []) or []:
                if not isinstance(suggestion, dict):
                    continue
                key = (suggestion.get("action"), suggestion.get("section_id"))
                current = best.get(key)
                if current is None or self._priority(suggestion) < self._priority(current):
                    best[key] = suggestion
        return sorted(best.values(), key=self._priority)[:6]

    def _aggregate_qa_coverage(
        self,
        reports: Dict[str, Any],
        weights: Dict[str, float],
        qa_items: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        coverage: Dict[str, Any] = {}
        for item in qa_items:
            qid = str(item.get("id", "")) if isinstance(item, dict) else str(item)
            if not qid:
                continue
            total_weight, weighted_answerable, confidences, passes = 0.0, 0.0, [], []
            for persona_id, report in reports.items():
                entry = (report.get("qa_coverage") or {}).get(qid)
                if not isinstance(entry, dict):
                    continue
                weight = weights.get(persona_id, 1.0)
                total_weight += weight
                if entry.get("answerable"):
                    weighted_answerable += weight
                confidences.append(float(entry.get("confidence", 0.0)))
                if entry.get("pass"):
                    passes.append(entry.get("pass"))
            if total_weight:
                answerable_ratio = weighted_answerable / total_weight
                coverage[qid] = {
                    "answerable_ratio": round(answerable_ratio, 3),
                    "answerable": answerable_ratio >= 0.5,
                    "avg_confidence": round(sum(confidences) / len(confidences), 3) if confidences else 0.0,
                    "earliest_pass": self._earliest_pass(passes),
                }
        return coverage

    @staticmethod
    def _earliest_pass(passes: List[str]) -> str:
        order = {"skim": 0, "understand": 1, "deep": 2, "none": 3}
        valid = [p for p in passes if p in order]
        return min(valid, key=lambda p: order[p]) if valid else "none"

    def _qa_coverage_score(self, coverage: Dict[str, Any]) -> float:
        if not coverage:
            return 0.0
        return sum(entry.get("answerable_ratio", 0.0) for entry in coverage.values()) / len(coverage)

    def _llm_report(
        self,
        state: PosterState,
        metric_scores: Dict[str, Any],
        fallback_report: Dict[str, Any],
    ) -> Dict[str, Any]:
        agent = LangGraphAgent("scientific poster reader simulation critic", state["text_model"], state, self.name)
        prompt = Template(self.prompt).render(
            story_board=json.dumps(state.get("optimized_story_board") or state.get("story_board") or {}, indent=2),
            layout_context=json.dumps(self._layout_context(state), indent=2),
            metric_scores=json.dumps(metric_scores, indent=2),
            reader_state=json.dumps(state.get("reader_simulation_state") or {}, indent=2),
        )
        response = agent.step(prompt)
        state["tokens"].add_text(response.input_tokens, response.output_tokens)
        parsed = extract_json(response.content)
        return self._merge_reports(parsed, fallback_report)

    def _deterministic_report(self, state: PosterState, metrics: Dict[str, Any]) -> Dict[str, Any]:
        subscores = metrics.get("subscores", {})
        layout = metrics.get("layout", {})
        design = metrics.get("design", {})
        content = metrics.get("content", {})
        reader = metrics.get("reader", {})

        skim_score = self._score_pass([
            reader.get("role_coverage", 0.0),
            1.0 if reader.get("key_visual_visible") else 0.35,
            design.get("typography_hierarchy", 0.0),
        ])
        understand_score = self._score_pass([
            reader.get("paperquiz_coverage_proxy", 0.0),
            content.get("source_fidelity_proxy", 0.0),
            layout.get("layout_health", 0.0),
        ])
        deep_score = self._score_pass([
            content.get("bullet_traceability", 0.0),
            design.get("visual_text_proximity", 0.0),
            design.get("readability_proxy", 0.0),
        ])

        suggestions = self._build_repair_suggestions(state, metrics)
        report = {
            "reader_passes": {
                "skim_5s": {
                    "score": round(skim_score, 3),
                    "strengths": self._strengths(metrics, "skim"),
                    "failures": self._failures(metrics, "skim"),
                },
                "understand_30s": {
                    "score": round(understand_score, 3),
                    "strengths": self._strengths(metrics, "understand"),
                    "failures": self._failures(metrics, "understand"),
                },
                "deep_read": {
                    "score": round(deep_score, 3),
                    "strengths": self._strengths(metrics, "deep"),
                    "failures": self._failures(metrics, "deep"),
                },
            },
            "overall_scores": {
                "paperquiz_readiness": reader.get("paperquiz_coverage_proxy", subscores.get("paperquiz_coverage", 0.0)),
                "content_fidelity": subscores.get("content_fidelity", 0.0),
                "visual_hierarchy": design.get("aesthetic_proxy", 0.0),
                "readability": design.get("readability_proxy", 0.0),
            },
            "repair_suggestions": suggestions,
            "deterministic_metrics": metrics,
        }
        report["reader_todos"] = self._reader_todos(report)
        return report

    def _build_repair_suggestions(self, state: PosterState, metrics: Dict[str, Any]) -> List[Dict[str, Any]]:
        suggestions = []
        story_board = state.get("optimized_story_board") or state.get("story_board") or {}
        sections = story_board.get("spatial_content_plan", {}).get("sections", [])

        if metrics.get("content", {}).get("long_bullet_count", 0) > 0:
            for section in self._sections_with_long_text(sections)[:2]:
                suggestions.append({
                    "action": "compress_section",
                    "section_id": section.get("section_id", "unknown"),
                    "priority": 1,
                    "rationale": "Bullet text exceeds the target word budget.",
                })

        layout = metrics.get("layout", {})
        utilization = layout.get("column_utilization", {})
        if utilization:
            source = max(utilization, key=utilization.get)
            target = min(utilization, key=utilization.get)
            if utilization.get(source, 0.0) - utilization.get(target, 0.0) > 0.25:
                section = self._lowest_risk_section(sections, source, target)
                if section:
                    suggestions.append({
                        "action": "move_section",
                        "section_id": section.get("section_id", "unknown"),
                        "target_column": target,
                        "priority": 2,
                        "rationale": f"Column balance gap is high; move a low-risk section from {source} to {target}.",
                    })

        reader = metrics.get("reader", {})
        if reader.get("paperquiz_coverage_proxy", 0.0) < 0.75:
            section = self._best_section_by_role(sections, {"method", "result", "impact"})
            if section:
                suggestions.append({
                    "action": "emphasize_section",
                    "section_id": section.get("section_id", "unknown"),
                    "target_column": section.get("column_assignment"),
                    "priority": 2,
                    "rationale": "Reader simulation predicts weak problem-method-result recovery.",
                })

        design = metrics.get("design", {})
        if design.get("whitespace_ratio", 1.0) < 0.25:
            section = self._densest_visual_section(sections)
            if section:
                suggestions.append({
                    "action": "reduce_visual",
                    "section_id": section.get("section_id", "unknown"),
                    "priority": 3,
                    "rationale": "White space is low; shrink non-key visuals before dropping content.",
                })

        return suggestions[:5]

    def _merge_reports(self, parsed: Dict[str, Any], fallback: Dict[str, Any]) -> Dict[str, Any]:
        if "reader_passes" not in parsed:
            parsed["reader_passes"] = fallback["reader_passes"]
        if "overall_scores" not in parsed:
            parsed["overall_scores"] = fallback["overall_scores"]
        parsed_suggestions = parsed.get("repair_suggestions") or []
        fallback_suggestions = fallback.get("repair_suggestions") or []
        parsed["repair_suggestions"] = (parsed_suggestions + fallback_suggestions)[:6]
        parsed["deterministic_metrics"] = fallback.get("deterministic_metrics", {})
        return parsed

    def _reader_todos(self, report: Dict[str, Any]) -> List[Dict[str, Any]]:
        todos = []
        for pass_name, pass_report in (report.get("reader_passes") or {}).items():
            for failure in pass_report.get("failures", [])[:2]:
                todos.append({
                    "reader_pass": pass_name,
                    "priority": 1 if pass_name == "skim_5s" else 2 if pass_name == "understand_30s" else 3,
                    "todo": str(failure),
                })
        for suggestion in report.get("repair_suggestions", [])[:4]:
            todos.append({
                "reader_pass": "repair",
                "priority": self._priority(suggestion),
                "todo": f"{suggestion.get('action', 'repair')} {suggestion.get('section_id', '')}: {suggestion.get('rationale', '')}".strip(),
            })
        return todos[:8]

    @staticmethod
    def _priority(item: Dict[str, Any]) -> float:
        try:
            return float(item.get("priority", 99))
        except (TypeError, ValueError):
            return 99.0

    def _score_pass(self, values: List[float]) -> float:
        return sum(values) / max(len(values), 1)

    def _strengths(self, metrics: Dict[str, Any], mode: str) -> List[str]:
        strengths = []
        if metrics.get("reader", {}).get("key_visual_visible"):
            strengths.append("Key visual is present in the reading path.")
        if metrics.get("content", {}).get("source_fidelity_proxy", 0.0) >= 0.8:
            strengths.append("Most sections are grounded in source evidence.")
        if metrics.get("design", {}).get("typography_hierarchy", 0.0) >= 0.8:
            strengths.append("Typography hierarchy is readable.")
        return strengths[:3]

    def _failures(self, metrics: Dict[str, Any], mode: str) -> List[str]:
        failures = []
        if metrics.get("content", {}).get("long_bullet_count", 0):
            failures.append("Some bullets are too long for fast poster reading.")
        if metrics.get("layout", {}).get("overflow_count", 0):
            failures.append("Layout overflow may hide content.")
        if metrics.get("reader", {}).get("paperquiz_coverage_proxy", 1.0) < 0.75:
            failures.append("Problem-method-result story may be incomplete.")
        if metrics.get("design", {}).get("visual_balance", 1.0) < 0.67:
            failures.append("Visual evidence is unevenly distributed across columns.")
        return failures[:4]

    def _sections_with_long_text(self, sections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [
            section for section in sections
            if any(word_count(bullet) > self.evaluator.max_words_per_bullet for bullet in section.get("text_content", []))
        ]

    def _lowest_risk_section(self, sections: List[Dict[str, Any]], source: str, target: str) -> Dict[str, Any]:
        movable = [
            section for section in sections
            if section.get("column_assignment") == source
            and not any(visual.get("is_key_visual") for visual in section.get("visual_assets", []))
        ]
        if not movable:
            return {}
        movable.sort(key=lambda section: (float(section.get("importance_score", 0.5)), len(section.get("visual_assets", []))))
        return movable[0]

    def _best_section_by_role(self, sections: List[Dict[str, Any]], roles: set) -> Dict[str, Any]:
        candidates = [section for section in sections if section.get("design_role") in roles]
        if not candidates:
            return {}
        candidates.sort(key=lambda section: float(section.get("importance_score", 0.5)), reverse=True)
        return candidates[0]

    def _densest_visual_section(self, sections: List[Dict[str, Any]]) -> Dict[str, Any]:
        candidates = [section for section in sections if section.get("visual_assets")]
        if not candidates:
            return {}
        candidates.sort(key=lambda section: (len(section.get("visual_assets", [])), float(section.get("importance_score", 0.5))))
        return candidates[-1]

    def _save_outputs(self, state: PosterState):
        output_dir = Path(state["output_dir"]) / "content"
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "reader_critic_report.json", "w", encoding="utf-8") as f:
            json.dump(state.get("reader_critic_report", {}), f, indent=2)
        with open(output_dir / "metric_scores.json", "w", encoding="utf-8") as f:
            json.dump(state.get("metric_scores", {}), f, indent=2)
        if state.get("qa_items"):
            with open(output_dir / "qa_items.json", "w", encoding="utf-8") as f:
                json.dump(state.get("qa_items", {}), f, indent=2)
