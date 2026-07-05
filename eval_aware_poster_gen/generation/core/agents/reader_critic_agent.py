"""Multi-pass reader critic for eval-aware poster generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from jinja2 import Template

from eval_aware_poster_gen.generation.core.agents.eval_metrics import PosterMetricEvaluator
from eval_aware_poster_gen.generation.core.state.poster_state import PosterState
from eval_aware_poster_gen.utils.langgraph_utils import LangGraphAgent, extract_json, load_prompt
from eval_aware_poster_gen.utils.logging_utils import log_agent_error, log_agent_info, log_agent_success, log_agent_warning


class MultiPassReaderCritic:
    """Scores the current poster from skim, understanding, and deep-read views."""

    def __init__(self):
        self.name = "reader_critic"
        self.evaluator = PosterMetricEvaluator()
        self.prompt = load_prompt("config/prompts/reader_critic.txt")

    def __call__(self, state: PosterState) -> PosterState:
        log_agent_info(self.name, "running multi-pass reader simulation")
        metric_scores = self.evaluator.evaluate(state)
        state["metric_scores"] = metric_scores
        fallback_report = self._deterministic_report(state, metric_scores)

        report = fallback_report
        if self._should_use_llm(state):
            try:
                report = self._llm_report(state, metric_scores, fallback_report)
            except Exception as exc:
                log_agent_warning(self.name, f"LLM reader critic failed, using deterministic report: {exc}")

        state["reader_critic_report"] = report
        state["current_agent"] = self.name
        self._save_outputs(state)
        log_agent_success(self.name, f"reader critic complete, paperquiz={report.get('overall_scores', {}).get('paperquiz_readiness', 0):.2f}")
        return state

    def _should_use_llm(self, state: PosterState) -> bool:
        options = state.get("eval_aware_options") or {}
        if options.get("disable_llm_reader_critic"):
            return False
        config = self.evaluator.config.get("eval_aware", {}).get("reader_critic", {})
        return bool(config.get("use_llm", True))

    def _llm_report(
        self,
        state: PosterState,
        metric_scores: Dict[str, Any],
        fallback_report: Dict[str, Any],
    ) -> Dict[str, Any]:
        agent = LangGraphAgent("scientific poster reader simulation critic", state["text_model"], state, self.name)
        prompt = Template(self.prompt).render(
            story_board=json.dumps(state.get("optimized_story_board") or state.get("story_board") or {}, indent=2),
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
        return {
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
        util = layout.get("column_utilization", {})
        if util:
            source = max(util, key=util.get)
            target = min(util, key=util.get)
            if util.get(source, 0.0) - util.get(target, 0.0) > 0.25:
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


