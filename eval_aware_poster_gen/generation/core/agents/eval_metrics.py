"""Deterministic metrics for eval-aware poster optimization."""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple

from eval_aware_poster_gen.generation.core.config.poster_config import load_config


COLUMNS = ("left", "middle", "right")
ROLE_TARGET_COLUMNS = {
    "problem": "left",
    "context": "left",
    "method": "middle",
    "mechanism": "middle",
    "result": "right",
    "impact": "right",
    "takeaway": "right",
}


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9_]+", text or ""))


def section_words(section: Dict[str, Any]) -> int:
    return sum(word_count(item) for item in section.get("text_content", []))


def hex_to_rgb(color: str) -> Optional[Tuple[int, int, int]]:
    if not color or not isinstance(color, str):
        return None
    value = color.strip().lstrip("#")
    if len(value) != 6:
        return None
    try:
        return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)
    except ValueError:
        return None


def contrast_ratio(foreground: str, background: str) -> float:
    fg = hex_to_rgb(foreground)
    bg = hex_to_rgb(background)
    if not fg or not bg:
        return 1.0

    def luminance(rgb: Tuple[int, int, int]) -> float:
        channels = []
        for value in rgb:
            v = value / 255.0
            channels.append(v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4)
        return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]

    l1 = luminance(fg)
    l2 = luminance(bg)
    high, low = max(l1, l2), min(l1, l2)
    return (high + 0.05) / (low + 0.05)


class PosterMetricEvaluator:
    """Scores a poster state against reader, layout, and design proxies."""

    def __init__(self):
        self.config = load_config()
        self.eval_config = self.config.get("eval_aware", {})
        self.max_words_per_bullet = self.eval_config.get("max_words_per_bullet", 25)
        self.target_text_ratio = self.eval_config.get("target_text_area_ratio", 0.20)
        self.target_visual_ratio = self.eval_config.get("target_visual_area_ratio", 0.40)
        self.target_whitespace_ratio = self.eval_config.get("target_whitespace_ratio", 0.40)

    def evaluate(
        self,
        state: Dict[str, Any],
        story_board: Optional[Dict[str, Any]] = None,
        layout_data: Optional[List[Dict[str, Any]]] = None,
        column_analysis: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        story_board = story_board or state.get("optimized_story_board") or state.get("story_board") or {}
        layout_data = layout_data if layout_data is not None else state.get("design_layout") or state.get("initial_layout_data") or []
        column_analysis = column_analysis or state.get("final_column_analysis") or state.get("column_analysis") or {}

        sections = story_board.get("spatial_content_plan", {}).get("sections", [])
        layout_metrics = self._layout_metrics(state, layout_data, column_analysis)
        content_metrics = self._content_metrics(sections)
        reader_metrics = self._reader_metrics(state, sections)
        design_metrics = self._design_metrics(state, sections, layout_data)

        aggregate = self._aggregate(layout_metrics, content_metrics, reader_metrics, design_metrics)
        return {
            "overall_score": round(aggregate["overall_score"], 4),
            "subscores": aggregate["subscores"],
            "layout": layout_metrics,
            "content": content_metrics,
            "reader": reader_metrics,
            "design": design_metrics,
            "issues": self._collect_issues(layout_metrics, content_metrics, reader_metrics, design_metrics),
        }

    def _layout_metrics(
        self,
        state: Dict[str, Any],
        layout_data: List[Dict[str, Any]],
        column_analysis: Dict[str, Any],
    ) -> Dict[str, Any]:
        poster_width = float(state.get("poster_width", 54))
        poster_height = float(state.get("poster_height", 36))
        body_bottom_limit = self._body_bottom_limit(poster_height)
        overflow_elements = []
        overlap_pairs = []

        for element in layout_data:
            right = element.get("x", 0) + element.get("width", 0)
            bottom = element.get("y", 0) + element.get("height", 0)
            enters_bottom_margin = (
                bottom > body_bottom_limit
                and element.get("type") not in {"title", "aff_logo", "conf_logo", "background_band"}
            )
            if right > poster_width or bottom > poster_height or enters_bottom_margin:
                overflow_elements.append({
                    "id": element.get("id") or element.get("section_id") or element.get("type", "unknown"),
                    "type": element.get("type", "unknown"),
                    "right": round(right, 3),
                    "bottom": round(bottom, 3),
                    "reason": (
                        "poster_bounds"
                        if right > poster_width or bottom > poster_height
                        else "bottom_safe_margin"
                    ),
                })

        decorative_types = {"background_band", "section_container", "title_accent_block", "title_accent_line"}
        checkable = [e for e in layout_data if e.get("type") not in decorative_types]
        for index, first in enumerate(checkable):
            for second in checkable[index + 1:]:
                if self._overlap(first, second) and not self._allowed_overlap(first, second):
                    overlap_pairs.append([
                        first.get("id") or first.get("type", "unknown"),
                        second.get("id") or second.get("type", "unknown"),
                    ])

        columns = column_analysis.get("columns", {})
        utilization = {name: columns.get(name, {}).get("utilization_rate", 0.0) for name in COLUMNS}
        if not any(utilization.values()) and layout_data:
            utilization = self._infer_column_utilization(state, layout_data)

        utilization_values = [utilization.get(name, 0.0) for name in COLUMNS]
        max_util = max(utilization_values) if utilization_values else 0.0
        min_util = min(utilization_values) if utilization_values else 0.0
        overflow_penalty = min(1.0, len(overflow_elements) * 0.25 + len(overlap_pairs) * 0.25)
        balance_penalty = clamp((max_util - min_util) / 0.8)
        layout_health_config = self.eval_config.get("layout_health", {})
        target_utilization = float(layout_health_config.get("target_column_utilization", 0.9))
        balance_weight = float(layout_health_config.get("balance_penalty_weight", 0.35))
        target_weight = float(layout_health_config.get("target_penalty_weight", 0.35))
        target_penalty = sum(abs(value - target_utilization) for value in utilization_values) / max(len(utilization_values), 1)
        layout_health = clamp(
            1.0
            - overflow_penalty
            - balance_weight * balance_penalty
            - target_weight * target_penalty
        )

        return {
            "layout_health": round(layout_health, 4),
            "overflow_count": len(overflow_elements),
            "overlap_count": len(overlap_pairs),
            "overflow_elements": overflow_elements[:10],
            "overlap_pairs": overlap_pairs[:10],
            "column_utilization": {k: round(v, 4) for k, v in utilization.items()},
            "column_balance_gap": round(max_util - min_util, 4),
            "target_utilization_error": round(target_penalty, 4),
            "body_bottom_limit": round(body_bottom_limit, 3),
        }

    def _body_bottom_limit(self, poster_height: float) -> float:
        margin = float(
            self.config.get("layout_constants", {}).get(
                "section_bottom_margin",
                self.config.get("layout", {}).get("poster_margin", 1.0),
            )
        )
        return max(0.1, poster_height - max(0.0, margin))

    def _content_metrics(self, sections: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not sections:
            return {
                "source_fidelity_proxy": 0.0,
                "bullet_traceability": 0.0,
                "long_bullet_count": 0,
                "total_bullet_count": 0,
                "sections_with_evidence": 0,
            }

        sections_with_evidence = sum(1 for section in sections if section.get("source_evidence"))
        bullet_total = 0
        traceable_bullets = 0
        long_bullets = 0
        for section in sections:
            bullet_evidence = section.get("bullet_evidence", [])
            for index, bullet in enumerate(section.get("text_content", [])):
                bullet_total += 1
                if word_count(bullet) > self.max_words_per_bullet:
                    long_bullets += 1
                if index < len(bullet_evidence) and bullet_evidence[index].get("source_evidence"):
                    traceable_bullets += 1
                elif section.get("source_evidence"):
                    traceable_bullets += 1

        return {
            "source_fidelity_proxy": round(sections_with_evidence / len(sections), 4),
            "bullet_traceability": round(traceable_bullets / max(bullet_total, 1), 4),
            "long_bullet_count": long_bullets,
            "total_bullet_count": bullet_total,
            "sections_with_evidence": sections_with_evidence,
        }

    def _reader_metrics(self, state: Dict[str, Any], sections: List[Dict[str, Any]]) -> Dict[str, Any]:
        roles = {self._role(section) for section in sections}
        required_roles = {"problem", "method", "result", "impact"}
        role_coverage = len(roles.intersection(required_roles)) / len(required_roles)

        high_importance = [section for section in sections if float(section.get("importance_score", 0.0)) >= 0.75]
        high_with_questions = sum(1 for section in high_importance if section.get("reader_question"))

        key_visual_visible = any(
            visual.get("is_key_visual") or section.get("visual_role") in {"key_method", "key_result"}
            for section in sections
            for visual in section.get("visual_assets", [])
        )
        question_score = high_with_questions / max(len(high_importance), 1)
        reader_goals = state.get("reader_goals") or {}
        goals = reader_goals.get("reader_goals", []) if isinstance(reader_goals, dict) else []
        goal_ids = {str(goal.get("goal_id")) for goal in goals if goal.get("goal_id")}
        covered_goal_ids = set()
        for section in sections:
            answers = section.get("answers_reader_goals") or []
            if isinstance(answers, str):
                answers = [answers]
            covered_goal_ids.update(str(goal_id) for goal_id in answers if str(goal_id) in goal_ids)
        reader_goal_coverage = len(covered_goal_ids) / max(len(goal_ids), 1)

        if goal_ids:
            paperquiz_proxy = clamp(
                0.50 * role_coverage
                + 0.20 * question_score
                + 0.10 * (1.0 if key_visual_visible else 0.0)
                + 0.20 * reader_goal_coverage
            )
        else:
            paperquiz_proxy = clamp(0.60 * role_coverage + 0.30 * question_score + 0.10 * (1.0 if key_visual_visible else 0.0))

        return {
            "paperquiz_coverage_proxy": round(paperquiz_proxy, 4),
            "role_coverage": round(role_coverage, 4),
            "covered_roles": sorted(roles),
            "high_importance_question_score": round(question_score, 4),
            "key_visual_visible": key_visual_visible,
            "reader_goal_coverage": round(reader_goal_coverage, 4),
            "reader_goal_count": len(goal_ids),
            "covered_reader_goals": sorted(covered_goal_ids),
            "missing_reader_goals": sorted(goal_ids - covered_goal_ids),
        }

    def _design_metrics(
        self,
        state: Dict[str, Any],
        sections: List[Dict[str, Any]],
        layout_data: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        poster_area = max(float(state.get("poster_width", 54)) * float(state.get("poster_height", 36)), 1.0)
        text_area = sum(e.get("width", 0) * e.get("height", 0) for e in layout_data if e.get("type") in {"text", "title", "section_title"})
        visual_area = sum(e.get("width", 0) * e.get("height", 0) for e in layout_data if e.get("type") in {"visual", "conf_logo", "aff_logo"})

        if not layout_data:
            total_words = sum(section_words(section) for section in sections)
            total_visuals = sum(len(section.get("visual_assets", [])) for section in sections)
            text_area = min(poster_area * 0.45, total_words * 0.9)
            visual_area = min(poster_area * 0.55, total_visuals * poster_area * 0.09)

        text_ratio = clamp(text_area / poster_area)
        visual_ratio = clamp(visual_area / poster_area)
        whitespace_ratio = clamp(1.0 - text_ratio - visual_ratio)

        ratio_score = 1.0 - (
            abs(text_ratio - self.target_text_ratio)
            + abs(visual_ratio - self.target_visual_ratio)
            + abs(whitespace_ratio - self.target_whitespace_ratio)
        ) / 1.2
        ratio_score = clamp(ratio_score)

        column_visuals = {name: 0 for name in COLUMNS}
        for section in sections:
            column = section.get("column_assignment", "left")
            if column in column_visuals:
                column_visuals[column] += len(section.get("visual_assets", []))
        total_section_visuals = sum(column_visuals.values())
        visual_balance = self._optional_visual_balance(column_visuals, total_section_visuals)

        proximity = self._visual_text_proximity(layout_data)
        typography = self._typography_score(layout_data)
        contrast = self._contrast_score(state)

        aesthetic_proxy = clamp(0.30 * ratio_score + 0.25 * visual_balance + 0.20 * proximity + 0.15 * typography + 0.10 * contrast)
        readability = self._readability_score(sections, typography)

        return {
            "aesthetic_proxy": round(aesthetic_proxy, 4),
            "readability_proxy": round(readability, 4),
            "text_area_ratio": round(text_ratio, 4),
            "visual_area_ratio": round(visual_ratio, 4),
            "whitespace_ratio": round(whitespace_ratio, 4),
            "visual_balance": round(visual_balance, 4),
            "visual_optional_policy": "no penalty for absent content visual",
            "missing_visual_penalty_applied": False,
            "visual_text_proximity": round(proximity, 4),
            "typography_hierarchy": round(typography, 4),
            "contrast_score": round(contrast, 4),
        }

    def _aggregate(
        self,
        layout: Dict[str, Any],
        content: Dict[str, Any],
        reader: Dict[str, Any],
        design: Dict[str, Any],
    ) -> Dict[str, Any]:
        source = 0.55 * content["source_fidelity_proxy"] + 0.45 * content["bullet_traceability"]
        subscores = {
            "content_fidelity": round(source, 4),
            "paperquiz_coverage": reader["paperquiz_coverage_proxy"],
            "layout_health": layout["layout_health"],
            "readability": design["readability_proxy"],
            "aesthetic_proxy": design["aesthetic_proxy"],
        }
        weights = self.eval_config.get("score_weights", {})
        default_weights = {
            "content_fidelity": 0.25,
            "paperquiz_coverage": 0.25,
            "layout_health": 0.20,
            "readability": 0.15,
            "aesthetic_proxy": 0.15,
        }
        score = 0.0
        for key, default_weight in default_weights.items():
            score += float(weights.get(key, default_weight)) * subscores[key]
        return {"overall_score": clamp(score), "subscores": subscores}

    def _collect_issues(
        self,
        layout: Dict[str, Any],
        content: Dict[str, Any],
        reader: Dict[str, Any],
        design: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        issues = []
        if layout["overflow_count"]:
            issues.append({"type": "overflow", "severity": "high", "message": "One or more elements overflow poster bounds."})
        if layout["overlap_count"]:
            issues.append({"type": "overlap", "severity": "high", "message": "Non-container elements overlap."})
        if content["long_bullet_count"]:
            issues.append({"type": "text_density", "severity": "medium", "message": "Some bullets exceed the target word budget."})
        if reader["paperquiz_coverage_proxy"] < 0.75:
            issues.append({"type": "reader_coverage", "severity": "medium", "message": "Reader simulation predicts weak PaperQuiz coverage."})
        if reader.get("reader_goal_count", 0) and reader.get("reader_goal_coverage", 0.0) < 0.75:
            issues.append({"type": "reader_goal_coverage", "severity": "medium", "message": "Storyboard misses one or more planned reader goals."})
        if design["visual_balance"] < 0.67:
            issues.append({"type": "visual_balance", "severity": "medium", "message": "Visual evidence is concentrated in too few columns."})
        if design["whitespace_ratio"] < 0.25:
            issues.append({"type": "white_space", "severity": "medium", "message": "Poster is likely too dense."})
        return issues

    def _optional_visual_balance(self, column_visuals: Dict[str, int], total_visuals: int) -> float:
        """Score concentration only; absence of optional content visuals is neutral."""
        if total_visuals <= 1:
            return 1.0
        max_fraction = max(column_visuals.values()) / max(total_visuals, 1)
        return clamp(1.0 - max(0.0, max_fraction - 0.75) / 0.25)

    def _infer_column_utilization(self, state: Dict[str, Any], layout_data: List[Dict[str, Any]]) -> Dict[str, float]:
        margin = self.config["layout"]["poster_margin"]
        spacing = self.config["layout"]["column_spacing"]
        title_fraction = self.config["layout"]["title_height_fraction"]
        poster_width = float(state.get("poster_width", 54))
        poster_height = float(state.get("poster_height", 36))
        effective_height = poster_height - 2 * margin
        title_region_height = effective_height * title_fraction
        available_height = self._body_bottom_limit(poster_height) - (margin + title_region_height)
        column_width = (poster_width - 2 * margin - 2 * spacing) / 3
        x_positions = {
            "left": margin,
            "middle": margin + column_width + spacing,
            "right": margin + 2 * (column_width + spacing),
        }
        grouped = {name: [] for name in COLUMNS}
        for element in layout_data:
            if element.get("type") != "section_container":
                continue
            x_value = element.get("x", 0)
            if x_value < (x_positions["left"] + x_positions["middle"]) / 2:
                grouped["left"].append(element)
            elif x_value < (x_positions["middle"] + x_positions["right"]) / 2:
                grouped["middle"].append(element)
            else:
                grouped["right"].append(element)

        utilization = {}
        for name, elements in grouped.items():
            if not elements:
                utilization[name] = 0.0
                continue
            top = min(element.get("y", 0) for element in elements)
            bottom = max(element.get("y", 0) + element.get("height", 0) for element in elements)
            utilization[name] = (bottom - top) / max(available_height, 0.1)
        return utilization

    def _visual_text_proximity(self, layout_data: List[Dict[str, Any]]) -> float:
        visuals = [e for e in layout_data if e.get("type") == "visual"]
        texts = [e for e in layout_data if e.get("type") == "text"]
        if not visuals:
            return 0.0
        scores = []
        for visual in visuals:
            visual_section = self._section_from_element(visual)
            same_section_texts = [text for text in texts if self._section_from_element(text) == visual_section]
            if not same_section_texts:
                scores.append(0.25)
                continue
            best_gap = min(abs(text.get("y", 0) - (visual.get("y", 0) + visual.get("height", 0))) for text in same_section_texts)
            scores.append(clamp(1.0 - best_gap / 2.0))
        return sum(scores) / len(scores)

    def _typography_score(self, layout_data: List[Dict[str, Any]]) -> float:
        if not layout_data:
            return 0.75
        title_sizes = [e.get("font_size", 0) for e in layout_data if e.get("type") == "title"]
        section_sizes = [e.get("font_size", 0) for e in layout_data if e.get("type") == "section_title"]
        body_sizes = [e.get("font_size", 0) for e in layout_data if e.get("type") == "text"]
        title = max(title_sizes) if title_sizes else self.config["typography"]["sizes"]["title"]
        section = max(section_sizes) if section_sizes else self.config["typography"]["sizes"]["section_title"]
        body = max(body_sizes) if body_sizes else self.config["typography"]["sizes"]["body_text"]
        hierarchy_ok = title > section > body >= self.config["typography"]["sizes"]["min_font_size"]
        ratio_score = clamp((title / max(body, 1) - 1.5) / 1.2)
        return clamp((0.65 if hierarchy_ok else 0.35) + 0.35 * ratio_score)

    def _contrast_score(self, state: Dict[str, Any]) -> float:
        scheme = state.get("color_scheme") or {}
        text = scheme.get("text", "#000000")
        bg = scheme.get("background", "#FFFFFF")
        theme = scheme.get("theme", "#1E3A8A")
        body_ratio = contrast_ratio(text, bg)
        theme_ratio = contrast_ratio("#FFFFFF", theme)
        return clamp((min(body_ratio, 7.0) / 7.0) * 0.65 + (min(theme_ratio, 7.0) / 7.0) * 0.35)

    def _readability_score(self, sections: List[Dict[str, Any]], typography_score: float) -> float:
        bullet_total = 0
        long_bullets = 0
        section_density_penalty = 0.0
        for section in sections:
            bullets = section.get("text_content", [])
            bullet_total += len(bullets)
            long_bullets += sum(1 for bullet in bullets if word_count(bullet) > self.max_words_per_bullet)
            if len(bullets) > 5:
                section_density_penalty += 0.08
        long_penalty = long_bullets / max(bullet_total, 1)
        return clamp(0.55 * (1.0 - long_penalty) + 0.35 * typography_score + 0.10 * (1.0 - clamp(section_density_penalty)))

    def _overlap(self, first: Dict[str, Any], second: Dict[str, Any]) -> bool:
        return not (
            first.get("x", 0) + first.get("width", 0) <= second.get("x", 0)
            or second.get("x", 0) + second.get("width", 0) <= first.get("x", 0)
            or first.get("y", 0) + first.get("height", 0) <= second.get("y", 0)
            or second.get("y", 0) + second.get("height", 0) <= first.get("y", 0)
        )

    def _allowed_overlap(self, first: Dict[str, Any], second: Dict[str, Any]) -> bool:
        ids = {first.get("type"), second.get("type")}
        if "title_accent_block" in ids and "section_title" in ids:
            return True
        if "conf_logo" in ids and "aff_logo" in ids:
            return False
        return False

    def _section_from_element(self, element: Dict[str, Any]) -> str:
        if element.get("section_id"):
            return element["section_id"]
        element_id = element.get("id", "")
        if element_id.endswith("_text"):
            return element_id[:-5]
        if "_" in element_id:
            return "_".join(element_id.split("_")[:-1])
        return element_id

    def _role(self, section: Dict[str, Any]) -> str:
        role = section.get("design_role")
        if role:
            return role
        title = (section.get("section_title") or "").lower()
        if any(key in title for key in ("method", "approach", "model", "framework", "algorithm")):
            return "method"
        if any(key in title for key in ("result", "experiment", "evaluation", "performance")):
            return "result"
        if any(key in title for key in ("conclusion", "impact", "future")):
            return "impact"
        if any(key in title for key in ("intro", "problem", "motivation", "background")):
            return "problem"
        return section.get("column_assignment", "left")


