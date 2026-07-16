"""LLM-driven stylist: high-level typography and section-title styling decisions.

Produces a bounded, validated ``style_spec`` that the deterministic layout, font,
and section-title agents consume. The StylistAgent never emits raw geometry or
renderer-unsafe values: font families are whitelisted and font sizes clamped by
``resolve_typography`` so a hallucinated value can never break the renderer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from jinja2 import Template

from eval_aware_poster_gen.generation.core.config.poster_config import load_config, resolve_typography
from eval_aware_poster_gen.generation.core.state.poster_state import PosterState
from eval_aware_poster_gen.utils.langgraph_utils import LangGraphAgent, extract_json, load_prompt
from eval_aware_poster_gen.utils.logging_utils import log_agent_error, log_agent_info, log_agent_success, log_agent_warning

VALID_HIGHLIGHT_ROLES = {"contrast", "theme", "mono_dark"}
VALID_AGGRESSIVENESS = {"low", "medium", "high"}
VALID_BACKGROUND_TREATMENTS = {"none", "title_band"}
VALID_KEY_VISUAL_FRAMES = {"none", "subtle", "strong"}
VALID_SECTION_CONTAINER_STYLES = {"none", "tinted_critical", "outline_critical"}

CLASSIC_FONTS = {
    "title": "Helvetica Neue",
    "authors": "Arial",
    "section_title": "Helvetica Neue",
    "body_text": "Arial",
}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


class StylistAgent:
    """Decides fonts, font sizes, section-title variant, and emphasis rules."""

    def __init__(self):
        self.name = "stylist_agent"
        self.config = load_config()
        self.prompt = load_prompt("config/prompts/stylist.txt")

    def __call__(self, state: PosterState) -> PosterState:
        log_agent_info(self.name, "deciding poster style spec")
        try:
            proposed: Dict[str, Any] = {}
            fallback_events = []
            if self._enabled(state):
                try:
                    proposed = self._llm_proposal(state)
                except Exception as exc:
                    fallback_events.append({"reason": "llm_stylist_failed", "detail": str(exc)[:300]})
                    log_agent_warning(self.name, f"LLM stylist failed, using style profile defaults: {exc}")
            else:
                fallback_events.append({"reason": "stylist_disabled"})
                log_agent_info(self.name, "stylist disabled; using style profile defaults")

            style_spec, distinctness_report = self._finalize(proposed, fallback_events)
            state["style_spec"] = style_spec
            state["style_distinctness_report"] = distinctness_report
            state["current_agent"] = self.name
            self._save_style_outputs(state)
            spec = state["style_spec"]
            log_agent_success(
                self.name,
                f"style spec ready (profile={spec['profile_id']}, variant={spec['section_title_variant']}, title={spec['font_sizes']['title']}pt)",
            )
        except Exception as exc:
            log_agent_error(self.name, f"failed: {exc}")
            state["errors"].append(f"{self.name}: {exc}")
            style_spec, distinctness_report = self._finalize({}, [{"reason": "stylist_exception", "detail": str(exc)[:300]}])
            state["style_spec"] = style_spec
            state["style_distinctness_report"] = distinctness_report
            self._save_style_outputs(state)
        return state

    def _enabled(self, state: PosterState) -> bool:
        options = state.get("eval_aware_options") or {}
        if options.get("disable_stylist"):
            return False
        return bool(self.config.get("stylist", {}).get("enabled", True))

    def _llm_proposal(self, state: PosterState) -> Dict[str, Any]:
        color_scheme = state.get("color_scheme") or {}
        story_board = state.get("story_board") or {}
        sections = story_board.get("spatial_content_plan", {}).get("sections", [])
        typo = self.config["typography"]
        stylist_cfg = self.config.get("stylist", {})
        profile = self.config.get("style_profile", {})
        default_style = self._default_style_spec()

        agent = LangGraphAgent("academic poster stylist", state["text_model"], state, self.name)
        prompt = Template(self.prompt).render(
            venue_hint="scientific conference (e.g. AAAI)",
            allowed_fonts=json.dumps(stylist_cfg.get("allowed_fonts", list(typo["fonts"].values()))),
            size_bounds=json.dumps(typo.get("size_bounds", {})),
            section_title_variants=json.dumps(typo.get("section_title_variants", ["rectangle_left"])),
            profile_id=profile.get("id", default_style["profile_id"]),
            baseline_avoidance=json.dumps(bool(profile.get("baseline_avoidance", False))),
            default_style_spec=json.dumps(default_style, indent=2),
            poster_width=state.get("poster_width"),
            poster_height=state.get("poster_height"),
            section_count=len(sections),
            color_scheme=json.dumps(color_scheme, indent=2),
        )
        response = agent.step(prompt)
        state["tokens"].add_text(response.input_tokens, response.output_tokens)
        return extract_json(response.content)

    def _default_style_spec(self) -> Dict[str, Any]:
        profile = self.config.get("style_profile", {})
        typo = self.config.get("typography", {})
        stylist_cfg = self.config.get("stylist", {})
        base = {
            "profile_id": profile.get("id", "classic"),
            "fonts": dict(typo.get("fonts", {})),
            "font_sizes": dict(typo.get("sizes", {})),
            "section_title_variant": stylist_cfg.get("default_section_title_variant", "rectangle_left"),
            "background_treatment": "none",
            "key_visual_frame": "none",
            "section_container_style": "none",
            "baseline_avoidance": bool(profile.get("baseline_avoidance", False)),
            "emphasis": {"highlight_role": "contrast", "aggressiveness": "medium"},
            "rationale": "",
        }
        return _deep_merge(base, profile.get("default_style_spec") or {})

    def _finalize(self, proposed: Dict[str, Any], fallback_events=None) -> tuple[Dict[str, Any], Dict[str, Any]]:
        """Clamp/whitelist the proposal into a renderer-safe style_spec."""
        fallback_events = list(fallback_events or [])
        profile_default = self._default_style_spec()
        candidate = _deep_merge(profile_default, proposed or {})
        resolved = resolve_typography(self.config, candidate)

        emphasis = candidate.get("emphasis") or {}
        highlight_role = emphasis.get("highlight_role")
        if highlight_role not in VALID_HIGHLIGHT_ROLES:
            highlight_role = profile_default["emphasis"].get("highlight_role", "contrast")
        aggressiveness = emphasis.get("aggressiveness")
        if aggressiveness not in VALID_AGGRESSIVENESS:
            aggressiveness = profile_default["emphasis"].get("aggressiveness", "medium")

        background_treatment = candidate.get("background_treatment", profile_default.get("background_treatment", "none"))
        if background_treatment not in VALID_BACKGROUND_TREATMENTS:
            background_treatment = profile_default.get("background_treatment", "none")

        key_visual_frame = candidate.get("key_visual_frame", profile_default.get("key_visual_frame", "none"))
        if key_visual_frame not in VALID_KEY_VISUAL_FRAMES:
            key_visual_frame = profile_default.get("key_visual_frame", "none")

        section_container_style = candidate.get("section_container_style", profile_default.get("section_container_style", "none"))
        if section_container_style not in VALID_SECTION_CONTAINER_STYLES:
            section_container_style = profile_default.get("section_container_style", "none")

        spec = {
            "profile_id": str(candidate.get("profile_id") or profile_default.get("profile_id") or "classic"),
            "fonts": resolved["fonts"],
            "font_sizes": resolved["sizes"],
            "section_title_variant": resolved["section_title_variant"],
            "background_treatment": background_treatment,
            "key_visual_frame": key_visual_frame,
            "section_container_style": section_container_style,
            "baseline_avoidance": bool(candidate.get("baseline_avoidance", profile_default.get("baseline_avoidance", False))),
            "emphasis": {"highlight_role": highlight_role, "aggressiveness": aggressiveness},
            "rationale": str(candidate.get("rationale", ""))[:500],
        }

        if spec["baseline_avoidance"] and self._looks_like_classic(spec):
            fallback_events.append({"reason": "classic_signature_avoided"})
            safe = profile_default
            safe_resolved = resolve_typography(self.config, safe)
            spec.update({
                "fonts": safe_resolved["fonts"],
                "font_sizes": safe_resolved["sizes"],
                "section_title_variant": safe_resolved["section_title_variant"],
                "background_treatment": safe.get("background_treatment", "title_band"),
                "key_visual_frame": safe.get("key_visual_frame", "subtle"),
                "section_container_style": safe.get("section_container_style", "tinted_critical"),
                "rationale": spec["rationale"] or "Applied style-profile fallback to avoid the classic PosterGen visual signature.",
            })

        report = self._distinctness_report(spec, fallback_events)
        return spec, report

    def _looks_like_classic(self, spec: Dict[str, Any]) -> bool:
        fonts = spec.get("fonts") or {}
        same_fonts = all(fonts.get(key) == value for key, value in CLASSIC_FONTS.items())
        return same_fonts and spec.get("section_title_variant") == "rectangle_left"

    def _distinctness_report(self, spec: Dict[str, Any], fallback_events) -> Dict[str, Any]:
        fonts = spec.get("fonts") or {}
        font_differences = {
            key: {"classic": value, "selected": fonts.get(key), "different": fonts.get(key) != value}
            for key, value in CLASSIC_FONTS.items()
        }
        font_diff_ratio = sum(1 for item in font_differences.values() if item["different"]) / max(1, len(CLASSIC_FONTS))
        variant_diff = spec.get("section_title_variant") != "rectangle_left"
        background_diff = spec.get("background_treatment") != "none"
        frame_diff = spec.get("key_visual_frame") != "none"
        container_diff = spec.get("section_container_style") != "none"
        score = min(
            1.0,
            0.35 * font_diff_ratio
            + 0.25 * float(variant_diff)
            + 0.15 * float(background_diff)
            + 0.15 * float(frame_diff)
            + 0.10 * float(container_diff),
        )
        return {
            "profile_id": spec.get("profile_id"),
            "style_distinctness_score": round(score, 3),
            "font_differences": font_differences,
            "section_title_variant_different": variant_diff,
            "background_treatment_different": background_diff,
            "key_visual_frame_enabled": frame_diff,
            "section_container_style_enabled": container_diff,
            "fallback_events": fallback_events,
            "baseline_reference": {
                "fonts": CLASSIC_FONTS,
                "section_title_variant": "rectangle_left",
                "background_treatment": "none",
                "key_visual_frame": "none",
                "section_container_style": "none",
            },
        }

    def _save_style_outputs(self, state: PosterState):
        output_dir = Path(state["output_dir"]) / "content"
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "style_spec.json", "w", encoding="utf-8") as f:
            json.dump(state.get("style_spec", {}), f, indent=2)
        with open(output_dir / "style_distinctness_report.json", "w", encoding="utf-8") as f:
            json.dump(state.get("style_distinctness_report", {}), f, indent=2)


def stylist_agent_node(state: PosterState) -> Dict[str, Any]:
    result = StylistAgent()(state)
    return {
        **state,
        "style_spec": result.get("style_spec"),
        "style_distinctness_report": result.get("style_distinctness_report"),
        "tokens": result["tokens"],
        "current_agent": result["current_agent"],
        "errors": result["errors"],
    }
