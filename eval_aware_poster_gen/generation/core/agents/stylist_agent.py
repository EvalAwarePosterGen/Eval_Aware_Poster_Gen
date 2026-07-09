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
            if self._enabled(state):
                try:
                    proposed = self._llm_proposal(state)
                except Exception as exc:
                    log_agent_warning(self.name, f"LLM stylist failed, using config defaults: {exc}")
            else:
                log_agent_info(self.name, "stylist disabled; using config defaults")

            state["style_spec"] = self._finalize(proposed)
            state["current_agent"] = self.name
            self._save_style_spec(state)
            spec = state["style_spec"]
            log_agent_success(
                self.name,
                f"style spec ready (variant={spec['section_title_variant']}, title={spec['font_sizes']['title']}pt)",
            )
        except Exception as exc:
            log_agent_error(self.name, f"failed: {exc}")
            state["errors"].append(f"{self.name}: {exc}")
            state["style_spec"] = self._finalize({})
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

        agent = LangGraphAgent("academic poster stylist", state["text_model"], state, self.name)
        prompt = Template(self.prompt).render(
            venue_hint="scientific conference (e.g. AAAI)",
            allowed_fonts=json.dumps(stylist_cfg.get("allowed_fonts", list(typo["fonts"].values()))),
            size_bounds=json.dumps(typo.get("size_bounds", {})),
            section_title_variants=json.dumps(typo.get("section_title_variants", ["rectangle_left"])),
            poster_width=state.get("poster_width"),
            poster_height=state.get("poster_height"),
            section_count=len(sections),
            color_scheme=json.dumps(color_scheme, indent=2),
        )
        response = agent.step(prompt)
        state["tokens"].add_text(response.input_tokens, response.output_tokens)
        return extract_json(response.content)

    def _finalize(self, proposed: Dict[str, Any]) -> Dict[str, Any]:
        """Clamp/whitelist the proposal into a renderer-safe style_spec."""
        resolved = resolve_typography(self.config, proposed)

        emphasis = proposed.get("emphasis") or {}
        highlight_role = emphasis.get("highlight_role")
        if highlight_role not in VALID_HIGHLIGHT_ROLES:
            highlight_role = "contrast"
        aggressiveness = emphasis.get("aggressiveness")
        if aggressiveness not in VALID_AGGRESSIVENESS:
            aggressiveness = "medium"

        return {
            "fonts": resolved["fonts"],
            "font_sizes": resolved["sizes"],
            "section_title_variant": resolved["section_title_variant"],
            "emphasis": {"highlight_role": highlight_role, "aggressiveness": aggressiveness},
            "rationale": str(proposed.get("rationale", ""))[:500],
        }

    def _save_style_spec(self, state: PosterState):
        output_dir = Path(state["output_dir"]) / "content"
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "style_spec.json", "w", encoding="utf-8") as f:
            json.dump(state.get("style_spec", {}), f, indent=2)


def stylist_agent_node(state: PosterState) -> Dict[str, Any]:
    result = StylistAgent()(state)
    return {
        **state,
        "style_spec": result.get("style_spec"),
        "tokens": result["tokens"],
        "current_agent": result["current_agent"],
        "errors": result["errors"],
    }
