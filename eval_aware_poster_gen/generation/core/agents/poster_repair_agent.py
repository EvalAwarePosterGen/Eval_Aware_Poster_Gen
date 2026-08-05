"""Conservative storyboard repair actions from reader-critic feedback."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any, Dict, List

from eval_aware_poster_gen.generation.core.agents.eval_metrics import ROLE_TARGET_COLUMNS, PosterMetricEvaluator, word_count
from eval_aware_poster_gen.generation.core.config.poster_config import load_config
from eval_aware_poster_gen.generation.core.state.poster_state import PosterState
from eval_aware_poster_gen.utils.logging_utils import log_agent_info, log_agent_success


class PosterRepairAgent:
    """Converts reader-critic suggestions into bounded repair proposals."""

    def __init__(self):
        self.name = "poster_repair"
        self.config = load_config()
        eval_config = self.config.get("eval_aware", {})
        self.max_repairs = eval_config.get("repair", {}).get("max_repairs", 3)
        self.max_words_per_bullet = eval_config.get("max_words_per_bullet", 25)
        self.evaluator = PosterMetricEvaluator()

    def __call__(self, state: PosterState) -> PosterState:
        """Emit repair proposals without changing the storyboard."""
        story_board = state.get("optimized_story_board") or state.get("story_board")
        if not story_board:
            return state

        report = state.get("reader_critic_report") or {}
        suggestions = sorted(
            report.get("repair_suggestions", []),
            key=self._suggestion_sort_key,
        )

        proposals = []
        for suggestion in suggestions:
            if len(proposals) >= self.max_repairs:
                break
            proposal = self._proposal_from_suggestion(story_board, suggestion, state)
            if proposal:
                proposals.append(proposal)

        state["repair_proposals"] = proposals
        state["repair_actions"] = []
        state["current_agent"] = self.name
        self._save_outputs(state)
        log_agent_success(self.name, f"emitted {len(proposals)} layout-safe repair proposals")
        return state

    def apply_direct(self, state: PosterState) -> PosterState:
        """Legacy direct repair mode for ablation only."""
        story_board = state.get("optimized_story_board") or state.get("story_board")
        if not story_board:
            return state

        report = state.get("reader_critic_report") or {}
        suggestions = sorted(
            report.get("repair_suggestions", []),
            key=self._suggestion_sort_key,
        )

        log_agent_info(self.name, f"applying up to {self.max_repairs} reader-critic repairs")
        repaired = copy.deepcopy(story_board)
        actions = []
        for suggestion in suggestions:
            if len(actions) >= self.max_repairs:
                break
            action = self._apply_suggestion(repaired, suggestion, state)
            if action:
                actions.append(action)

        if actions:
            repaired = self._normalize_story_order(repaired)
            state["optimized_story_board"] = repaired
            state["story_board"] = repaired
            state["repair_actions"] = actions
            state["metric_scores"] = self.evaluator.evaluate(state, story_board=repaired)
        else:
            state["repair_actions"] = []

        state["current_agent"] = self.name
        self._save_outputs(state)
        log_agent_success(self.name, f"applied {len(actions)} repairs")
        return state

    def _proposal_from_suggestion(
        self,
        story_board: Dict[str, Any],
        suggestion: Dict[str, Any],
        state: PosterState,
    ) -> Dict[str, Any]:
        action = (suggestion.get("action") or "").strip()
        section_id = suggestion.get("section_id")
        section = self._find_section(story_board, section_id)
        if not section:
            return {}
        if self._reject_visual_entry_content_drop(section, suggestion):
            return {}

        proposal = {
            "action": action,
            "section_id": section_id,
            "priority": int(suggestion.get("priority", 5)),
            "rationale": suggestion.get("rationale", ""),
            "layout_safe_status": "pending",
        }

        if action == "compress_section":
            original = list(section.get("text_content", []))
            budget = section.get("layout_budget", {})
            max_bullets = int(budget.get("max_bullets", 4))
            target_words = min(
                int(budget.get("max_words_per_bullet", self.max_words_per_bullet)),
                self.max_words_per_bullet,
            )
            compressed = [self._trim_bullet(bullet, target_words) for bullet in original[:max_bullets]]
            if compressed == original:
                return {}
            proposal.update({
                "target_text_content": compressed,
                "before_bullets": len(original),
                "after_bullets": len(compressed),
            })
            return proposal

        if action == "move_section":
            target = suggestion.get("target_column")
            if target not in {"left", "middle", "right"}:
                target = ROLE_TARGET_COLUMNS.get(section.get("design_role"))
            if target not in {"left", "middle", "right"}:
                return {}
            if any(visual.get("is_key_visual") for visual in section.get("visual_assets", [])) and target != "middle":
                return {}
            if section.get("column_assignment") == target:
                return {}
            proposal.update({
                "from": section.get("column_assignment"),
                "to": target,
                "requires_layout_validation": True,
            })
            return proposal

        if action == "emphasize_section":
            proposal.update({
                "target_vertical_priority": "top",
                "target_importance_level": 1,
                "target_importance_score": max(float(section.get("importance_score", 0.0)), 0.85),
            })
            return proposal

        if action == "add_takeaway":
            bullets = section.get("text_content", [])
            if len(bullets) >= int(section.get("layout_budget", {}).get("max_bullets", 4)):
                return {}
            narrative = state.get("narrative_content") or {}
            therefore = narrative.get("therefore") or narrative.get("Therefore") or ""
            if not therefore:
                return {}
            takeaway = self._make_takeaway_text(therefore, suggestion)
            if takeaway in bullets:
                return {}
            proposal.update({
                "takeaway_text": takeaway,
                "source_evidence": {
                    "source_type": "narrative_abt",
                    "evidence_id": "narrative_therefore",
                    "evidence_text": therefore,
                    "match_score": 1.0,
                },
                "requires_layout_validation": True,
            })
            return proposal

        if action == "reduce_visual":
            visual_updates = []
            for visual in section.get("visual_assets", []):
                if visual.get("is_key_visual"):
                    continue
                old_scale = float(visual.get("scale_factor", visual.get("scale", 1.0)))
                new_scale = max(0.72, old_scale * 0.85)
                if new_scale < old_scale:
                    visual_updates.append({
                        "visual_id": visual.get("visual_id", "unknown"),
                        "old_scale": old_scale,
                        "new_scale": round(new_scale, 3),
                    })
            if not visual_updates:
                return {}
            proposal["visual_updates"] = visual_updates
            return proposal

        return {}

    def _apply_suggestion(
        self,
        story_board: Dict[str, Any],
        suggestion: Dict[str, Any],
        state: PosterState,
    ) -> Dict[str, Any]:
        action = (suggestion.get("action") or "").strip()
        section_id = suggestion.get("section_id")
        section = self._find_section(story_board, section_id)
        if not section:
            return {}
        if self._reject_visual_entry_content_drop(section, suggestion):
            return {}

        if action == "compress_section":
            return self._compress_section(section, suggestion)
        if action == "move_section":
            return self._move_section(section, suggestion)
        if action == "emphasize_section":
            return self._emphasize_section(section, suggestion)
        if action == "add_takeaway":
            return self._add_takeaway(section, suggestion, state)
        if action == "reduce_visual":
            return self._reduce_visual(section, suggestion)
        return {}

    def _compress_section(self, section: Dict[str, Any], suggestion: Dict[str, Any]) -> Dict[str, Any]:
        original = list(section.get("text_content", []))
        budget = section.get("layout_budget", {})
        max_bullets = int(budget.get("max_bullets", 4))
        target_words = min(int(budget.get("max_words_per_bullet", self.max_words_per_bullet)), self.max_words_per_bullet)
        compressed = [self._trim_bullet(bullet, target_words) for bullet in original[:max_bullets]]
        if compressed == original:
            return {}
        section["text_content"] = compressed
        section["repair_note"] = "compressed_by_reader_critic"
        return {
            "action": "compress_section",
            "section_id": section.get("section_id", "unknown"),
            "before_bullets": len(original),
            "after_bullets": len(compressed),
            "rationale": suggestion.get("rationale", ""),
        }

    def _move_section(self, section: Dict[str, Any], suggestion: Dict[str, Any]) -> Dict[str, Any]:
        target = suggestion.get("target_column")
        if target not in {"left", "middle", "right"}:
            target = ROLE_TARGET_COLUMNS.get(section.get("design_role"))
        if target not in {"left", "middle", "right"}:
            return {}
        if any(visual.get("is_key_visual") for visual in section.get("visual_assets", [])) and target != "middle":
            return {}
        old = section.get("column_assignment")
        if old == target:
            return {}
        section["column_assignment"] = target
        section["repair_note"] = f"moved_by_reader_critic_from_{old}_to_{target}"
        return {
            "action": "move_section",
            "section_id": section.get("section_id", "unknown"),
            "from": old,
            "to": target,
            "rationale": suggestion.get("rationale", ""),
        }

    def _emphasize_section(self, section: Dict[str, Any], suggestion: Dict[str, Any]) -> Dict[str, Any]:
        changed = False
        if section.get("vertical_priority") != "top":
            section["vertical_priority"] = "top"
            changed = True
        if int(section.get("importance_level", 2)) != 1:
            section["importance_level"] = 1
            changed = True
        if float(section.get("importance_score", 0.0)) < 0.85:
            section["importance_score"] = 0.85
            changed = True
        target = ROLE_TARGET_COLUMNS.get(section.get("design_role"))
        if target and section.get("column_assignment") != target and not any(v.get("is_key_visual") for v in section.get("visual_assets", [])):
            section["column_assignment"] = target
            changed = True
        if not changed:
            return {}
        section["repair_note"] = "emphasized_by_reader_critic"
        return {
            "action": "emphasize_section",
            "section_id": section.get("section_id", "unknown"),
            "rationale": suggestion.get("rationale", ""),
        }

    def _add_takeaway(self, section: Dict[str, Any], suggestion: Dict[str, Any], state: PosterState) -> Dict[str, Any]:
        bullets = section.get("text_content", [])
        if len(bullets) >= int(section.get("layout_budget", {}).get("max_bullets", 4)):
            return {}
        narrative = state.get("narrative_content") or {}
        therefore = narrative.get("therefore") or narrative.get("Therefore") or ""
        if not therefore:
            return {}
        takeaway = self._make_takeaway_text(therefore, suggestion)
        if takeaway in bullets:
            return {}
        bullets.append(takeaway)
        section["text_content"] = bullets
        section.setdefault("source_evidence", []).append({
            "source_type": "narrative_abt",
            "evidence_id": "narrative_therefore",
            "evidence_text": therefore,
            "match_score": 1.0,
        })
        section["repair_note"] = "takeaway_added_from_narrative"
        return {
            "action": "add_takeaway",
            "section_id": section.get("section_id", "unknown"),
            "rationale": suggestion.get("rationale", ""),
        }

    def _reduce_visual(self, section: Dict[str, Any], suggestion: Dict[str, Any]) -> Dict[str, Any]:
        visuals = section.get("visual_assets", [])
        if not visuals:
            return {}
        changed = []
        for visual in visuals:
            if visual.get("is_key_visual"):
                continue
            old_scale = float(visual.get("scale_factor", visual.get("scale", 1.0)))
            new_scale = max(0.72, old_scale * 0.85)
            if new_scale < old_scale:
                visual["scale_factor"] = round(new_scale, 3)
                changed.append(visual.get("visual_id", "unknown"))
        if not changed:
            return {}
        section["repair_note"] = "visual_scale_reduced_by_reader_critic"
        return {
            "action": "reduce_visual",
            "section_id": section.get("section_id", "unknown"),
            "visual_ids": changed,
            "rationale": suggestion.get("rationale", ""),
        }

    def _find_section(self, story_board: Dict[str, Any], section_id: str) -> Dict[str, Any]:
        for section in story_board.get("spatial_content_plan", {}).get("sections", []):
            if section.get("section_id") == section_id:
                return section
        return {}

    def _suggestion_sort_key(self, item: Dict[str, Any]) -> tuple:
        try:
            priority = int(item.get("priority", 5))
        except (TypeError, ValueError):
            priority = 5
        action_rank = {
            "compress_section": 0,
            "move_section": 1,
            "emphasize_section": 2,
            "add_takeaway": 2,
            "reduce_visual": 3,
        }.get(item.get("action"), 9)
        pass_rank = {
            "understand_30s": 0,
            "deep_read": 1,
            "skim_5s": 2,
        }.get(item.get("reader_pass"), 3)
        return (priority, action_rank, pass_rank)

    def _reject_visual_entry_content_drop(self, section: Dict[str, Any], suggestion: Dict[str, Any]) -> bool:
        if suggestion.get("reader_pass") != "skim_5s":
            return False
        if suggestion.get("action") != "compress_section":
            return False
        carries_answers = bool(section.get("answers_reader_goals"))
        carries_evidence = bool(section.get("source_evidence") or section.get("bullet_evidence"))
        return carries_answers or carries_evidence

    def _normalize_story_order(self, story_board: Dict[str, Any]) -> Dict[str, Any]:
        sections = story_board.get("spatial_content_plan", {}).get("sections", [])
        priority_rank = {"top": 0, "middle": 1, "bottom": 2}
        column_rank = {"left": 0, "middle": 1, "right": 2}
        sections.sort(key=lambda section: (
            column_rank.get(section.get("column_assignment", "left"), 0),
            priority_rank.get(section.get("vertical_priority", "middle"), 1),
            -float(section.get("importance_score", 0.5)),
            section.get("read_order_index", 999),
        ))
        return story_board

    def _trim_bullet(self, text: str, max_words: int) -> str:
        if word_count(text) <= max_words and not self._ends_with_dangling_terminal(text):
            return text
        bullet_prefix = ""
        stripped = text.strip()
        for prefix in ("•", "-", "*", "◦"):
            if stripped.startswith(prefix):
                bullet_prefix = prefix + " "
                stripped = stripped[len(prefix):].strip()
                break
        label = ""
        match = re.match(r"(\*\*[^*]+\*\*:?)\s*(.*)", stripped)
        if match:
            label = match.group(1) + " "
            stripped = match.group(2)
        keep = max(6, max_words - word_count(label))
        return f"{bullet_prefix}{label}{self._trim_fragment(stripped, keep)}"

    def _make_takeaway_text(self, therefore: str, suggestion: Dict[str, Any]) -> str:
        """Create a short, complete takeaway without chopping evidence mid-sentence."""
        sentence = self._select_takeaway_sentence(therefore, suggestion)
        return self._trim_bullet(f"• **Takeaway:** {sentence}", self.max_words_per_bullet)

    def _select_takeaway_sentence(self, text: str, suggestion: Dict[str, Any]) -> str:
        clean = re.sub(r"\s+", " ", text or "").strip()
        if not clean:
            return clean
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if s.strip()]
        if not sentences:
            return clean

        rationale = " ".join([
            str(suggestion.get("rationale", "")),
            str(suggestion.get("section_id", "")),
            str(suggestion.get("action", "")),
        ]).lower()
        keywords = {
            token
            for token in re.findall(r"[a-z0-9_]+", rationale)
            if len(token) > 3
        }
        if any(token in rationale for token in ("resource", "budget", "constraint", "cost")):
            keywords.update({"budget", "resource", "constraint", "cost", "outreach", "adaptive", "adapts"})
        if any(token in rationale for token in ("result", "gain", "outperform", "baseline")):
            keywords.update({"outperform", "baseline", "more", "found", "budget"})

        def score(sentence: str) -> tuple[float, int]:
            tokens = set(re.findall(r"[a-z0-9_]+", sentence.lower()))
            overlap = len(tokens & keywords)
            fits = word_count(f"• **Takeaway:** {sentence}") <= self.max_words_per_bullet
            return (overlap + (1.0 if fits else 0.0), -word_count(sentence))

        return max(sentences, key=score)

    def _trim_fragment(self, text: str, max_words: int) -> str:
        """Trim a text fragment to a word budget while preserving a usable sentence."""
        clean = re.sub(r"\s+", " ", text or "").strip()
        if word_count(clean) <= max_words and not self._ends_with_dangling_terminal(clean):
            return clean

        words = clean.split()
        best_end = 0
        running = 0
        for index, token in enumerate(words):
            running += word_count(token)
            if running > max_words:
                break
            if re.search(r"[.!?]\)?[\"']?$", token):
                best_end = index + 1
        if best_end >= 6:
            return " ".join(words[:best_end]).strip()

        kept = []
        running = 0
        for token in words:
            token_words = word_count(token)
            if running + token_words > max_words:
                break
            kept.append(token)
            running += token_words
        while kept and self._is_dangling_terminal(kept[-1]):
            kept.pop()
        result = " ".join(kept).rstrip(" ,;:")
        if result and not re.search(r"[.!?]\)?[\"']?$", result):
            result += "."
        return result

    @staticmethod
    def _ends_with_dangling_terminal(text: str) -> bool:
        words = (text or "").split()
        return bool(words) and PosterRepairAgent._is_dangling_terminal(words[-1])

    @staticmethod
    def _is_dangling_terminal(token: str) -> bool:
        return token.strip(" ,;:()[]{}\"'").lower() in {
            "and", "or", "but", "with", "within", "without", "to", "for",
            "of", "in", "on", "at", "by", "from", "as", "using", "than",
            "while", "through", "under", "over", "the", "a", "an", "this",
            "that", "these", "those", "such", "same",
        }

    def _save_outputs(self, state: PosterState):
        output_dir = Path(state["output_dir"]) / "content"
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "repair_actions.json", "w", encoding="utf-8") as f:
            json.dump(state.get("repair_actions") or [], f, indent=2)
        with open(output_dir / "repair_proposals.json", "w", encoding="utf-8") as f:
            json.dump(state.get("repair_proposals") or [], f, indent=2)
        with open(output_dir / "repaired_story_board.json", "w", encoding="utf-8") as f:
            json.dump(state.get("optimized_story_board") or {}, f, indent=2)


