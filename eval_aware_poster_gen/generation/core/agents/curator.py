"""
spatial content planning and story board curation
"""

import json
import re
from pathlib import Path
from typing import Dict, Any, List, Tuple

from eval_aware_poster_gen.generation.core.state.poster_state import PosterState
from eval_aware_poster_gen.utils.langgraph_utils import LangGraphAgent, extract_json, load_prompt
from eval_aware_poster_gen.utils.logging_utils import log_agent_info, log_agent_success, log_agent_error, log_agent_warning
from eval_aware_poster_gen.generation.core.config.poster_config import load_config
from jinja2 import Template

class StoryBoardCurator:
    """creates spatial content plan and story board"""
    
    def __init__(self):
        self.name = "spatial_content_planner"
        self.spatial_planning_prompt = load_prompt("config/prompts/spatial_content_planner.txt")
        self.config = load_config()
        self.validation_config = self.config["validation"]
        self.utilization_config = self.config["utilization_thresholds"]

    def __call__(self, state: PosterState) -> PosterState:
        log_agent_info(self.name, "creating spatial content plan")
        
        try:
            structured_sections = state.get("structured_sections")
            narrative_content = state.get("narrative_content")
            classified_visuals = state.get("classified_visuals")
            reader_goals = state.get("curator_reader_goals")
            if reader_goals is None:
                reader_goals = state.get("reader_goals") or {}

            if not structured_sections:
                log_agent_error(self.name, "missing structured_sections from parser")
                raise ValueError("missing structured_sections from parser")
            if not narrative_content:
                log_agent_error(self.name, "missing narrative_content from parser")
                raise ValueError("missing narrative_content from parser")
            if not classified_visuals:
                log_agent_error(self.name, "missing classified_visuals from parser")
                raise ValueError("missing classified_visuals from parser")

            images, tables, classified_visuals, reader_goals, visual_filter_report = self._filter_visual_inputs(
                state.get("images", {}),
                state.get("tables", {}),
                classified_visuals,
                reader_goals,
            )
            state["visual_grounding_filter_report"] = visual_filter_report
            state["classified_visuals"] = classified_visuals
            state["curator_reader_goals"] = reader_goals
            self._save_visual_filter_report(state)
            if visual_filter_report["rejected_visuals"]:
                log_agent_warning(
                    self.name,
                    f"filtered {len(visual_filter_report['rejected_visuals'])} unsafe visual candidates before curation",
                )
            
            # prepare visual height context for spatial planning
            visual_context = self._prepare_visual_context_for_curator(state, images=images, tables=tables)
            
            story_board, inp, out = self._create_story_board(
                structured_sections, narrative_content, classified_visuals,
                images, tables,
                visual_context, reader_goals, state["text_model"], state
            )
            state["tokens"].add_text(inp, out)
            
            # validate height distribution
            validation_result = self._validate_height_distribution(story_board, visual_context)
            if validation_result["warnings"]:
                log_agent_warning(self.name, f"height validation warnings: {validation_result['warnings']}")
            log_agent_info(self.name, f"column utilizations: {validation_result['column_utilizations']}")
            self._log_reader_goal_coverage(story_board, reader_goals)
            
            state["story_board"] = story_board
            state["current_agent"] = self.name
            
            self._save_story_board(state)
            
            # log story board summary
            sections = story_board.get("spatial_content_plan", {}).get("sections", [])
            total_visuals = sum(len(section.get("visual_assets", [])) for section in sections)
            
            log_agent_success(self.name, f"created story board with {len(sections)} sections")
            log_agent_success(self.name, f"selected {total_visuals} visual assets")

        except Exception as e:
            log_agent_error(self.name, f"failed: {e}")
            state["errors"].append(f"{self.name}: {e}")
            
        return state

    def _create_story_board(self, structured_sections, narrative_content, classified_visuals, images, tables, visual_context, reader_goals, config, state):
        log_agent_info(self.name, "generating spatial content plan")
        agent = LangGraphAgent("expert spatial poster designer", config, state, "curator")
        
        template_data = {
            "structured_sections": json.dumps(structured_sections, indent=2),
            "narrative_content": json.dumps(narrative_content, indent=2),
            "classified_visuals": json.dumps(classified_visuals, indent=2),
            "available_images": json.dumps({k: {"caption": v.get("caption", ""), "aspect": v.get("aspect", 1.0)} 
                                          for k, v in images.items()}, indent=2),
            "available_tables": json.dumps({k: {"caption": v.get("caption", ""), "aspect": v.get("aspect", 1.0)} 
                                          for k, v in tables.items()}, indent=2),
            "available_height_per_column": visual_context["available_height_per_column"],
            "visual_heights_info": json.dumps(visual_context["visual_assets_heights"], indent=2),
            "reader_goals": json.dumps(reader_goals, indent=2)
        }
        
        max_attempts = self.validation_config["max_llm_attempts"]
        for attempt in range(max_attempts):
            try:
                prompt = Template(self.spatial_planning_prompt).render(**template_data)
                agent.reset()
                response = agent.step(prompt)
                
                story_board = extract_json(response.content)
                story_board = self._annotate_key_visual_if_present(story_board, classified_visuals)
                story_board = self._align_story_board_visuals(
                    story_board,
                    images,
                    tables,
                    classified_visuals,
                    state,
                )
                
                if self._validate_story_board(story_board, classified_visuals, visual_context):
                    log_agent_success(self.name, f"successfully created story board on attempt {attempt + 1}")
                    return story_board, response.input_tokens, response.output_tokens
                else:
                    log_agent_warning(self.name, f"attempt {attempt + 1}: validation failed, retrying")
                    
            except Exception as e:
                log_agent_warning(self.name, f"story board attempt {attempt + 1} failed: {e}")
                if attempt == max_attempts - 1:
                    raise ValueError("failed to create story board after multiple attempts")

        raise ValueError("failed to create story board")

    def _filter_visual_inputs(
        self,
        images: Dict[str, Any],
        tables: Dict[str, Any],
        classified_visuals: Dict[str, Any],
        reader_goals: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
        """Remove unsafe content-visual candidates before the LLM can select them.

        A visual with no semantic caption is worse than an absent visual for this
        pipeline: the curator can invent a plausible purpose for a publisher logo
        or UI crop. Keep the policy deterministic and conservative.
        """
        rejected: Dict[str, Dict[str, Any]] = {}

        def reject_visual(visual_id: str, meta: Dict[str, Any], reason: str):
            rejected[visual_id] = {
                "visual_id": visual_id,
                "reason": reason,
                "caption": str(meta.get("caption") or "")[:240],
                "width": meta.get("width"),
                "height": meta.get("height"),
                "aspect": meta.get("aspect"),
            }

        safe_images = {}
        for raw_id, meta in (images or {}).items():
            visual_id = self._normalize_visual_id(raw_id, "figure")
            reason = self._visual_rejection_reason(visual_id, meta or {})
            if reason:
                reject_visual(visual_id, meta or {}, reason)
                continue
            safe_images[raw_id] = meta

        safe_tables = {}
        for raw_id, meta in (tables or {}).items():
            visual_id = self._normalize_visual_id(raw_id, "table")
            reason = self._visual_rejection_reason(visual_id, meta or {}, allow_generic_number=False)
            if reason:
                reject_visual(visual_id, meta or {}, reason)
                continue
            safe_tables[raw_id] = meta

        rejected_ids = set(rejected)
        safe_classified = self._remove_rejected_from_classified(classified_visuals or {}, rejected_ids)
        safe_reader_goals = self._remove_rejected_from_reader_goals(reader_goals or {}, rejected_ids)
        report = {
            "status": "complete",
            "policy": "content visuals are optional; generic captions, publisher logos, UI placeholders, and ungrounded crops are removed before curation",
            "accepted_visual_count": len(safe_images) + len(safe_tables),
            "rejected_visuals": list(rejected.values()),
            "rejected_visual_ids": sorted(rejected_ids),
        }
        return safe_images, safe_tables, safe_classified, safe_reader_goals, report

    def _normalize_visual_id(self, value: Any, default_kind: str = "figure") -> str:
        raw = str(value or "").strip().lower().replace("-", "_")
        if not raw:
            return ""
        match = re.search(r"\b(fig(?:ure)?|table)[_\s.-]*([0-9]+[a-z]?)\b", raw)
        if match:
            kind = "table" if match.group(1).startswith("table") else "figure"
            return f"{kind}_{match.group(2)}"
        if re.fullmatch(r"[0-9]+[a-z]?", raw):
            return f"{default_kind}_{raw}"
        return raw

    def _caption_is_generic(self, caption: str, visual_id: str) -> bool:
        value = " ".join(str(caption or "").strip().lower().split())
        if not value:
            return True
        kind = "table" if str(visual_id).startswith("table_") else "figure"
        return bool(
            re.fullmatch(rf"{kind}\s*[0-9]+[a-z]?", value)
            or re.fullmatch(rf"{kind[:3]}\.?\s*[0-9]+[a-z]?", value)
        )

    def _visual_rejection_reason(
        self,
        visual_id: str,
        meta: Dict[str, Any],
        allow_generic_number: bool = False,
    ) -> str:
        caption = str(meta.get("caption") or "")
        combined = " ".join([
            caption,
            str(meta.get("path") or ""),
            str(meta.get("filename") or ""),
        ]).lower()
        bad_patterns = [
            "check for updates",
            "publisher",
            "springer",
            "elsevier",
            "wiley",
            "bmc",
            "mdpi",
            "frontiers",
            "copyright",
            "creative commons",
            "open access",
            "download",
            "webpage",
            "web page",
            "logo",
        ]
        for pattern in bad_patterns:
            if pattern in combined:
                return f"placeholder_or_logo:{pattern.replace(' ', '_')}"

        if self._caption_is_generic(caption, visual_id) and not allow_generic_number:
            return "generic_or_missing_caption"
        return ""

    def _remove_rejected_from_classified(self, classified_visuals: Dict[str, Any], rejected_ids: set[str]) -> Dict[str, Any]:
        cleaned: Dict[str, Any] = {}
        for category, values in classified_visuals.items():
            if values is None:
                cleaned[category] = values
                continue
            if isinstance(values, list):
                cleaned_values = [
                    value for value in values
                    if self._normalize_visual_id(value) not in rejected_ids
                ]
                cleaned[category] = cleaned_values
            else:
                cleaned[category] = None if self._normalize_visual_id(values) in rejected_ids else values
        return cleaned

    def _remove_rejected_from_reader_goals(self, reader_goals: Dict[str, Any], rejected_ids: set[str]) -> Dict[str, Any]:
        if not isinstance(reader_goals, dict) or not rejected_ids:
            return reader_goals
        cleaned = json.loads(json.dumps(reader_goals))
        for goal in cleaned.get("reader_goals") or []:
            if not isinstance(goal, dict):
                continue
            required = goal.get("required_visuals") or []
            if isinstance(required, str):
                required = [required]
            kept = [
                visual_id for visual_id in required
                if self._normalize_visual_id(visual_id) not in rejected_ids
            ]
            if len(kept) != len(required):
                goal["required_visuals"] = kept
                note = "Rejected unsafe required visuals; satisfy this goal with grounded text or safe visual evidence."
                goal["poster_design_hint"] = f"{goal.get('poster_design_hint', '')} {note}".strip()
        return cleaned

    def _align_story_board_visuals(
        self,
        story_board: Dict[str, Any],
        images: Dict[str, Any],
        tables: Dict[str, Any],
        classified_visuals: Dict[str, Any],
        state: PosterState,
    ) -> Dict[str, Any]:
        if not isinstance(story_board, dict):
            return story_board
        sections = story_board.get("spatial_content_plan", {}).get("sections", [])
        if not isinstance(sections, list) or not sections:
            return story_board

        catalog = self._visual_catalog(images, tables)
        categories = self._visual_categories(classified_visuals or {})
        goal_visual_links = self._reader_goal_visual_links(state)
        actions = []

        for section in list(sections):
            visual_assets = section.get("visual_assets") or []
            if not isinstance(visual_assets, list) or not visual_assets:
                continue

            kept_visuals = []
            for visual in visual_assets:
                if not isinstance(visual, dict):
                    visual = {"visual_id": visual}
                visual_id = self._normalize_visual_id(visual.get("visual_id"))
                if visual.get("is_key_visual"):
                    kept_visuals.append(visual)
                    continue
                current_score = self._section_visual_alignment_score(section, visual, catalog, categories)
                goal_anchor = self._section_goal_visual_anchor(section, visual_id, goal_visual_links)
                best_section = section
                best_score = current_score
                for candidate_section in sections:
                    candidate_score = self._section_visual_alignment_score(candidate_section, visual, catalog, categories)
                    candidate_anchor = self._section_goal_visual_anchor(candidate_section, visual_id, goal_visual_links)
                    if goal_anchor and not candidate_anchor:
                        candidate_score -= 0.20
                    elif candidate_anchor and not goal_anchor:
                        candidate_score += 0.12
                    if candidate_score > best_score:
                        best_score = candidate_score
                        best_section = candidate_section

                if best_score < 0.25 and not goal_anchor:
                    actions.append({
                        "action": "remove_unaligned_visual",
                        "visual_id": visual_id,
                        "from_section": section.get("section_id"),
                        "score": round(current_score, 4),
                        "reason": "no section provides enough caption/text/category support",
                    })
                    continue

                if goal_anchor and best_section is not section:
                    actions.append({
                        "action": "keep_goal_required_visual",
                        "visual_id": visual_id,
                        "section_id": section.get("section_id"),
                        "goal_ids": goal_anchor,
                        "current_score": round(current_score, 4),
                        "best_alternative_section": best_section.get("section_id"),
                        "best_alternative_score": round(best_score, 4),
                        "reason": "section answers a reader goal that explicitly requires this visual",
                    })
                    kept_visuals.append(visual)
                    continue

                if best_section is not section and best_score >= 0.40 and best_score >= current_score + 0.06:
                    best_section.setdefault("visual_assets", []).append(visual)
                    actions.append({
                        "action": "move_visual_to_better_section",
                        "visual_id": visual_id,
                        "from_section": section.get("section_id"),
                        "to_section": best_section.get("section_id"),
                        "from_score": round(current_score, 4),
                        "to_score": round(best_score, 4),
                    })
                    continue

                kept_visuals.append(visual)

            section["visual_assets"] = kept_visuals

        report = {
            "status": "complete",
            "policy": "goal-aware visual alignment: preserve reader-goal-required visuals on sections that answer the goal; otherwise move or remove visuals when text, caption, purpose, and role/category do not align",
            "action_count": len(actions),
            "actions": actions,
        }
        state["visual_section_alignment_report"] = report
        self._save_visual_alignment_report(state)
        if actions:
            log_agent_warning(self.name, f"applied {len(actions)} section-visual alignment fixes")
        return story_board

    def _reader_goal_visual_links(self, state: PosterState) -> Dict[str, List[str]]:
        reader_goals = state.get("curator_reader_goals")
        if reader_goals is None:
            reader_goals = state.get("reader_goals") or {}
        links: Dict[str, List[str]] = {}
        if not isinstance(reader_goals, dict):
            return links
        for goal in reader_goals.get("reader_goals") or []:
            if not isinstance(goal, dict) or not goal.get("goal_id"):
                continue
            goal_id = str(goal["goal_id"])
            required = goal.get("required_visuals") or []
            if isinstance(required, str):
                required = [required]
            for visual in required:
                visual_id = self._normalize_visual_id(visual)
                if visual_id:
                    links.setdefault(visual_id, []).append(goal_id)
        return links

    def _section_goal_visual_anchor(
        self,
        section: Dict[str, Any],
        visual_id: str,
        goal_visual_links: Dict[str, List[str]],
    ) -> List[str]:
        required_by = set(goal_visual_links.get(visual_id) or [])
        if not required_by:
            return []
        answers = section.get("answers_reader_goals") or []
        if isinstance(answers, str):
            answers = [answers]
        answered = {str(goal_id) for goal_id in answers if goal_id}
        return sorted(required_by & answered)

    def _visual_catalog(self, images: Dict[str, Any], tables: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        catalog: Dict[str, Dict[str, Any]] = {}
        for raw_id, meta in (images or {}).items():
            visual_id = self._normalize_visual_id(raw_id, "figure")
            catalog[visual_id] = {**(meta or {}), "visual_id": visual_id, "kind": "figure"}
        for raw_id, meta in (tables or {}).items():
            visual_id = self._normalize_visual_id(raw_id, "table")
            catalog[visual_id] = {**(meta or {}), "visual_id": visual_id, "kind": "table"}
        return catalog

    def _visual_categories(self, classified_visuals: Dict[str, Any]) -> Dict[str, str]:
        categories: Dict[str, str] = {}
        for category, values in classified_visuals.items():
            if values is None:
                continue
            value_list = values if isinstance(values, list) else [values]
            for value in value_list:
                visual_id = self._normalize_visual_id(value)
                if visual_id:
                    categories[visual_id] = str(category)
        return categories

    def _alignment_tokens(self, value: Any) -> set:
        if isinstance(value, list):
            value = " ".join(str(item) for item in value)
        text = str(value or "").lower()
        stopwords = {
            "about", "after", "also", "and", "are", "based", "both", "can",
            "figure", "fig", "from", "has", "have", "into", "its", "key",
            "method", "paper", "result", "results", "section", "show",
            "shown", "shows", "table", "that", "the", "their", "these",
            "this", "using", "visual", "was", "were", "with",
        }
        return {
            token
            for token in re.findall(r"[a-zA-Z][a-zA-Z0-9_+-]{2,}", text)
            if token not in stopwords
        }

    def _alignment_overlap(self, left: Any, right: Any) -> float:
        left_tokens = self._alignment_tokens(left)
        right_tokens = self._alignment_tokens(right)
        if not left_tokens or not right_tokens:
            return 0.0
        return min(1.0, len(left_tokens & right_tokens) / max(1, min(len(left_tokens), len(right_tokens), 6)))

    def _section_alignment_text(self, section: Dict[str, Any]) -> str:
        return " ".join([
            str(section.get("section_id") or ""),
            str(section.get("section_title") or ""),
            str(section.get("content_type") or ""),
            str(section.get("design_role") or ""),
            " ".join(str(item) for item in section.get("text_content") or []),
            str(section.get("reader_question") or ""),
        ])

    def _section_role_for_alignment(self, section: Dict[str, Any]) -> str:
        role = str(section.get("design_role") or "").lower().strip()
        if role:
            return role
        text = self._section_alignment_text(section).lower()
        if any(key in text for key in ("prior", "related", "tool", "baseline", "background", "challenge", "problem")):
            return "problem"
        if any(key in text for key in ("method", "approach", "framework", "workflow", "model")):
            return "method"
        if any(key in text for key in ("result", "benchmark", "evidence", "performance", "validation")):
            return "result"
        return str(section.get("column_assignment") or "unknown").lower()

    def _category_alignment_score(self, section: Dict[str, Any], category: str) -> float:
        role = self._section_role_for_alignment(section)
        if not category or category == "supporting":
            return 0.65
        expected = {
            "problem": {"problem_illustration", "supporting"},
            "left": {"problem_illustration", "supporting"},
            "method": {"method_workflow", "key_visual", "supporting"},
            "middle": {"method_workflow", "key_visual", "supporting"},
            "result": {"main_results", "comparative_results", "supporting"},
            "impact": {"main_results", "comparative_results", "supporting"},
            "right": {"main_results", "comparative_results", "supporting"},
        }
        return 1.0 if category in expected.get(role, set()) else 0.25

    def _section_visual_alignment_score(
        self,
        section: Dict[str, Any],
        visual: Dict[str, Any],
        catalog: Dict[str, Dict[str, Any]],
        categories: Dict[str, str],
    ) -> float:
        visual_id = self._normalize_visual_id(visual.get("visual_id"))
        meta = catalog.get(visual_id, {})
        section_text = self._section_alignment_text(section)
        caption = str(meta.get("caption") or "")
        purpose = " ".join([
            str(visual.get("visual_purpose") or ""),
            str(visual.get("placement_rationale") or ""),
        ])
        caption_score = self._alignment_overlap(section_text, caption)
        purpose_score = self._alignment_overlap(section_text, purpose)
        category_score = self._category_alignment_score(section, categories.get(visual_id, ""))
        if self._caption_is_generic(caption, visual_id):
            caption_score = 0.0
            category_score = min(category_score, 0.35)
        score = 0.55 * caption_score + 0.25 * purpose_score + 0.20 * category_score
        if visual_id.startswith("table_"):
            section_lower = section_text.lower()
            caption_lower = caption.lower()
            looks_like_tool_table = any(
                key in caption_lower
                for key in ("existing tool", "structured list", "competing tool", "baseline", "comparison")
            )
            if looks_like_tool_table and any(
                key in section_lower
                for key in ("prior", "related", "tool", "comparison", "approach", "baseline")
            ):
                score += 0.18
            if looks_like_tool_table and any(
                key in section_lower
                for key in ("challenge", "problem", "background")
            ) and not any(
                key in section_lower
                for key in ("prior", "related", "tool comparison")
            ):
                score -= 0.12
        return max(0.0, min(1.0, score))

    def _annotate_key_visual_if_present(self, story_board: Dict, classified_visuals: Dict = None) -> Dict:
        """Mark the parser-selected key visual when the curator already uses it.

        Reader goals and classified visuals are advisory planning signals. The
        curator should not deterministically insert or move a key visual, because
        doing so can turn a soft reader-intent hint into a hard layout constraint
        and can force oversized figures into otherwise valid storyboards.
        """
        if not isinstance(story_board, dict) or not isinstance(classified_visuals, dict):
            return story_board

        key_visual = classified_visuals.get("key_visual")
        if not key_visual:
            return story_board

        scp = story_board.get("spatial_content_plan")
        if not isinstance(scp, dict):
            return story_board

        sections = scp.get("sections")
        if not isinstance(sections, list) or not sections:
            return story_board

        key_occurrences = []

        for section in sections:
            if not isinstance(section, dict):
                continue

            visual_assets = section.get("visual_assets") or []
            if not isinstance(visual_assets, list):
                continue

            for visual in visual_assets:
                if isinstance(visual, dict) and visual.get("visual_id") == key_visual:
                    key_occurrences.append((section, visual))

        for section, visual in key_occurrences:
            visual["is_key_visual"] = True
            if not (section.get("column_assignment") == "middle" and section.get("vertical_priority") == "top"):
                log_agent_info(
                    self.name,
                    f"key_visual '{key_visual}' selected outside middle/top; keeping curator placement as advisory",
                )
        return story_board

    def _validate_story_board(self, story_board: Dict, classified_visuals: Dict = None, visual_context: Dict = None) -> bool:
        """validate story board structure and constraints"""
        if "spatial_content_plan" not in story_board:
            log_agent_warning(self.name, "validation error: missing 'spatial_content_plan'")
            return False
        
        scp = story_board["spatial_content_plan"]
        
        # check sections
        if "sections" not in scp or not isinstance(scp["sections"], list):
            log_agent_warning(self.name, "validation error: missing or invalid 'sections'")
            return False
        
        sections = scp["sections"]
        min_sections = self.validation_config["min_section_count"]
        max_sections = self.validation_config["max_section_count"] 
        if len(sections) < min_sections or len(sections) > max_sections:
            log_agent_warning(self.name, f"validation error: need 5-8 sections, got {len(sections)}")
            return False
        
        # validate each section
        for i, section in enumerate(sections):
            required_fields = ["section_id", "section_title", "column_assignment", "vertical_priority", "text_content"]
            for field in required_fields:
                if field not in section:
                    log_agent_warning(self.name, f"validation error: section {i} missing '{field}'")
                    return False
            
            # check column assignment is valid
            if section["column_assignment"] not in ["left", "middle", "right"]:
                log_agent_warning(self.name, f"validation error: section {i} invalid column_assignment")
                return False
                
            # check vertical priority is valid  
            if section["vertical_priority"] not in ["top", "middle", "bottom"]:
                log_agent_warning(self.name, f"validation error: section {i} invalid vertical_priority")
                return False
            
            # check section title length (4 words max)
            title = section.get("section_title", "")
            title_words = len(title.split())
            max_words = self.validation_config["max_title_words"]
            if title_words > max_words:
                log_agent_warning(self.name, f"validation error: section {i} title too long ({title_words} words): '{title}'")
                return False
            
            # check text content is list of bullet points
            min_items = self.validation_config["min_text_content_items"]
            if not isinstance(section["text_content"], list) or len(section["text_content"]) < min_items:
                log_agent_warning(self.name, f"validation error: section {i} invalid text_content")
                return False
            
            # check for ellipsis in text content
            for j, text in enumerate(section["text_content"]):
                if "..." in text:
                    log_agent_warning(self.name, f"validation error: section {i} bullet {j} contains ellipsis")
                    return False
        
        # key_visual placement is advisory. Height/layout constraints are the hard gates.
        if classified_visuals:
            key_visual = classified_visuals.get("key_visual")
            if key_visual:
                key_visual_found = False
                key_visual_in_middle_top = False
                
                for section in sections:
                    visual_assets = section.get("visual_assets", [])
                    for visual in visual_assets:
                        if visual.get("visual_id") == key_visual:
                            key_visual_found = True
                            if (section.get("column_assignment") == "middle" and 
                                section.get("vertical_priority") == "top"):
                                key_visual_in_middle_top = True
                            break
                    if key_visual_found:
                        break
                
                if not key_visual_found:
                    log_agent_info(self.name, f"key_visual advisory note: '{key_visual}' not selected by curator")
                elif not key_visual_in_middle_top:
                    log_agent_info(self.name, f"key_visual advisory note: '{key_visual}' not placed in middle/top")
        
        # validate height exclusion compliance if visual_context provided
        if visual_context:
            visual_heights = visual_context.get("visual_assets_heights", {})
            allowed_visual_ids = set(visual_context.get("allowed_visual_ids") or visual_heights.keys())
            unavailable_visuals = []
            oversized_visuals = []
            
            # check all visual assets in the story board
            for section in sections:
                visual_assets = section.get("visual_assets", [])
                for visual in visual_assets:
                    visual_id = visual.get("visual_id")
                    if visual_id and visual_id not in allowed_visual_ids:
                        unavailable_visuals.append(visual_id)
                        continue
                    if visual_id in visual_heights:
                        height_info = visual_heights[visual_id]
                        # extract percentage value from string like "91%"
                        height_str = height_info.get("height_percentage", "0%")
                        height_percentage = float(height_str.rstrip('%'))
                        
                        if height_percentage > 50:
                            oversized_visuals.append(f"{visual_id} ({height_str})")

            if unavailable_visuals:
                log_agent_warning(
                    self.name,
                    f"validation error: selected unavailable or filtered visuals: {sorted(set(unavailable_visuals))}",
                )
                return False
            
            if oversized_visuals:
                # check if only one oversized visual is selected
                if len(oversized_visuals) == 1:
                    # only one oversized visual selected, allow it as fallback
                    log_agent_info(self.name, f"fallback applied: allowing single oversized visual: {oversized_visuals[0]}")
                else:
                    # multiple oversized visuals selected, only allow the smallest
                    selected_oversized = []
                    for section in sections:
                        visual_assets = section.get("visual_assets", [])
                        for visual in visual_assets:
                            visual_id = visual.get("visual_id")
                            if visual_id in visual_heights:
                                height_info = visual_heights[visual_id]
                                height_str = height_info.get("height_percentage", "0%")
                                height_percentage = float(height_str.rstrip('%'))
                                if height_percentage > 50:
                                    selected_oversized.append((visual_id, height_percentage, height_str))
                    
                    smallest = min(selected_oversized, key=lambda x: x[1])
                    invalid_visuals = [f"{vid} ({h_str})" for vid, h, h_str in selected_oversized if vid != smallest[0]]
                    log_agent_warning(self.name, f"validation error: oversized visuals (>50% height) selected: {invalid_visuals} (fallback: only smallest allowed: {smallest[0]} ({smallest[2]}))")
                    return False
        
        return True

    def _log_reader_goal_coverage(self, story_board: Dict, reader_goals: Dict):
        goals = reader_goals.get("reader_goals") if isinstance(reader_goals, dict) else []
        if not goals:
            return

        goal_ids = {str(goal.get("goal_id")) for goal in goals if goal.get("goal_id")}
        sections = story_board.get("spatial_content_plan", {}).get("sections", [])
        covered = set()
        for section in sections:
            answers = section.get("answers_reader_goals") or []
            if isinstance(answers, str):
                answers = [answers]
            covered.update(str(goal_id) for goal_id in answers if goal_id)

        missing = sorted(goal_ids - covered)
        if missing:
            log_agent_warning(self.name, f"reader goals not explicitly assigned in storyboard: {missing}")
        else:
            log_agent_info(self.name, "all reader goals explicitly assigned in storyboard")

    def _prepare_visual_context_for_curator(
        self,
        state: PosterState,
        images: Dict[str, Any] = None,
        tables: Dict[str, Any] = None,
    ) -> Dict[str, Any]:
        """prepare visual assets height information for curator's spatial planning"""
        config = load_config()
        
        # get poster dimensions
        poster_width = state["poster_width"] 
        poster_height = state["poster_height"]
        
        # calculate available height per column (18% of effective height for title region)
        poster_margins = 2 * config["layout"]["poster_margin"]
        effective_height = poster_height - poster_margins  # effective height after margins
        title_region_height = effective_height * config["layout"]["title_height_fraction"]  # 18% fixed region
        available_height = effective_height - title_region_height  # remaining height for sections
        
        # calculate effective column width for visual sizing
        column_margins = 2 * config["layout"]["poster_margin"]
        column_spacing = 2 * config["layout"]["column_spacing"]  # 2 gaps between 3 columns
        total_column_width = poster_width - column_margins - column_spacing
        column_width = total_column_width / 3
        
        # account for text padding within each column
        text_padding = 2 * config["layout"]["text_padding"]["left_right"]
        effective_width = column_width - text_padding
        
        log_agent_info(self.name, f"visual context: available_height={available_height:.1f}\", effective_width={effective_width:.1f}\"")
        
        # calculate height for each visual asset
        visual_heights = {}
        
        # process figures (images in state)
        figures = images if images is not None else state.get("images", {})
        for fig_id, fig_data in figures.items():
            aspect_ratio = fig_data.get("aspect", 1.0)
            visual_height = effective_width / aspect_ratio
            height_percentage = (visual_height / available_height) * 100
            
            visual_heights[f"figure_{fig_id}"] = {
                "height_inches": round(visual_height, 1),
                "height_percentage": f"{height_percentage:.0f}%",
                "type": "figure",
                "aspect_ratio": aspect_ratio
            }
            log_agent_info(self.name, f"figure_{fig_id}: {visual_height:.1f}\" ({height_percentage:.0f}% of column)")
        
        # process tables
        table_assets = tables if tables is not None else state.get("tables", {})
        for table_id, table_data in table_assets.items():
            aspect_ratio = table_data.get("aspect", 1.0)
            visual_height = effective_width / aspect_ratio
            height_percentage = (visual_height / available_height) * 100
            
            visual_heights[f"table_{table_id}"] = {
                "height_inches": round(visual_height, 1),
                "height_percentage": f"{height_percentage:.0f}%",
                "type": "table", 
                "aspect_ratio": aspect_ratio
            }
            log_agent_info(self.name, f"table_{table_id}: {visual_height:.1f}\" ({height_percentage:.0f}% of column)")
        
        return {
            "available_height_per_column": round(available_height, 1),
            "visual_assets_heights": visual_heights,
            "allowed_visual_ids": sorted(visual_heights.keys()),
            "column_width": round(column_width, 1),
            "effective_width": round(effective_width, 1)
        }

    def _validate_height_distribution(self, story_board: Dict, visual_context: Dict) -> Dict[str, Any]:
        """validate spatial plan for height constraints and generate warnings"""
        config = load_config()
        available_height = visual_context["available_height_per_column"]
        visual_heights = visual_context["visual_assets_heights"]
        
        # extract sections from story board
        sections = story_board.get("spatial_content_plan", {}).get("sections", [])
        if not sections:
            return {"warnings": ["No sections found in story board"], "column_utilizations": {}}
        
        # organize sections by column
        columns = {"left": [], "middle": [], "right": []}
        for section in sections:
            column = section.get("column_assignment", "left")
            if column in columns:
                columns[column].append(section)
        
        # calculate estimated height for each section and column
        column_utilizations = {}
        warnings = []
        
        for column_name, column_sections in columns.items():
            total_height = 0
            total_visual_height = 0
            total_visuals = 0
            section_details = []
            
            for section in column_sections:
                section_height = self._estimate_section_height(section, visual_heights, config)
                total_height += section_height
                
                # calculate visual contribution for this section
                section_visual_height = 0
                visual_assets = section.get("visual_assets", [])
                for visual_asset in visual_assets:
                    visual_id = visual_asset.get("visual_id", "")
                    if visual_id in visual_heights:
                        section_visual_height += visual_heights[visual_id]["height_inches"]
                        total_visuals += 1
                
                total_visual_height += section_visual_height
                section_details.append({
                    "section_id": section.get("section_id", "unknown"),
                    "estimated_height": section_height,
                    "visual_count": len(visual_assets),
                    "visual_height": round(section_visual_height, 1)
                })
            
            utilization = total_height / available_height if available_height > 0 else 0
            visual_density = total_visual_height / available_height if available_height > 0 else 0
            
            column_utilizations[column_name] = {
                "total_height": round(total_height, 1),
                "utilization_percent": f"{utilization*100:.0f}%",
                "visual_density_percent": f"{visual_density*100:.0f}%",
                "section_count": len(column_sections),
                "total_visuals": total_visuals,
                "sections": section_details,
                "status": "OK" if utilization <= self.utilization_config["overflow_critical"] else "OVERFLOW"
            }
            
            if utilization > self.utilization_config["overflow_critical"]:
                warnings.append(f"{column_name} column serious overflow: {utilization*100:.0f}% (visual density: {visual_density*100:.0f}%)")
            elif utilization > self.utilization_config["overflow_warning"]:
                warnings.append(f"{column_name} column minor overflow: {utilization*100:.0f}% (visual density: {visual_density*100:.0f}%)")
            elif utilization < self.utilization_config["underutilized"]:
                warnings.append(f"{column_name} column underutilized: {utilization*100:.0f}% (visual density: {visual_density*100:.0f}%)")
            
        return {
            "column_utilizations": column_utilizations,
            "warnings": warnings,
            "overall_status": "PASS" if not warnings else "NEEDS_OPTIMIZATION"
        }

    def _estimate_section_height(self, section: Dict, visual_heights: Dict, config: Dict) -> float:
        """estimate total height for a section including visuals and text"""
        total_height = 0
        
        # section title height (from config)
        section_title_height = config["section_estimation"]["base_title_height"]
        total_height += section_title_height
        
        # visual assets height
        visual_assets = section.get("visual_assets", [])
        for visual_asset in visual_assets:
            visual_id = visual_asset.get("visual_id", "")
            if visual_id in visual_heights:
                visual_height = visual_heights[visual_id]["height_inches"]
                visual_spacing = config["layout"]["visual_spacing"]["below_visual"]
                total_height += visual_height + visual_spacing
        
        # text content height (rough estimation)
        text_content = section.get("text_content", [])
        text_lines = len(text_content)
        bullet_height = config["section_estimation"]["bullet_point_height"]
        text_height = text_lines * bullet_height
        total_height += text_height
        
        # spacing between title and content
        title_spacing = config["layout"]["title_to_content_spacing"]
        total_height += title_spacing
        
        # section bottom spacing
        section_spacing = config["layout"]["section_spacing"]
        total_height += section_spacing
        
        return total_height

    def _save_story_board(self, state: PosterState):
        """save story board to json file"""
        output_dir = Path(state["output_dir"]) / "content"
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "story_board.json", "w", encoding='utf-8') as f:
            json.dump(state.get("story_board", {}), f, indent=2)

    def _save_visual_filter_report(self, state: PosterState):
        output_dir = Path(state["output_dir"]) / "content"
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "visual_grounding_filter_report.json", "w", encoding="utf-8") as f:
            json.dump(state.get("visual_grounding_filter_report") or {}, f, indent=2)

    def _save_visual_alignment_report(self, state: PosterState):
        output_dir = Path(state["output_dir"]) / "content"
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "visual_section_alignment_report.json", "w", encoding="utf-8") as f:
            json.dump(state.get("visual_section_alignment_report") or {}, f, indent=2)


def curator_node(state) -> Dict[str, Any]:
    result = StoryBoardCurator()(state)
    return {
        **state,
        "story_board": result["story_board"],
        "visual_grounding_filter_report": result.get("visual_grounding_filter_report"),
        "visual_section_alignment_report": result.get("visual_section_alignment_report"),
        "classified_visuals": result.get("classified_visuals", state.get("classified_visuals")),
        "curator_reader_goals": result.get("curator_reader_goals", state.get("curator_reader_goals")),
        "tokens": result["tokens"],
        "current_agent": result["current_agent"],
        "errors": result["errors"]
    }

