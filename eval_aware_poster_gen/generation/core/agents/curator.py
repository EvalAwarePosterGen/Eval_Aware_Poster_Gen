"""
spatial content planning and story board curation
"""

import json
from pathlib import Path
from typing import Dict, Any, List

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
            
            # prepare visual height context for spatial planning
            visual_context = self._prepare_visual_context_for_curator(state)
            
            story_board, inp, out = self._create_story_board(
                structured_sections, narrative_content, classified_visuals,
                state.get("images", {}), state.get("tables", {}),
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
                story_board = self._repair_key_visual_placement(story_board, classified_visuals)
                story_board = self._repair_oversized_visual_selection(
                    story_board,
                    visual_context,
                    classified_visuals,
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

    def _repair_key_visual_placement(self, story_board: Dict, classified_visuals: Dict = None) -> Dict:
        """Enforce the key-visual placement contract before hard validation.

        The prompt already requires the parser-selected key visual to anchor the
        middle/top section. In practice, LLM plans sometimes select the correct
        visual but place it in the wrong column. Rejecting the whole storyboard
        loses otherwise valid content and can fail low-asset papers. This
        deterministic repair preserves the selected content while enforcing the
        pipeline's visual hierarchy.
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
        middle_top_section = None

        for section in sections:
            if not isinstance(section, dict):
                continue

            if (
                section.get("column_assignment") == "middle"
                and section.get("vertical_priority") == "top"
                and middle_top_section is None
            ):
                middle_top_section = section

            visual_assets = section.get("visual_assets") or []
            if not isinstance(visual_assets, list):
                continue

            for visual in visual_assets:
                if isinstance(visual, dict) and visual.get("visual_id") == key_visual:
                    key_occurrences.append((section, visual))

        if len(key_occurrences) == 1:
            only_section, only_visual = key_occurrences[0]
            if (
                only_section.get("column_assignment") == "middle"
                and only_section.get("vertical_priority") == "top"
            ):
                only_visual["is_key_visual"] = True
                return story_board

        key_section = None
        key_visual_asset = None
        for section, visual in key_occurrences:
            if section.get("column_assignment") == "middle" and section.get("vertical_priority") == "top":
                key_section = section
                key_visual_asset = dict(visual)
                break

        if key_section is None and key_occurrences:
            key_section, key_visual_asset = key_occurrences[0]
            key_visual_asset = dict(key_visual_asset)

        if key_visual_asset is None:
            key_visual_asset = {
                "visual_id": key_visual,
                "visual_purpose": "Key visual selected by parser/classifier",
                "placement_rationale": "Inserted deterministically to satisfy key-visual middle/top contract",
            }

        key_visual_asset["is_key_visual"] = True

        for section in sections:
            if not isinstance(section, dict):
                continue
            visual_assets = section.get("visual_assets")
            if not isinstance(visual_assets, list):
                continue
            section["visual_assets"] = [
                visual
                for visual in visual_assets
                if not (isinstance(visual, dict) and visual.get("visual_id") == key_visual)
            ]

        if (
            key_section
            and key_section.get("column_assignment") == "middle"
            and key_section.get("vertical_priority") == "top"
        ):
            key_section.setdefault("visual_assets", []).insert(0, key_visual_asset)
            if len(key_occurrences) > 1:
                log_agent_warning(
                    self.name,
                    f"repaired duplicate key_visual placement: kept '{key_visual}' only in section '{key_section.get('section_id')}'",
                )
            return story_board

        if middle_top_section is None:
            middle_top_section = next(
                (section for section in sections if isinstance(section, dict) and section.get("column_assignment") == "middle"),
                sections[0],
            )

        if key_section is not None:
            original_column = key_section.get("column_assignment")
            original_priority = key_section.get("vertical_priority")

            if middle_top_section is not key_section:
                middle_top_section["column_assignment"] = original_column
                middle_top_section["vertical_priority"] = original_priority

            key_section["column_assignment"] = "middle"
            key_section["vertical_priority"] = "top"
            key_section.setdefault("visual_assets", []).insert(0, key_visual_asset)
            log_agent_warning(
                self.name,
                f"repaired key_visual placement: moved section '{key_section.get('section_id')}' to middle/top",
            )
            return story_board

        visual_assets = middle_top_section.get("visual_assets")
        if not isinstance(visual_assets, list):
            visual_assets = []
            middle_top_section["visual_assets"] = visual_assets

        visual_assets.insert(0, key_visual_asset)
        middle_top_section["column_assignment"] = "middle"
        middle_top_section["vertical_priority"] = "top"
        log_agent_warning(
            self.name,
            f"repaired missing key_visual placement: inserted '{key_visual}' into section '{middle_top_section.get('section_id')}'",
        )
        return story_board

    def _repair_oversized_visual_selection(
        self,
        story_board: Dict,
        visual_context: Dict = None,
        classified_visuals: Dict = None,
    ) -> Dict:
        """Keep the storyboard valid when reader goals request multiple tall visuals.

        The reader-goal prompt may ask for several high-value visual evidences,
        while the layout validator allows at most one visual taller than 50% of
        the column. Rather than discarding an otherwise useful plan, convert the
        extra oversized visuals to textual evidence summaries before validation.
        """
        if not isinstance(story_board, dict) or not isinstance(visual_context, dict):
            return story_board

        scp = story_board.get("spatial_content_plan")
        if not isinstance(scp, dict):
            return story_board

        sections = scp.get("sections")
        if not isinstance(sections, list):
            return story_board

        visual_heights = visual_context.get("visual_assets_heights") or {}
        oversized = {}
        for visual_id, height_info in visual_heights.items():
            if not isinstance(height_info, dict):
                continue
            try:
                height_percentage = float(str(height_info.get("height_percentage", "0%")).rstrip("%"))
            except ValueError:
                continue
            if height_percentage > 50:
                oversized[visual_id] = height_percentage

        if not oversized:
            return story_board

        selected = []
        for section in sections:
            if not isinstance(section, dict):
                continue
            for visual in section.get("visual_assets") or []:
                if not isinstance(visual, dict):
                    continue
                visual_id = visual.get("visual_id")
                if visual_id in oversized:
                    selected.append((section, visual_id, oversized[visual_id]))

        selected_ids = {visual_id for _, visual_id, _ in selected}
        if len(selected_ids) <= 1:
            return story_board

        key_visual = classified_visuals.get("key_visual") if isinstance(classified_visuals, dict) else None
        if key_visual in selected_ids:
            keep_visual = key_visual
        else:
            keep_visual = min(selected, key=lambda item: item[2])[1]

        removed_by_section = {}
        for section in sections:
            if not isinstance(section, dict):
                continue
            visual_assets = section.get("visual_assets")
            if not isinstance(visual_assets, list):
                continue
            kept_assets = []
            removed_ids = []
            for visual in visual_assets:
                if not isinstance(visual, dict):
                    kept_assets.append(visual)
                    continue
                visual_id = visual.get("visual_id")
                if visual_id in oversized and visual_id != keep_visual:
                    removed_ids.append(visual_id)
                    continue
                kept_assets.append(visual)
            if removed_ids:
                section["visual_assets"] = kept_assets
                removed_by_section[section.get("section_id", "unknown")] = sorted(set(removed_ids))
                text_content = section.get("text_content")
                if isinstance(text_content, list) and len(text_content) < 3:
                    visual_list = ", ".join(sorted(set(removed_ids)))
                    text_content.append(
                        f"• Evidence from {visual_list} summarized in text to avoid visual overflow"
                    )
                rationale = section.get("reader_goal_rationale")
                note = " Oversized visual evidence was converted to text for layout fit."
                section["reader_goal_rationale"] = f"{rationale}{note}" if rationale else note.strip()

        if removed_by_section:
            strategy = scp.setdefault("poster_strategy", {})
            coverage_plan = strategy.get("reader_goal_coverage_plan", "")
            removed_flat = sorted({vid for ids in removed_by_section.values() for vid in ids})
            repair_note = (
                " Oversized visuals converted to text summaries for fit: "
                + ", ".join(removed_flat)
                + "."
            )
            strategy["reader_goal_coverage_plan"] = f"{coverage_plan}{repair_note}".strip()
            log_agent_warning(
                self.name,
                f"repaired oversized visual selection: kept '{keep_visual}', converted {removed_by_section} to text summaries",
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
        
        # validate key_visual placement if classified_visuals provided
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
                    log_agent_warning(self.name, f"validation error: key_visual '{key_visual}' not found in any section")
                    return False
                    
                if not key_visual_in_middle_top:
                    log_agent_warning(self.name, f"validation error: key_visual '{key_visual}' not placed in middle column, top priority")
                    return False
        
        # validate height exclusion compliance if visual_context provided
        if visual_context:
            visual_heights = visual_context.get("visual_assets_heights", {})
            oversized_visuals = []
            
            # check all visual assets in the story board
            for section in sections:
                visual_assets = section.get("visual_assets", [])
                for visual in visual_assets:
                    visual_id = visual.get("visual_id")
                    if visual_id in visual_heights:
                        height_info = visual_heights[visual_id]
                        # extract percentage value from string like "91%"
                        height_str = height_info.get("height_percentage", "0%")
                        height_percentage = float(height_str.rstrip('%'))
                        
                        if height_percentage > 50:
                            oversized_visuals.append(f"{visual_id} ({height_str})")
            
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

    def _prepare_visual_context_for_curator(self, state: PosterState) -> Dict[str, Any]:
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
        figures = state.get("images", {})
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
        tables = state.get("tables", {})
        for table_id, table_data in tables.items():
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
            
            if total_visuals == 0:
                warnings.append(f"{column_name} column has no visuals - add visual assets")
        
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


def curator_node(state) -> Dict[str, Any]:
    result = StoryBoardCurator()(state)
    return {
        **state,
        "story_board": result["story_board"],
        "tokens": result["tokens"],
        "current_agent": result["current_agent"],
        "errors": result["errors"]
    }

