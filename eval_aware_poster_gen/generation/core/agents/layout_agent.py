"""
precise layout generation using css box model
"""

import copy
import json
from pathlib import Path
from typing import Dict, Any, List, Tuple

from eval_aware_poster_gen.generation.core.state.poster_state import PosterState
from eval_aware_poster_gen.utils.langgraph_utils import LangGraphAgent, extract_json, load_prompt
from eval_aware_poster_gen.utils.logging_utils import log_agent_info, log_agent_success, log_agent_error, log_agent_warning
from eval_aware_poster_gen.generation.core.layout.text_height_measurement import measure_text_height
from eval_aware_poster_gen.generation.core.config.poster_config import load_config, resolve_typography

class LayoutAgent:
    """creates optimized layouts using css box model"""
    
    def __init__(self):
        self.name = "layout_agent"
        self.config = load_config()
        self.poster_margin = self.config["layout"]["poster_margin"]
        self.column_spacing = self.config["layout"]["column_spacing"]
        self.title_height_fraction = self.config["layout"]["title_height_fraction"]
        self.title_font_family = self.config["typography"]["fonts"]["title"]
        self.authors_font_family = self.config["typography"]["fonts"]["authors"]
        self.section_title_font_family = self.config["typography"]["fonts"]["section_title"]
        self.body_text_font_family = self.config["typography"]["fonts"]["body_text"]
        # layout constants
        self.layout_constants = self.config["layout_constants"]
        self.column_balancing = self.config["column_balancing"]
        self.text_height_safety_factor = float(
            self.config.get("layout", {}).get("text_height_safety_factor", 1.12)
        )
        self.text_bottom_safety_margin = float(
            self.config.get("layout", {}).get("text_bottom_safety_margin", 0.22)
        )
        
        # debug configuration
        self.show_debug_borders = self.config["rendering"]["debug_borders"]  ## enable to see section boundaries for debugging
        

    def __call__(self, state: PosterState, mode: str = "initial") -> PosterState:
        if mode == "initial":
            return self._generate_initial_layout(state)
        else:
            return self._generate_final_layout(state)

    def _typo(self, state: PosterState) -> Dict[str, Any]:
        """Resolve typography (fonts, sizes, section-title variant) from style_spec ∪ config."""
        return resolve_typography(self.config, state.get("style_spec"))
    
    def _generate_initial_layout(self, state: PosterState) -> PosterState:
        """generate initial layout without optimization - direct curator mapping"""
        log_agent_info(self.name, "generating initial layout from story board")
        
        try:
            story_board = state.get("story_board")
            if not story_board:
                raise ValueError("missing story_board from curator")
            
            # organize sections from story board for layout creation
            sections = story_board["spatial_content_plan"]["sections"]
            optimized_layout = self._organize_sections_by_column(sections)
            
            # create layout directly from curator output - no optimization
            layout_data = self._create_precise_layout(
                story_board=story_board,
                optimized_layout=optimized_layout,
                state=state
            )
            
            # generate column analysis for balancer
            column_analysis = self._generate_column_analysis(layout_data, state)
            
            state["initial_layout_data"] = layout_data
            state["column_analysis"] = column_analysis
            state["current_agent"] = self.name
            
            self._save_initial_layout(state)
            
            log_agent_success(self.name, "initial layout generated")
            return state
            
        except Exception as e:
            log_agent_error(self.name, f"initial layout error: {e}")
            state["errors"].append(f"{self.name}: {e}")
            return state
    
    def _generate_final_layout(self, state: PosterState) -> PosterState:
        """generate final layout from optimized story board"""
        log_agent_info(self.name, "generating final layout from optimized story board")
        
        try:
            optimized_story_board = state.get("optimized_story_board")
            if not optimized_story_board:
                raise ValueError("missing optimized_story_board from balancer")
            
            # organize sections from optimized story board
            sections = optimized_story_board["spatial_content_plan"]["sections"]
            organized_layout = self._organize_sections_by_column(sections)
            
            # create final layout from optimized story board
            layout_data = self._create_precise_layout(
                story_board=optimized_story_board,
                optimized_layout=organized_layout,
                state=state
            )
            
            # generate final column analysis to verify optimization success
            final_column_analysis = self._generate_column_analysis(layout_data, state)
            
            # validate final layout
            validation = self._validate_precise_layout(layout_data, state["poster_width"], state["poster_height"])
            layout_data, validation = self._apply_style_layout_fallback(
                state=state,
                story_board=optimized_story_board,
                organized_layout=organized_layout,
                layout_data=layout_data,
                validation=validation,
            )
            final_column_analysis = self._generate_column_analysis(layout_data, state)
            
            state["design_layout"] = layout_data
            state["final_column_analysis"] = final_column_analysis
            state["optimized_column_assignment"] = organized_layout["optimized_layout"]["column_assignments"]
            state["current_agent"] = self.name
            
            self._save_final_layout(state)
            
            log_agent_success(self.name, "final layout complete")
            return state
            
        except Exception as e:
            log_agent_error(self.name, f"final layout error: {e}")
            state["errors"].append(f"{self.name}: {e}")
            return state
    
    def _optimize_column_distribution(self, story_board: Dict, poster_width: int, poster_height: int, config, state) -> Dict:
        """rule-based column distribution for optimal space utilization"""
        log_agent_info(self.name, "optimizing column distribution")
        
        # calculate available space
        effective_height = poster_height - 2 * self.poster_margin  # total height minus margins
        title_region_height = effective_height * self.title_height_fraction  # 18% of effective height
        available_height = self._body_bottom_limit(poster_height) - (self.poster_margin + title_region_height)
        column_width = (poster_width - 2 * self.poster_margin - 2 * self.column_spacing) / 3
        
        # handle new spatial content plan format
        if "spatial_content_plan" in story_board:
            sections = story_board["spatial_content_plan"]["sections"]
            column_distribution = story_board.get("column_distribution", {})
        else:
            # fallback to old format
            sections = story_board.get("story_board", {}).get("sections", [])
            column_distribution = {}
        
        # create precise spatial layout using css-like calculations
        optimized_layout = self._create_spatial_layout(
            sections, column_distribution, available_height, column_width, state
        )
        
        log_agent_success(self.name, f"created rule-based optimized layout")
        
        return {
            "optimized_layout": {
                "column_assignments": optimized_layout,
                "strategy": "rule_based_intelligent",
                "space_utilization_target": 0.90,
                "column_dimensions": {
                    "width": column_width,
                    "height": available_height
                }
            }
        }
    
    def _apply_adjustments(self, adjustments: Dict):
        """apply critic-requested adjustments to layout parameters"""
        if adjustments.get("increase_spacing"):
            log_agent_info(self.name, "increased spacing: adjusting layout constants")
        
        if adjustments.get("reduce_sizes"):
            log_agent_info(self.name, "reduced spacing: adjusting layout constants")
        
        if adjustments.get("poster_margin"):
            self.poster_margin = adjustments["poster_margin"]
        
        if adjustments.get("column_spacing"):
            self.column_spacing = adjustments["column_spacing"]

    def _save_initial_layout(self, state: PosterState):
        """save initial layout data"""
        output_dir = Path(state["output_dir"]) / "content"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        with open(output_dir / "initial_layout_data.json", "w", encoding='utf-8') as f:
            json.dump(state.get("initial_layout_data", []), f, indent=2)
        
        with open(output_dir / "column_analysis.json", "w", encoding='utf-8') as f:
            json.dump(state.get("column_analysis", {}), f, indent=2)
    
    def _save_final_layout(self, state: PosterState):
        """save final layout data"""
        output_dir = Path(state["output_dir"]) / "content"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        with open(output_dir / "final_design_layout.json", "w", encoding='utf-8') as f:
            json.dump(state.get("design_layout", []), f, indent=2)
        
        with open(output_dir / "optimized_layout.json", "w", encoding='utf-8') as f:
            json.dump(state.get("optimized_column_assignment", {}), f, indent=2)
        
        # save final column analysis to show optimization success
        if state.get("final_column_analysis"):
            with open(output_dir / "final_column_analysis.json", "w", encoding='utf-8') as f:
                json.dump(state.get("final_column_analysis", {}), f, indent=2)
    
    def _generate_column_analysis(self, layout_data: List[Dict], state: PosterState) -> Dict:
        """generate detailed column utilization analysis using exact column calculation method"""
        poster_width = state["poster_width"]
        poster_height = state["poster_height"]
        effective_height = poster_height - 2 * self.poster_margin
        title_region_height = effective_height * self.title_height_fraction
        available_height = self._body_bottom_limit(poster_height) - (self.poster_margin + title_region_height)
        
        # calculate precise column x coordinates using global constants
        column_width = (poster_width - 2 * self.poster_margin - 2 * self.column_spacing) / 3
        left_column_x = self.poster_margin
        middle_column_x = self.poster_margin + column_width + self.column_spacing
        right_column_x = self.poster_margin + 2 * (column_width + self.column_spacing)
        
        columns = {"left": [], "middle": [], "right": []}
        
        # group elements by column using calculated column boundaries
        for element in layout_data:
            if element.get("type") == "section_container":
                element_x = element.get("x", 0)
                # use midpoint boundaries to categorize elements
                if element_x < (left_column_x + middle_column_x) / 2:
                    columns["left"].append(element)
                elif element_x < (middle_column_x + right_column_x) / 2:
                    columns["middle"].append(element)
                else:
                    columns["right"].append(element)
        
        # calculate utilization for each column
        column_analysis = {
            "available_height": available_height,
            "columns": {}
        }
        
        for col_name, elements in columns.items():
            if elements:
                max_bottom = max(elem["y"] + elem["height"] for elem in elements)
                min_top = min(elem["y"] for elem in elements) 
                used_height = max_bottom - min_top
            else:
                used_height = 0
            
            utilization_rate = used_height / available_height if available_height > 0 else 0
            
            status = "overflow" if utilization_rate > 1.0 else "underutilized" if utilization_rate < 0.7 else "balanced"
            
            column_analysis["columns"][col_name] = {
                "utilization_rate": utilization_rate,
                "total_height": used_height,
                "status": status,
                "available_space": max(0, available_height - used_height),
                "excess_height": max(0, used_height - available_height)
            }
        
        return column_analysis
    
    def _organize_sections_by_column(self, sections: List[Dict]) -> Dict:
        """organize sections by column assignment for layout creation"""
        columns = {"left": [], "middle": [], "right": []}
        
        for section in sections:
            column = section.get("column_assignment", "left")
            if column in columns:
                columns[column].append(section)

        priority_rank = {"top": 0, "middle": 1, "bottom": 2}
        for column_sections in columns.values():
            column_sections.sort(key=lambda section: (
                priority_rank.get(section.get("vertical_priority", "middle"), 1),
                -float(section.get("importance_score", 0.5)),
                section.get("read_order_index", 999)
            ))
        
        column_assignments = [
            {"column_id": 0, "sections": columns["left"]},
            {"column_id": 1, "sections": columns["middle"]}, 
            {"column_id": 2, "sections": columns["right"]}
        ]
        
        return {
            "optimized_layout": {
                "column_assignments": column_assignments
            }
        }
    
    def _create_precise_layout(self, story_board: Dict, optimized_layout: Dict, state: PosterState) -> List[Dict]:
        """create precise layout with exact positioning using measurements"""
        layout_elements = []
        
        # poster dimensions
        poster_width = state["poster_width"]
        poster_height = state["poster_height"]
        
        # calculate layout dimensions
        effective_height = poster_height - 2 * self.poster_margin
        title_region_height = effective_height * self.title_height_fraction  # 18% fixed region
        available_height = effective_height - title_region_height  # remaining for sections
        column_width = (poster_width - 2 * self.poster_margin - 2 * self.column_spacing) / 3
        body_bottom_limit = self._body_bottom_limit(poster_height)

        # Optional visual-identity chrome. It is inserted as a low-priority
        # element so it cannot move content or cover logos/text.
        background_band = self._create_background_band(state, poster_width, title_region_height)
        if background_band:
            layout_elements.append(background_band)
        
        # add title element (still uses actual measured height, not fixed region height)
        title_element = self._create_title_element(state, poster_width, title_region_height)
        if title_element:
            layout_elements.append(title_element)
        
        # add logo elements
        logo_elements = self._create_logo_elements(state, poster_width, title_region_height)
        layout_elements.extend(logo_elements)
        
        # process each column
        column_assignments = optimized_layout.get("optimized_layout", {}).get("column_assignments", [])
        
        for col_idx, column in enumerate(column_assignments):
            column_x = self.poster_margin + col_idx * (column_width + self.column_spacing)
            column_y = self.poster_margin + title_region_height  # fixed at poster_margin + 18%
            sections = column.get("sections", [])
            column_available_height = max(0.1, body_bottom_limit - column_y)
            sections, compaction_scale = self._compact_sections_to_column(
                sections=sections,
                column_width=column_width,
                state=state,
                available_height=column_available_height,
            )
            section_spacing = self._column_section_spacing(
                sections=sections,
                column_width=column_width,
                state=state,
                available_height=column_available_height,
            )
            if compaction_scale < 1.0:
                section_spacing *= max(0.65, compaction_scale)
                log_agent_warning(
                    self.name,
                    f"compacted column {col_idx} to scale={compaction_scale:.2f} to preserve bottom margin",
                )
            
            current_y = column_y
            
            # process each section in this column
            for section_index, section in enumerate(sections):
                section_start_y = current_y
                section_elements = self._create_section_elements(
                    section, column_x, current_y, column_width, state, available_height
                )
                
                # calculate section height from actual element positions
                section_height = 0
                if section_elements:
                    # find the bottommost element
                    max_bottom = 0
                    for element in section_elements:
                        element_bottom = element["y"] + element["height"]
                        max_bottom = max(max_bottom, element_bottom)
                    section_height = (
                        max_bottom
                        - section_start_y
                        + self._section_bottom_safety_margin(section)
                    )
                
                # create section container for layout structure
                section_container = {
                    "type": "section_container",
                    "x": column_x,
                    "y": section_start_y,
                    "width": column_width,
                    "height": section_height,
                    "section_id": section.get("section_id", "unknown"),
                    "importance_level": section.get("importance_level", 2),  # importance level for background styling
                    "priority": 0.1
                }
                
                # add debug border only if enabled
                if self.show_debug_borders:
                    section_container["debug_border"] = True
                
                layout_elements.append(section_container)
                
                layout_elements.extend(section_elements)
                current_y += section_height
                if section_index < len(sections) - 1:
                    current_y += section_spacing
                
                log_agent_info(self.name, f"placed section '{section.get('section_id')}' at y={section_start_y:.2f}, height={section_height:.2f}")
        
        return layout_elements

    def _body_bottom_limit(self, poster_height: float) -> float:
        """Bottom edge for body content, preserving the configured safe margin."""
        bottom_margin = float(
            self.layout_constants.get(
                "section_bottom_margin",
                self.config["layout"].get("poster_margin", self.poster_margin),
            )
        )
        bottom_margin = max(0.0, bottom_margin)
        return max(0.1, poster_height - bottom_margin)

    def _compact_sections_to_column(
        self,
        sections: List[Dict],
        column_width: float,
        state: PosterState,
        available_height: float,
    ) -> Tuple[List[Dict], float]:
        """Attach a per-column layout scale when content would exceed the body area."""
        if not sections:
            return sections, 1.0

        base_spacing = float(self.config["layout"].get("section_spacing", 1.0))
        estimated_height = sum(
            self._calculate_precise_section_height(section, column_width, state, available_height)
            for section in sections
        )
        estimated_height += base_spacing * max(0, len(sections) - 1)
        if estimated_height <= available_height:
            return sections, 1.0

        # Keep text readable while still preventing hard crop at the slide bottom.
        scale = max(0.68, min(0.98, available_height / max(estimated_height, 0.1)))
        compacted_sections = []
        for section in sections:
            compacted = copy.deepcopy(section)
            existing_scale = float(compacted.get("_layout_compaction_scale", 1.0) or 1.0)
            compacted["_layout_compaction_scale"] = min(existing_scale, scale)
            compacted_sections.append(compacted)
        return compacted_sections, scale

    def _column_section_spacing(
        self,
        sections: List[Dict],
        column_width: float,
        state: PosterState,
        available_height: float,
    ) -> float:
        """Return section gap for a column.

        By default this is the configured fixed gap. Experimental profiles may
        enable vertical distribution to place the same content more evenly in
        underfilled columns without adding decorative fake content or changing
        section semantics.
        """
        base_spacing = float(self.config["layout"].get("section_spacing", 1.0))
        distribution = self.config["layout"].get("vertical_distribution", {}) or {}
        if not distribution.get("enabled") or len(sections) <= 1:
            return base_spacing

        estimated_heights = [
            self._calculate_precise_section_height(
                section, column_width, state, available_height
            )
            for section in sections
        ]
        gap_count = len(sections) - 1
        used_with_base_gap = sum(estimated_heights) + base_spacing * gap_count
        spare = available_height - used_with_base_gap
        if spare <= 0:
            return base_spacing

        fill_fraction = float(distribution.get("spare_fill_fraction", 0.5))
        max_extra = float(distribution.get("max_extra_per_gap", 2.0))
        min_spare = float(distribution.get("min_spare_to_distribute", 1.0))
        if spare < min_spare:
            return base_spacing

        extra_per_gap = min(max_extra, spare * fill_fraction / gap_count)
        return base_spacing + max(0.0, extra_per_gap)

    def _create_background_band(self, state: PosterState, poster_width: float, title_region_height: float) -> Dict[str, Any] | None:
        style_spec = state.get("style_spec") or {}
        if style_spec.get("background_treatment") != "title_band":
            return None
        color_scheme = state.get("color_scheme", {}) or {}
        role = self.config.get("rendering", {}).get("visual_identity", {}).get("title_band_color_role", "mono_light")
        color = color_scheme.get(role) or color_scheme.get("mono_light") or "#F1F5F9"
        return {
            "type": "background_band",
            "x": 0,
            "y": 0,
            "width": poster_width,
            "height": self.poster_margin + title_region_height - 0.15,
            "color": color,
            "priority": 0.0,
        }

    def _apply_style_layout_fallback(
        self,
        state: PosterState,
        story_board: Dict,
        organized_layout: Dict,
        layout_data: List[Dict],
        validation: Dict[str, Any],
    ) -> Tuple[List[Dict], Dict[str, Any]]:
        """Downgrade high-chrome section-title variants if they harm layout."""
        issues = validation.get("issues", [])
        has_overflow = any("overflows" in str(issue).lower() for issue in issues)
        column_analysis = self._generate_column_analysis(layout_data, state)
        max_utilization = max(
            [
                float(info.get("utilization_rate", 0.0) or 0.0)
                for info in column_analysis.get("columns", {}).values()
            ]
            or [0.0]
        )
        crowding_threshold = float(
            self.config.get("layout", {}).get("style_fallback_utilization_threshold", 0.94)
        )
        has_visual_crowding = validation.get("valid", False) and max_utilization > crowding_threshold
        style_spec = state.get("style_spec") or {}
        variant = style_spec.get("section_title_variant")
        if not (has_overflow or has_visual_crowding) or variant not in {"full_bar", "boxed"}:
            return layout_data, validation

        reason = "layout overflow" if has_overflow else f"tight column utilization ({max_utilization:.2f})"
        log_agent_warning(self.name, f"style variant '{variant}' caused {reason}; trying underline fallback")
        original_title_design = copy.deepcopy(state.get("section_title_design"))
        self._set_section_title_variant(
            state,
            "underline",
            "Automatically downgraded to underline to preserve layout health.",
        )

        fallback_layout = self._create_precise_layout(
            story_board=story_board,
            optimized_layout=organized_layout,
            state=state,
        )
        fallback_validation = self._validate_precise_layout(fallback_layout, state["poster_width"], state["poster_height"])
        fallback_analysis = self._generate_column_analysis(fallback_layout, state)
        fallback_max_utilization = max(
            [
                float(info.get("utilization_rate", 0.0) or 0.0)
                for info in fallback_analysis.get("columns", {}).values()
            ]
            or [0.0]
        )

        report = state.get("style_distinctness_report") or {}
        events = list(report.get("fallback_events", []))
        if has_visual_crowding and not has_overflow:
            fallback_accepted = fallback_validation.get("valid") and fallback_max_utilization <= max_utilization
        else:
            fallback_accepted = fallback_validation.get("valid") or len(fallback_validation.get("issues", [])) <= len(issues)
        events.append({
            "reason": "layout_variant_downgrade",
            "from": variant,
            "to": "underline",
            "original_issue_count": len(issues),
            "fallback_issue_count": len(fallback_validation.get("issues", [])),
            "original_max_column_utilization": round(max_utilization, 4),
            "fallback_max_column_utilization": round(fallback_max_utilization, 4),
            "accepted": bool(fallback_accepted),
        })
        report["fallback_events"] = events
        state["style_distinctness_report"] = report

        if fallback_accepted:
            self._save_style_fallback_outputs(state)
            log_agent_success(self.name, "accepted underline style fallback for layout safety")
            return fallback_layout, fallback_validation
        log_agent_warning(self.name, "underline style fallback did not improve layout; keeping original style layout")
        state["style_spec"] = style_spec
        if original_title_design is not None:
            state["section_title_design"] = original_title_design
        self._save_style_fallback_outputs(state)
        return layout_data, validation

    def _set_section_title_variant(self, state: PosterState, variant: str, rationale: str = ""):
        """Update section-title variant and its dependent foreground colors together.

        SectionTitleDesigner chooses white text for ``full_bar``/``boxed``. If
        layout later downgrades those variants to ``underline``, keeping the old
        foreground color makes headings disappear on the page. Treat the variant
        and title foreground color as one state transition.
        """
        style_spec = dict(state.get("style_spec") or {})
        style_spec["section_title_variant"] = variant
        state["style_spec"] = style_spec

        title_design = state.get("section_title_design", {}).get("section_title_design")
        if not isinstance(title_design, dict):
            return

        title_design["selected_template"] = variant
        if rationale:
            title_design["design_rationale"] = rationale

        palette = title_design.get("color_palette", {}) or {}
        if variant in {"full_bar", "boxed"}:
            title_color = palette.get("background_color", "#FFFFFF")
        else:
            title_color = palette.get("title_text_color", "#000000")

        for app in title_design.get("section_applications", []) or []:
            title_styling = app.setdefault("title_styling", {})
            title_styling["color"] = title_color

    def _save_style_fallback_outputs(self, state: PosterState):
        output_dir = Path(state["output_dir"]) / "content"
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "style_spec.json", "w", encoding="utf-8") as f:
            json.dump(state.get("style_spec", {}), f, indent=2)
        with open(output_dir / "style_distinctness_report.json", "w", encoding="utf-8") as f:
            json.dump(state.get("style_distinctness_report", {}), f, indent=2)
    
    def _header_layout_config(self) -> Dict[str, Any]:
        return self.config.get("rendering", {}).get("header_layout", {}) or {}

    def _header_variant(self) -> str:
        return self._header_layout_config().get("variant", "classic_right_logos")

    def _logo_aspect_ratios(self, state: PosterState) -> Dict[str, float]:
        from PIL import Image

        ratios = {
            "conf_logo": self.layout_constants["default_logo_aspect_ratio"],
            "aff_logo": self.layout_constants["default_logo_aspect_ratio"],
        }
        if state.get("logo_path") and Path(state["logo_path"]).exists():
            with Image.open(state["logo_path"]) as img:
                ratios["conf_logo"] = img.size[0] / img.size[1]
        if state.get("aff_logo_path") and Path(state["aff_logo_path"]).exists():
            with Image.open(state["aff_logo_path"]) as img:
                ratios["aff_logo"] = img.size[0] / img.size[1]
        return ratios

    def _logo_dimensions(self, state: PosterState, poster_width: float, title_region_height: float) -> Dict[str, Dict[str, float]]:
        """Calculate consistent header logo boxes for title and logo placement."""
        present = []
        if state.get("logo_path"):
            present.append("conf_logo")
        if state.get("aff_logo_path"):
            present.append("aff_logo")
        if not present:
            return {}

        ratios = self._logo_aspect_ratios(state)
        column_width = (poster_width - 2 * self.poster_margin - 2 * self.column_spacing) / 3
        total_ratio = max(0.1, sum(ratios[key] for key in present))
        logo_height = (column_width - 1) / total_ratio
        max_logo_height = max(0.1, title_region_height - self.column_spacing)
        logo_height = min(logo_height, max_logo_height)

        logo_layout = self.config.get("rendering", {}).get("logo_layout", {})
        header_layout = self._header_layout_config()
        size_scale = float(header_layout.get("logo_size_scale", logo_layout.get("size_scale", 1.0)))
        size_scale = min(max(size_scale, 0.1), 1.0)
        logo_height *= size_scale

        return {
            key: {
                "width": logo_height * ratios[key],
                "height": logo_height,
            }
            for key in present
        }

    def _classic_title_box(self, poster_width: float, title_height: float) -> Dict[str, Any]:
        column_width = (poster_width - 2 * self.poster_margin - 2 * self.column_spacing) / 3
        title_width = 2 * column_width + self.column_spacing
        return {
            "x": self.poster_margin,
            "y": self.poster_margin,
            "width": title_width,
            "height": title_height - 1.0,
            "alignment": "left",
        }

    def _split_logos_title_box(self, state: PosterState, poster_width: float, title_height: float) -> Dict[str, Any]:
        """Title centered between split left/right logos for non-classic profiles."""
        header_layout = self._header_layout_config()
        dimensions = self._logo_dimensions(state, poster_width, title_height)
        gap = float(header_layout.get("title_logo_gap", 0.8))
        min_width_fraction = float(header_layout.get("min_title_width_fraction", 0.48))

        left = self.poster_margin
        right = poster_width - self.poster_margin
        if "aff_logo" in dimensions:
            left += dimensions["aff_logo"]["width"] + gap
        if "conf_logo" in dimensions:
            right -= dimensions["conf_logo"]["width"] + gap

        if right - left < poster_width * min_width_fraction:
            log_agent_warning(self.name, "split header title box too narrow; falling back to classic title geometry")
            return self._classic_title_box(poster_width, title_height)

        title_y_offset = float(header_layout.get("title_y_offset", 0.05))
        title_height_adjust = float(header_layout.get("title_height_trim", 0.7))
        return {
            "x": left,
            "y": self.poster_margin + title_y_offset,
            "width": right - left,
            "height": max(0.5, title_height - title_height_adjust),
            "alignment": header_layout.get("title_alignment", "center"),
        }
    
    def _create_title_element(self, state: PosterState, poster_width: float, title_height: float) -> Dict:
        """create title element with exact positioning"""
        # extract title and authors from narrative content
        narrative = state.get("narrative_content", {})
        meta = narrative.get("meta", {})
        poster_title = meta.get("poster_title", state.get('poster_name', 'Title'))
        authors = meta.get("authors", state.get('authors', 'Authors'))

        typo = self._typo(state)
        if self._header_variant() == "split_logos_center_title":
            title_box = self._split_logos_title_box(state, poster_width, title_height)
        else:
            title_box = self._classic_title_box(poster_width, title_height)

        return {
            "type": "title",
            "x": title_box["x"],
            "y": title_box["y"],
            "width": title_box["width"],
            "height": title_box["height"],
            "content": f"{poster_title}\n{authors}",
            "font_family": typo["fonts"].get("title", self.title_font_family),
            "author_font_family": typo["fonts"].get("authors", self.authors_font_family),
            "font_size": typo["sizes"].get("title", 100),
            "author_font_size": typo["sizes"].get("authors", 72),
            "alignment": title_box.get("alignment", "left"),
            "header_variant": self._header_variant(),
            "priority": 1.0
        }
    
    def _create_logo_elements(self, state: PosterState, poster_width: float, title_region_height: float) -> List[Dict]:
        """create logo elements with exact positioning"""
        elements = []

        dimensions = self._logo_dimensions(state, poster_width, title_region_height)
        if not dimensions:
            return elements

        header_layout = self._header_layout_config()
        if self._header_variant() == "split_logos_center_title":
            y_offset = float(header_layout.get("logo_y_offset", 0.0))
            align = header_layout.get("logo_vertical_align", "center")

            def _logo_y(logo_height: float) -> float:
                if align == "top":
                    return self.poster_margin + y_offset
                return self.poster_margin + max(0.0, (title_region_height - logo_height) / 2) + y_offset

            if state.get("aff_logo_path") and "aff_logo" in dimensions:
                aff = dimensions["aff_logo"]
                elements.append({
                    "type": "aff_logo",
                    "x": self.poster_margin,
                    "y": _logo_y(aff["height"]),
                    "width": aff["width"],
                    "height": aff["height"],
                    "priority": 0.9
                })

            if state.get("logo_path") and "conf_logo" in dimensions:
                conf = dimensions["conf_logo"]
                elements.append({
                    "type": "conf_logo",
                    "x": poster_width - self.poster_margin - conf["width"],
                    "y": _logo_y(conf["height"]),
                    "width": conf["width"],
                    "height": conf["height"],
                    "priority": 0.9
                })

            return elements

        # place both logos on the configured side; conference logo outboard,
        # affiliation logo inboard (next to it).
        logo_layout = self.config.get("rendering", {}).get("logo_layout", {})
        pair_gap = float(logo_layout.get("pair_gap", 1.0))
        side = logo_layout.get("side", "top_right")
        if side == "top_left":
            conf_logo_x = self.poster_margin
            aff_logo_x = conf_logo_x + dimensions.get("conf_logo", {}).get("width", 0.0) + pair_gap
        else:  # top_right (default)
            conf_logo_width = dimensions.get("conf_logo", {}).get("width", 0.0)
            aff_logo_width = dimensions.get("aff_logo", {}).get("width", 0.0)
            if state.get("logo_path"):
                conf_logo_x = poster_width - self.poster_margin - conf_logo_width
                aff_logo_x = conf_logo_x - pair_gap - aff_logo_width
            else:
                aff_logo_x = poster_width - self.poster_margin - aff_logo_width
                conf_logo_x = aff_logo_x

        if state.get("aff_logo_path") and "aff_logo" in dimensions:
            aff = dimensions["aff_logo"]
            elements.append({
                "type": "aff_logo", 
                "x": aff_logo_x,
                "y": self.poster_margin,
                "width": aff["width"],
                "height": aff["height"],
                "priority": 0.9
            })
        
        if state.get("logo_path") and "conf_logo" in dimensions:
            conf = dimensions["conf_logo"]
            elements.append({
                "type": "conf_logo",
                "x": conf_logo_x,
                "y": self.poster_margin,
                "width": conf["width"],
                "height": conf["height"],
                "priority": 0.9
            })
        
        return elements
    
    def _create_section_elements(self, section: Dict, column_x: float, start_y: float, 
                               column_width: float, state: PosterState, available_height: float = None) -> List[Dict]:
        """create all elements for a section with precise positioning"""
        elements = []
        current_y = start_y

        typo = self._typo(state)
        layout_scale = self._section_layout_scale(section)
        body_font = typo["fonts"].get("body_text", self.body_text_font_family)
        body_size = self._scaled_font_size(
            typo["sizes"].get("body_text", 44),
            layout_scale,
            "body_text",
        )

        # enhanced section title with design styling
        section_title = section.get("section_title", "")
        if section_title:
            title_elements = self._create_section_title_design(
                section, column_x, current_y, column_width, state
            )
            elements.extend(title_elements)
            
            # calculate total height used by title and accent elements
            title_total_height = max(elem["y"] + elem["height"] - current_y for elem in title_elements)
            current_y += title_total_height + self.config["layout"]["title_to_content_spacing"]
        
        # visual assets first (after title, before text)
        visual_assets = section.get("visual_assets", [])
        for visual_asset in visual_assets:
            visual_id = visual_asset.get("visual_id", "")
            # apply same padding as text elements
            visual_padding = self.config["layout"]["text_padding"]["left_right"]  # left/right padding
            visual_width = column_width - (2 * visual_padding)
            final_visual_width, final_visual_height, scale_factor = self._calculate_visual_height(visual_id, visual_width, state, available_height)
            requested_scale = float(visual_asset.get("scale_factor", visual_asset.get("scale", 1.0)))
            requested_scale *= layout_scale
            if requested_scale > 0 and requested_scale != 1.0:
                final_visual_width *= requested_scale
                final_visual_height *= requested_scale
                scale_factor *= requested_scale
            
            # center the visual within the section (important for scaled visuals)
            section_content_width = column_width - (2 * visual_padding)
            if final_visual_width < section_content_width:
                # center horizontally within the section
                visual_x = column_x + visual_padding + (section_content_width - final_visual_width) / 2
            else:
                # use left alignment if visual fills the section
                visual_x = column_x + visual_padding
            
            elements.append({
                "type": "visual",
                "x": visual_x,
                "y": current_y,
                "width": final_visual_width,
                "height": final_visual_height,
                "visual_id": visual_id,
                "scale_factor": scale_factor,  # for renderer to apply proper scaling
                "priority": 0.6,
                "id": f"{section.get('section_id')}_{visual_id}",
                "font_family": body_font,
                "font_color": "#000000",
                "font_size": body_size,
                "line_spacing": 1.0
            })
            # use the already-scaled height for positioning (no double scaling)
            current_y += final_visual_height + self.config["layout"]["visual_spacing"]["below_visual"]
        
        # text content (after visuals)
        text_content = section.get("text_content", [])
        if text_content:
            combined_text = "\n".join(text_content)
            text_padding = self.config["layout"]["text_padding"]["left_right"]  # consistent with layout positioning
            text_measurement = measure_text_height(
                text_content=combined_text,
                width_inches=self._rendered_text_width(column_width, text_padding),
                font_name=body_font,
                font_size=body_size,
                line_spacing=1.0
            )
            text_height = self._render_safe_text_height(text_measurement)

            # apply text padding to match measurement calculation
            elements.append({
                "type": "text",
                "x": column_x + text_padding,
                "y": current_y,
                "width": column_width - (2 * text_padding),
                "height": text_height,
                "content": combined_text,
                "font_family": body_font,
                "font_size": body_size,
                "font_color": "#000000",
                "priority": 0.5,
                "id": f"{section.get('section_id')}_text",
                "line_spacing": 1.0
            })
            current_y += text_height + 0.3
            
        return elements

    def _rendered_text_width(self, column_width: float, text_padding: float) -> float:
        """Width available after layout padding and renderer-side text margin."""
        renderer_margin = float(self.layout_constants.get("text_margin_renderer", 0.0))
        return max(0.5, column_width - (2 * text_padding) - (2 * renderer_margin))

    def _render_safe_text_height(self, text_measurement: Dict[str, Any]) -> float:
        """Add a small guard so PPT text rendering cannot visually crowd boxes."""
        newline_count = int(text_measurement.get("newline_count", 0) or 0)
        newline_guard = min(0.28, newline_count * 0.025)
        return (
            float(text_measurement["optimal_height"]) * self.text_height_safety_factor
            + 0.12
            + newline_guard
        )

    def _section_bottom_safety_margin(self, section: Dict[str, Any]) -> float:
        """Extra room for styled section backgrounds to fully wrap content."""
        if section.get("text_content"):
            return self.text_bottom_safety_margin
        return max(0.10, self.text_bottom_safety_margin * 0.5)

    def _section_layout_scale(self, section: Dict) -> float:
        try:
            scale = float(section.get("_layout_compaction_scale", 1.0) or 1.0)
        except (TypeError, ValueError):
            scale = 1.0
        return min(1.0, max(0.5, scale))

    def _scaled_font_size(self, base_size: float, scale: float, role: str) -> int:
        bounds = self.config.get("typography", {}).get("size_bounds", {})
        default_min = self.config.get("typography", {}).get("sizes", {}).get("min_font_size", 36)
        role_min = (bounds.get(role) or [default_min])[0]
        return int(round(max(float(role_min), float(base_size) * scale)))
    
    def _create_section_title_design(self, section: Dict, column_x: float, start_y: float, column_width: float, state: PosterState) -> List[Dict]:
        """create section title with the style_spec-selected accent variant.

        Variants (all realised with existing renderer primitives):
          - rectangle_left: small golden-ratio color block left of the title (default)
          - underline: a thin accent rule beneath the title
          - full_bar: light title text on a full-width color bar
          - boxed: title inside a full-width color block (extra padding)
        """
        elements = []
        section_title = section.get("section_title", "")
        section_id = section.get("section_id", "")

        # get section title design from state
        title_design = state.get("section_title_design", {}).get("section_title_design", {})

        # find specific section application
        section_app = None
        for app in title_design.get("section_applications", []):
            if app.get("section_id") == section_id:
                section_app = app
                break
        section_app = section_app or {}

        # extract styling information
        title_styling = section_app.get("title_styling", {})
        accent_styling = section_app.get("accent_styling", {})
        accent_color = accent_styling.get("color", "#335f91")

        # resolve typography + selected variant from style_spec ∪ config
        typo = self._typo(state)
        layout_scale = self._section_layout_scale(section)
        section_title_font_size = self._scaled_font_size(
            typo["sizes"].get("section_title", 64),
            layout_scale,
            "section_title",
        )
        section_title_font = title_styling.get("font_family") or typo["fonts"].get("section_title", self.section_title_font_family)
        variant = typo.get("section_title_variant", "rectangle_left")
        color_scheme = state.get("color_scheme", {}) or {}
        text_on_theme = color_scheme.get("text_on_theme", "#FFFFFF")

        # common geometry
        title_padding = self.layout_constants["title_padding"]
        title_width = column_width - (2 * title_padding)
        base_title_x = column_x + title_padding
        precise_title_height = section_title_font_size / 72  # pt to inches

        def _title(
            x,
            y,
            width,
            text,
            color,
            priority=0.8,
            height=None,
            vertical_anchor="top",
        ):
            return {
                "type": "section_title",
                "x": x, "y": y, "width": width, "height": height or precise_title_height,
                "section_title": text,
                "font_family": section_title_font,
                "font_size": section_title_font_size,
                "font_weight": title_styling.get("font_weight", "bold"),
                "font_color": color,
                "alignment": title_styling.get("alignment", "left"),
                "vertical_anchor": vertical_anchor,
                "priority": priority,
            }

        if variant == "underline":
            elements.append(_title(base_title_x, start_y, title_width, section_title, title_styling.get("color", "#000000")))
            line_gap = precise_title_height * 0.15
            elements.append({
                "type": "title_accent_line",
                "x": base_title_x,
                "y": start_y + precise_title_height + line_gap,
                "width": title_width,
                "height": max(0.05, precise_title_height * 0.12),
                "color": accent_color,
                "priority": 0.7,
            })
        elif variant in ("full_bar", "boxed"):
            pad_v = precise_title_height * (0.35 if variant == "boxed" else 0.2)
            pad_h = precise_title_height * 0.5
            bar_height = precise_title_height + 2 * pad_v
            elements.append({
                "type": "title_accent_block",
                "x": base_title_x,
                "y": start_y,
                "width": title_width,
                "height": bar_height,
                "color": accent_color,
                "priority": 0.7,
            })
            # title text sits on top of the bar (higher priority renders later)
            elements.append(_title(
                base_title_x + pad_h,
                start_y,
                title_width - 2 * pad_h,
                section_title,
                text_on_theme,
                height=bar_height,
                vertical_anchor="middle",
            ))
        else:  # rectangle_left (default)
            rect_height = precise_title_height
            rect_width = rect_height * 0.618  # golden ratio width
            rect_y_offset = 10 / 72  # 10pt converted to inches
            title_x_offset = rect_height  # offset title by rectangle height
            elements.append({
                "type": "title_accent_block",
                "x": base_title_x,
                "y": start_y + rect_y_offset,
                "width": rect_width,
                "height": rect_height,
                "color": accent_color,
                "priority": 0.7,
            })
            elements.append(_title(base_title_x + title_x_offset, start_y, title_width, "    " + section_title, title_styling.get("color", "#000000")))

        return elements
    
    def _validate_precise_layout(self, layout_data: List[Dict], poster_width: float, 
                               poster_height: float) -> Dict[str, Any]:
        """validate layout for overlaps and overflow"""
        issues = []
        valid = True
        
        # check for overflow
        decorative_types = {"background_band", "section_container", "title_accent_block", "title_accent_line"}
        body_bottom_limit = self._body_bottom_limit(poster_height)

        for element in layout_data:
            if element.get("type") == "background_band":
                continue
            right_edge = element["x"] + element["width"]
            bottom_edge = element["y"] + element["height"]
            
            if right_edge > poster_width:
                issues.append(f"Element {element.get('id', 'unknown')} overflows right edge")
                valid = False
            
            if bottom_edge > poster_height:
                issues.append(f"Element {element.get('id', 'unknown')} overflows bottom edge")
                valid = False
            elif bottom_edge > body_bottom_limit and element.get("type") not in {"title", "aff_logo", "conf_logo"}:
                issues.append(f"Element {element.get('id', 'unknown')} enters bottom safe margin")
                valid = False
        
        # check for overlaps (simplified check)
        checkable_layout = [element for element in layout_data if element.get("type") not in decorative_types]
        for i, elem1 in enumerate(checkable_layout):
            for j, elem2 in enumerate(checkable_layout[i+1:], i+1):
                if self._elements_overlap(elem1, elem2):
                    issues.append(f"Elements {elem1.get('id', 'unknown')} and {elem2.get('id', 'unknown')} overlap")
                    valid = False
        
        # calculate space utilization
        total_used_area = sum(elem["width"] * elem["height"] for elem in layout_data)
        total_poster_area = poster_width * poster_height
        space_utilization = total_used_area / total_poster_area if total_poster_area > 0 else 0
        
        return {
            "valid": valid,
            "issues": issues,
            "space_utilization": space_utilization,
            "total_elements": len(layout_data)
        }
    
    def _elements_overlap(self, elem1: Dict, elem2: Dict) -> bool:
        """check if two elements overlap"""
        return not (
            elem1["x"] + elem1["width"] <= elem2["x"] or
            elem2["x"] + elem2["width"] <= elem1["x"] or
            elem1["y"] + elem1["height"] <= elem2["y"] or
            elem2["y"] + elem2["height"] <= elem1["y"]
        )
    
    def _create_spatial_layout(self, sections: List[Dict], column_distribution: Dict, 
                             available_height: float, column_width: float, state: PosterState) -> List[Dict]:
        """create precise spatial layout using css-like calculations"""
        
        log_agent_info(self.name, "creating spatial layout with css-like precision")
        
        # organize sections by spatial assignment
        columns = {
            "left": {"sections": [], "total_height": 0.0},
            "middle": {"sections": [], "total_height": 0.0}, 
            "right": {"sections": [], "total_height": 0.0}
        }
        
        for section in sections:
            column = section.get("column_assignment", "left")
            if column in columns:
                columns[column]["sections"].append(section)
        
        log_agent_info(self.name, f"organized sections: left={len(columns['left']['sections'])}, middle={len(columns['middle']['sections'])}, right={len(columns['right']['sections'])}")
        
        # calculate precise heights for each section
        for column_name, column_data in columns.items():
            for section in column_data["sections"]:
                section_height = self._calculate_precise_section_height(section, column_width, state, available_height)
                section["calculated_height"] = section_height
                column_data["total_height"] += section_height
        
        
        # return layout in expected format
        return [{
            "column_id": 0,
            "sections": [s for s in sections if s.get("column_assignment") == "left"],
            "estimated_height": columns["left"]["total_height"]
        }, {
            "column_id": 1, 
            "sections": [s for s in sections if s.get("column_assignment") == "middle"],
            "estimated_height": columns["middle"]["total_height"]
        }, {
            "column_id": 2,
            "sections": [s for s in sections if s.get("column_assignment") == "right"], 
            "estimated_height": columns["right"]["total_height"]
        }]
    
    def _calculate_precise_section_height(self, section: Dict, column_width: float, state: PosterState, available_height: float = None) -> float:
        """calculate precise section height using css box model"""
        
        total_height = 0.0
        typo = self._typo(state)
        layout_scale = self._section_layout_scale(section)

        # section title height (if exists)
        title = section.get("section_title", "")
        if title:
            title_padding = self.layout_constants["title_padding"]  # consistent with layout positioning
            title_measurement = measure_text_height(
                text_content=title,
                width_inches=column_width - (2 * title_padding),  # account for padding
                font_name=typo["fonts"].get("section_title", self.section_title_font_family),
                font_size=self._scaled_font_size(
                    typo["sizes"].get("section_title", 64),
                    layout_scale,
                    "section_title",
                ),
                line_spacing=1.0
            )
            title_height = title_measurement["optimal_height"] + 0.3  # title margin
            total_height += title_height

        # text content height with fixed line spacing
        text_content = section.get("text_content", [])
        if text_content:
            # join all bullet points with proper paragraph separation
            full_text = "\n\n".join(text_content)  # double newline between paragraphs

            text_padding = self.config["layout"]["text_padding"]["left_right"]  # consistent with layout positioning
            text_measurement = measure_text_height(
                text_content=full_text,
                width_inches=self._rendered_text_width(column_width, text_padding),
                font_name=typo["fonts"].get("body_text", self.body_text_font_family),
                font_size=self._scaled_font_size(
                    typo["sizes"].get("body_text", 44),
                    layout_scale,
                    "body_text",
                ),
                line_spacing=1.0
            )
            text_height = self._render_safe_text_height(text_measurement)
            total_height += text_height
        
        # visual assets height (fixed aspect ratio)
        visual_assets = section.get("visual_assets", [])
        for visual in visual_assets:
            visual_id = visual.get("visual_id", "")
            if visual_id:
                visual_padding = self.layout_constants["visual_padding"]  # consistent with layout positioning
                visual_width = column_width - (2 * visual_padding)
                final_visual_width, final_visual_height, scale_factor = self._calculate_visual_height(visual_id, visual_width, state, available_height)
                requested_scale = float(visual.get("scale_factor", visual.get("scale", 1.0)))
                requested_scale *= layout_scale
                if requested_scale > 0 and requested_scale != 1.0:
                    final_visual_height *= requested_scale
                # use the already-scaled height for section sizing (no double scaling)
                total_height += final_visual_height + 0.3  # visual margin
        
        # section padding and margins
        section_padding = self.layout_constants["section_padding"]
        total_height += section_padding + self._section_bottom_safety_margin(section)
        
        return total_height
    
    def _calculate_visual_height(self, visual_id: str, visual_width: float, state, available_height: float = None) -> tuple:
        """calculate proper visual width and height based on aspect ratio with auto-shrinking for large visuals
        
        returns: (final_width, final_height, scale_factor)
        """
        # visual width already accounts for padding (passed from caller)
        
        # get aspect ratio from state data
        images = state.get("images", {})
        tables = state.get("tables", {})
        
        # better default aspect ratios based on visual type
        if visual_id.startswith("table_"):
            aspect_ratio = 1.5  # tables are often wider than tall
        elif visual_id.startswith("figure_"):
            aspect_ratio = 1.2  # figures vary but often slightly wider
        else:
            aspect_ratio = self.layout_constants["default_logo_aspect_ratio"]  # default square
        
        # handle both formats: "figure_1"/"table_1" and "1"/"2" etc.
        lookup_id = visual_id
        
        # if visual_id has prefix, extract the number
        if visual_id.startswith("figure_"):
            lookup_id = visual_id.replace("figure_", "")
        elif visual_id.startswith("table_"):
            lookup_id = visual_id.replace("table_", "")
        
        # check in appropriate collection first based on visual_id prefix
        if visual_id.startswith("table_") and lookup_id in tables:
            found_aspect = tables[lookup_id].get("aspect", aspect_ratio)
            aspect_ratio = found_aspect
            log_agent_info(self.name, f"found visual {visual_id} -> {lookup_id} in tables, aspect={aspect_ratio:.2f}")
        elif visual_id.startswith("figure_") and lookup_id in images:
            found_aspect = images[lookup_id].get("aspect", aspect_ratio)
            aspect_ratio = found_aspect
            log_agent_info(self.name, f"found visual {visual_id} -> {lookup_id} in images, aspect={aspect_ratio:.2f}")
        elif lookup_id in images:
            found_aspect = images[lookup_id].get("aspect", aspect_ratio)
            aspect_ratio = found_aspect
            log_agent_info(self.name, f"found visual {visual_id} -> {lookup_id} in images, aspect={aspect_ratio:.2f}")
        elif lookup_id in tables:
            found_aspect = tables[lookup_id].get("aspect", aspect_ratio)
            aspect_ratio = found_aspect
            log_agent_info(self.name, f"found visual {visual_id} -> {lookup_id} in tables, aspect={aspect_ratio:.2f}")
        else:
            log_agent_warning(self.name, f"visual {visual_id} (lookup: {lookup_id}) not found in state data, using fallback aspect={aspect_ratio:.2f}")
            # debug: log available visual data
            log_agent_info(self.name, f"available images: {list(images.keys())}")
            log_agent_info(self.name, f"available tables: {list(tables.keys())}")
        
        # calculate original height from aspect ratio
        original_height = visual_width / aspect_ratio
        
        # check if shrinking is needed (height > 40% of column height)
        scale_factor = 1.0
        if available_height and original_height > (available_height * 0.4):
            scale_factor = 0.8  # shrink to 80% of original size
            log_agent_info(self.name, f"visual {visual_id} too large ({original_height:.2f}\" > 40% of {available_height:.2f}\"), shrinking to 80%")
        
        # apply scaling to both width and height to maintain aspect ratio
        final_width = visual_width * scale_factor
        final_height = original_height * scale_factor
        
        log_agent_info(self.name, f"visual {visual_id}: orig_w={visual_width:.2f}\", orig_h={original_height:.2f}\", scale={scale_factor:.1f}, final_w={final_width:.2f}\", final_h={final_height:.2f}\"")
        
        # return final width, height and scale factor for rendering
        return final_width, final_height, scale_factor
    


def layout_agent_node(state: PosterState) -> Dict[str, Any]:
    result = LayoutAgent()(state)
    return {
        **state,
        "design_layout": result["design_layout"],
        "column_assignment": result.get("column_assignment"),
        "tokens": result["tokens"],
        "current_agent": result["current_agent"],
        "errors": result["errors"]
    }
