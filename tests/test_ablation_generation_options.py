from __future__ import annotations

import json
import sys
import types
from pathlib import Path

from eval_aware_poster_gen.generation.generate import build_generation_commands
from eval_aware_poster_gen.manifest import write_json


def _install_dummy_module(name: str, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules.setdefault(name, module)


class _DummyMessage:
    def __init__(self, content: str = "", **kwargs):
        self.content = content
        self.type = kwargs.get("type", "")


_install_dummy_module("langchain_openai", ChatOpenAI=lambda **kwargs: object())
_install_dummy_module("langchain_core")
_install_dummy_module(
    "langchain_core.messages",
    AIMessage=_DummyMessage,
    HumanMessage=_DummyMessage,
    SystemMessage=_DummyMessage,
)
_install_dummy_module("langchain_community")
_install_dummy_module("langchain_community.callbacks")
_install_dummy_module("langchain_community.callbacks.manager", get_openai_callback=lambda: None)
_install_dummy_module("openai", OpenAI=lambda **kwargs: object())
_install_dummy_module("qrcode")

from eval_aware_poster_gen.generation.core.agents.reader_goal_planner import (
    GoalCoverageEvaluator,
    ReaderGoalPlanner,
)
from eval_aware_poster_gen.generation.core.agents.curator import StoryBoardCurator
from eval_aware_poster_gen.generation.core.agents.eval_aware_balancer import EvalAwareBalancerAgent
from eval_aware_poster_gen.generation.core.agents.eval_aware_layout import EvalAwareLayoutAgent
from eval_aware_poster_gen.generation.core.agents.eval_metrics import PosterMetricEvaluator
from eval_aware_poster_gen.generation.core.agents.font_agent import FontAgent
from eval_aware_poster_gen.generation.core.agents.metric_guided_optimizer import MetricGuidedLayoutOptimizer
from eval_aware_poster_gen.generation.core.agents.reader_state_agent import ReaderSimulationStateAgent
from eval_aware_poster_gen.generation.core.agents.renderer import Renderer


def _dataset(tmp_path: Path) -> Path:
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    for paper_id in ["0001", "0002"]:
        (dataset / f"{paper_id}.pdf").write_text("pdf", encoding="utf-8")
    write_json(dataset / "manifest.json", {
        "dataset_id": "unit",
        "papers": [
            {"paper_id": "0001", "paper_path": "0001.pdf"},
            {"paper_id": "0002", "paper_path": "0002.pdf"},
        ],
    })
    return dataset


def test_ablation_flags_and_oracle_template_expand_in_generation_commands(tmp_path):
    dataset = _dataset(tmp_path)
    config = {
        "input_dataset": str(dataset),
        "output_dir": str(tmp_path / "generated"),
        "method": "eval_aware",
        "models": {"text": "gpt-4.1-2025-04-14", "vision": "gpt-4.1-2025-04-14"},
        "options": {
            "disable_reader_goal_planner": True,
            "disable_reader_state_agent": True,
            "reader_goals_oracle_template": str(tmp_path / "oracle" / "{paper_id}" / "content" / "reader_goals.json"),
            "disable_generation_vlm": True,
        },
    }

    commands = build_generation_commands(config)

    assert len(commands) == 2
    first = commands[0]
    joined = " ".join(first)
    assert "--disable_reader_goal_planner" in first
    assert "--disable_reader_state_agent" in first
    assert "--disable_post_render_vlm" in first
    assert "--reader_goals_oracle_path" in first
    assert "oracle/0001/content/reader_goals.json" in joined
    assert "{paper_id}" not in joined


def test_reader_critic_passes_expand_in_generation_commands(tmp_path):
    dataset = _dataset(tmp_path)
    config = {
        "input_dataset": str(dataset),
        "output_dir": str(tmp_path / "generated"),
        "method": "eval_aware",
        "models": {"text": "gpt-4.1-2025-04-14", "vision": "gpt-4.1-2025-04-14"},
        "options": {
            "reader_critic_passes": ["skim_5s", "deep_read"],
            "disable_generation_vlm": True,
        },
    }

    first = build_generation_commands(config)[0]

    assert "--reader_critic_passes" in first
    assert first[first.index("--reader_critic_passes") + 1] == "skim_5s,deep_read"


def test_reader_goal_planner_skip_writes_empty_goals_and_curator_block(tmp_path):
    state = {
        "output_dir": str(tmp_path / "paper"),
        "eval_aware_options": {"disable_reader_goal_planner": True},
    }

    result = ReaderGoalPlanner()(state)

    assert result["curator_reader_goals"] == {}
    assert result["reader_goals"]["status"] == "skipped"
    assert result["reader_goals"]["reader_goals"] == []
    saved = json.loads((tmp_path / "paper" / "content" / "reader_goals.json").read_text(encoding="utf-8"))
    assert saved["status"] == "skipped"


def test_reader_goal_planner_fallback_is_content_first_not_skim():
    planner = ReaderGoalPlanner()

    goals = planner._fallback_goals({
        "narrative_content": {},
        "classified_visuals": {"key_visual": "figure_1"},
    })["reader_goals"]

    assert goals[0]["stage"] == "understand_30s"
    assert goals[0]["answer_type"] == "problem"
    skim_goals = [goal for goal in goals if goal["stage"] == "skim_5s"]
    assert len(skim_goals) == 1
    assert skim_goals[0]["required_visuals"] == []


def test_reader_goal_planner_relabels_problem_from_skim_and_caps_visual_entry():
    planner = ReaderGoalPlanner()
    fallback = planner._fallback_goals({"narrative_content": {}, "classified_visuals": {}})
    parsed = {
        "reader_goal_summary": "test",
        "reader_goals": [
            {"goal_id": "x1", "stage": "skim_5s", "answer_type": "problem", "question": "What problem?", "expected_answer": "problem", "priority": "should"},
            {"goal_id": "x2", "stage": "skim_5s", "answer_type": "visual_entry", "question": "Where enter?", "expected_answer": "entry", "priority": "should", "required_visuals": ["figure_1"]},
            {"goal_id": "x3", "stage": "skim_5s", "answer_type": "visual_entry", "question": "Where next?", "expected_answer": "path", "priority": "should"},
            {"goal_id": "x4", "stage": "skim_5s", "answer_type": "visual_entry", "question": "Which anchor?", "expected_answer": "anchor", "priority": "should"},
            {"goal_id": "x5", "stage": "understand_30s", "answer_type": "method", "question": "What method?", "expected_answer": "method", "priority": "should"},
        ],
    }

    normalized = planner._normalize_goals(parsed, fallback)["reader_goals"]

    assert normalized[0]["stage"] == "understand_30s"
    assert normalized[0]["answer_type"] == "problem"
    assert len([goal for goal in normalized if goal["stage"] == "skim_5s"]) <= 2
    assert all(not goal["required_visuals"] for goal in normalized if goal["stage"] == "skim_5s")


def test_curator_filters_generic_and_placeholder_visuals_before_planning(tmp_path):
    curator = StoryBoardCurator()
    images = {
        "1": {"caption": "Figure 1", "aspect": 1.0},
        "2": {"caption": "BMC publisher logo check for updates", "aspect": 1.0},
        "3": {"caption": "Hierarchical SVM workflow for parent and child classifiers.", "aspect": 1.5},
    }
    classified = {
        "key_visual": "figure_1",
        "method_workflow": ["figure_1", "figure_3"],
        "problem_illustration": ["figure_2"],
    }
    reader_goals = {
        "reader_goals": [{
            "goal_id": "g1",
            "required_visuals": ["figure_1", "figure_3"],
            "poster_design_hint": "Use safe visuals.",
        }]
    }

    safe_images, safe_tables, safe_classified, safe_goals, report = curator._filter_visual_inputs(
        images,
        {},
        classified,
        reader_goals,
    )

    assert set(safe_images) == {"3"}
    assert safe_tables == {}
    assert safe_classified["key_visual"] is None
    assert safe_classified["method_workflow"] == ["figure_3"]
    assert safe_classified["problem_illustration"] == []
    assert safe_goals["reader_goals"][0]["required_visuals"] == ["figure_3"]
    assert report["rejected_visual_ids"] == ["figure_1", "figure_2"]


def test_curator_moves_visual_to_better_matching_section(tmp_path):
    curator = StoryBoardCurator()
    story_board = {
        "spatial_content_plan": {
            "sections": [
                {
                    "section_id": "annotation_challenge",
                    "section_title": "Annotation Challenges",
                    "column_assignment": "left",
                    "text_content": [
                        "Manual annotation is slow, labor-intensive, and hard to reproduce.",
                        "No R-based tool meets all criteria for reliable automatic cell type classification.",
                    ],
                    "visual_assets": [{"visual_id": "table_1", "visual_purpose": "Summarizes competing tools."}],
                },
                {
                    "section_id": "prior_approaches",
                    "section_title": "Prior Approaches",
                    "column_assignment": "left",
                    "text_content": [
                        "Existing tools include projection, correlation, marker-driven, and machine learning strategies.",
                        "Most tools rarely support ambiguous assignment or hierarchical classification.",
                    ],
                    "visual_assets": [],
                },
            ]
        }
    }
    state = {"output_dir": str(tmp_path / "paper")}

    aligned = curator._align_story_board_visuals(
        story_board,
        images={},
        tables={
            "1": {
                "caption": "Table 1 Structured list of existing tools to automatically classify cell types in scRNA-seq datasets.",
            }
        },
        classified_visuals={"supporting": ["table_1"]},
        state=state,
    )

    sections = aligned["spatial_content_plan"]["sections"]
    assert sections[0]["visual_assets"] == []
    assert sections[1]["visual_assets"][0]["visual_id"] == "table_1"
    report = json.loads((tmp_path / "paper" / "content" / "visual_section_alignment_report.json").read_text(encoding="utf-8"))
    assert report["actions"][0]["action"] == "move_visual_to_better_section"
    assert report["actions"][0]["to_section"] == "prior_approaches"


def test_curator_keeps_goal_required_visual_on_answering_section(tmp_path):
    curator = StoryBoardCurator()
    story_board = {
        "spatial_content_plan": {
            "sections": [
                {
                    "section_id": "intro_problem",
                    "section_title": "Problem Context",
                    "column_assignment": "left",
                    "design_role": "problem",
                    "answers_reader_goals": ["g1"],
                    "text_content": [
                        "Limited labels create unstable semi-supervised training.",
                        "The paper motivates a more reliable detector training recipe.",
                    ],
                    "visual_assets": [{
                        "visual_id": "figure_1",
                        "visual_purpose": "",
                    }],
                },
                {
                    "section_id": "core_method",
                    "section_title": "Our Approach",
                    "column_assignment": "middle",
                    "design_role": "method",
                    "answers_reader_goals": ["g2"],
                    "text_content": [
                        "Semi-DETR combines stage-wise hybrid matching, cross-view query consistency, and pseudo-label mining.",
                        "The framework modifies teacher-student DETR training.",
                    ],
                    "visual_assets": [],
                },
            ]
        }
    }
    state = {
        "output_dir": str(tmp_path / "paper"),
        "reader_goals": {
            "reader_goals": [{
                "goal_id": "g1",
                "answer_type": "problem",
                "required_visuals": ["figure_1"],
            }]
        },
    }

    aligned = curator._align_story_board_visuals(
        story_board,
        images={
            "1": {
                "caption": (
                    "Figure 1. Semi-DETR framework with stage-wise hybrid matching, "
                    "cross-view query consistency, and pseudo label mining."
                ),
            }
        },
        tables={},
        classified_visuals={"problem_illustration": ["figure_1"]},
        state=state,
    )

    sections = aligned["spatial_content_plan"]["sections"]
    assert sections[0]["visual_assets"][0]["visual_id"] == "figure_1"
    assert sections[1]["visual_assets"] == []
    report = json.loads((tmp_path / "paper" / "content" / "visual_section_alignment_report.json").read_text(encoding="utf-8"))
    assert report["actions"][0]["action"] == "keep_goal_required_visual"
    assert report["actions"][0]["goal_ids"] == ["g1"]


def test_metric_visual_fill_skips_curator_rejected_visuals():
    optimizer = MetricGuidedLayoutOptimizer()
    state = {
        "classified_visuals": {
            "main_results": ["figure_1", "figure_3"],
            "supporting": ["figure_2"],
        },
        "images": {
            "1": {"caption": "Figure 1"},
            "2": {"caption": "Figure 2"},
            "3": {"caption": "Valid result caption"},
            "4": {"caption": "Fallback valid caption"},
        },
        "tables": {},
        "visual_grounding_filter_report": {
            "rejected_visual_ids": ["figure_1", "figure_2"],
        },
    }

    assert optimizer._unused_visual_fill_order(state, used=set()) == [
        ("figure_3", "main_results"),
        ("figure_4", "supporting"),
    ]


def test_goal_coverage_empty_goals_are_skipped_not_zero(tmp_path):
    state = {
        "output_dir": str(tmp_path / "paper"),
        "reader_goals": {"status": "skipped", "reader_goals": []},
        "story_board": {"spatial_content_plan": {"sections": [{"title": "Method"}]}},
    }

    result = GoalCoverageEvaluator()(state)

    assert result["goal_coverage_report"]["status"] == "skipped"
    assert "overall_score" not in result["goal_coverage_report"]


def test_reader_state_skip_preserves_storyboard_and_writes_trace(tmp_path):
    story_board = {
        "spatial_content_plan": {
            "sections": [
                {
                    "section_id": "s1",
                    "title": "Method",
                    "bullets": ["One compact method bullet."],
                }
            ]
        }
    }
    state = {
        "output_dir": str(tmp_path / "paper"),
        "eval_aware_options": {"disable_reader_state_agent": True},
        "story_board": story_board,
        "reader_goals": {"reader_goals": [{"goal_id": "g1", "priority": "must"}]},
        "goal_coverage_report": {"overall_score": 0.5, "must_goal_coverage": 0.5},
    }

    result = ReaderSimulationStateAgent()(state)

    assert result["story_board"] == story_board
    assert result["reader_simulation_state"]["status"] == "skipped"
    assert result["layout_budget_report"]["status"] == "skipped"
    content_dir = tmp_path / "paper" / "content"
    assert json.loads((content_dir / "reader_simulation_state.json").read_text(encoding="utf-8"))["status"] == "skipped"
    assert json.loads((content_dir / "storyboard_self_critique.json").read_text(encoding="utf-8"))["status"] == "skipped"
    assert json.loads((content_dir / "layout_budget_report.json").read_text(encoding="utf-8"))["status"] == "skipped"


def test_repair_stack_skips_safely_when_critic_provides_no_proposals(tmp_path):
    story_board = {"spatial_content_plan": {"sections": []}}
    state = {
        "output_dir": str(tmp_path / "paper"),
        "story_board": story_board,
        "optimized_story_board": story_board,
        "repair_proposals": [],
        "metric_scores": {
            "overall_score": 0.8,
            "layout": {
                "layout_health": 0.9,
                "overflow_count": 0,
                "column_utilization": {"left": 0.8, "middle": 0.75, "right": 0.7},
            },
        },
    }

    result = EvalAwareBalancerAgent()(state)

    report = result["layout_safe_repair_report"]
    assert report["status"] == "skipped"
    assert report["reason"] == "no_repair_proposals"
    assert result["repair_actions"] == []
    saved = json.loads((tmp_path / "paper" / "content" / "layout_safe_repair_report.json").read_text(encoding="utf-8"))
    assert saved["status"] == "skipped"


def test_layout_safe_balancer_rejects_semantic_addition_when_tight():
    balancer = EvalAwareBalancerAgent()
    current_metrics = {
        "layout": {
            "overflow_count": 0,
            "layout_health": 0.9,
            "column_utilization": {"left": 0.82, "middle": 0.84, "right": 0.83},
        },
        "design": {"whitespace_ratio": 0.34},
    }
    candidate_metrics = {
        "layout": {
            "overflow_count": 0,
            "layout_health": 0.9,
            "column_utilization": {"left": 0.82, "middle": 0.9, "right": 0.83},
        },
        "design": {"whitespace_ratio": 0.31},
    }

    assert balancer._content_addition_would_crowd(
        {"action": "add_takeaway"},
        current_metrics,
        candidate_metrics,
    )
    assert not balancer._content_addition_would_crowd(
        {"action": "compress_section"},
        current_metrics,
        candidate_metrics,
    )


def test_optional_visual_balance_does_not_require_every_column_to_have_image():
    evaluator = PosterMetricEvaluator()

    assert evaluator._optional_visual_balance({"left": 0, "middle": 0, "right": 0}, 0) == 1.0
    assert evaluator._optional_visual_balance({"left": 1, "middle": 0, "right": 0}, 1) == 1.0
    assert evaluator._optional_visual_balance({"left": 3, "middle": 0, "right": 1}, 4) == 1.0
    assert evaluator._optional_visual_balance({"left": 4, "middle": 0, "right": 0}, 4) < 0.67


def test_font_styling_preserves_layout_computed_font_size():
    agent = FontAgent.__new__(FontAgent)
    typo = {"fonts": {"body_text": "Calibri"}, "sizes": {"body_text": 48}}
    element = {"type": "text", "id": "method_text", "content": "One compact bullet.", "font_size": 36}

    agent._apply_content_styling(element, {"text": "#111111"}, {}, typo)

    assert element["font_family"] == "Calibri"
    assert element["font_color"] == "#111111"
    assert element["font_size"] == 36

    missing = {"type": "text", "id": "method_text", "content": "One compact bullet."}
    agent._apply_content_styling(missing, {"text": "#111111"}, {}, typo)
    assert missing["font_size"] == 48


def test_renderer_uses_40pt_as_real_layout_font_not_default_sentinel():
    renderer = Renderer()
    renderer.styling_interfaces = {"font_sizes": {"body_text": 48}}

    assert renderer._effective_text_font_size(40) == 40
    assert renderer._effective_text_font_size(None) == 48
    assert renderer._effective_text_font_size(32) == 36


def test_renderer_normalizes_webp_logo_with_png_suffix(tmp_path):
    from PIL import Image

    source = tmp_path / "aff.png"
    Image.new("RGB", (32, 24), (20, 80, 140)).save(source, format="WEBP")
    renderer = Renderer()

    normalized = Path(renderer._normalize_logo_for_pptx(str(source), {"output_dir": str(tmp_path / "paper")}))

    assert normalized.exists()
    assert normalized.suffix == ".png"
    with Image.open(normalized) as img:
        assert img.format == "PNG"
        assert img.size == (32, 24)


def test_final_font_uplift_only_changes_text_font_size(tmp_path, monkeypatch):
    def fake_measure_text_height(text_content, width_inches, font_name="Arial", font_size=44, line_spacing=1.0, precision=0.001):
        return {
            "optimal_height": (font_size / 72) * max(1, len([line for line in text_content.splitlines() if line.strip()])),
            "newline_count": text_content.count("\n"),
        }

    monkeypatch.setattr(
        "eval_aware_poster_gen.generation.core.agents.eval_aware_layout.measure_text_height",
        fake_measure_text_height,
    )
    agent = EvalAwareLayoutAgent()
    layout = [
        {"type": "section_container", "id": "s1_box", "section_id": "s1", "x": 1, "y": 4, "width": 16, "height": 5},
        {"type": "visual", "id": "s1_figure_3", "visual_id": "figure_3", "x": 1.3, "y": 4.5, "width": 7, "height": 2.5, "font_size": 36},
        {"type": "text", "id": "s1_text", "x": 1.3, "y": 7.2, "width": 15.4, "height": 1.6, "content": "One compact bullet.", "font_size": 36, "line_spacing": 1.0},
    ]
    before_geometry = agent._layout_geometry_signature(layout)
    state = {
        "output_dir": str(tmp_path / "paper"),
        "design_layout": layout,
        "style_spec": {"font_sizes": {"body_text": 44}},
    }

    result = agent._apply_final_font_uplift(state)

    assert agent._layout_geometry_signature(result["design_layout"]) == before_geometry
    assert result["design_layout"][1]["visual_id"] == "figure_3"
    assert result["design_layout"][2]["content"] == "One compact bullet."
    assert result["design_layout"][2]["font_size"] > 36
    report = result["font_uplift_report"]
    assert report["status"] == "complete"
    assert report["accepted_count"] == 1
    assert report["no_box_geometry_changes"]
    saved = json.loads((tmp_path / "paper" / "content" / "font_uplift_report.json").read_text(encoding="utf-8"))
    assert saved["items"][0]["accepted"]


def test_final_font_uplift_keeps_original_font_when_no_safe_larger_size(tmp_path, monkeypatch):
    def fake_measure_text_height(text_content, width_inches, font_name="Arial", font_size=44, line_spacing=1.0, precision=0.001):
        return {
            "optimal_height": (font_size / 72) * 1.2,
            "newline_count": text_content.count("\n"),
        }

    monkeypatch.setattr(
        "eval_aware_poster_gen.generation.core.agents.eval_aware_layout.measure_text_height",
        fake_measure_text_height,
    )
    agent = EvalAwareLayoutAgent()
    state = {
        "output_dir": str(tmp_path / "paper"),
        "design_layout": [
            {"type": "text", "id": "tight_text", "x": 1, "y": 5, "width": 12, "height": 0.63, "content": "A tight bullet.", "font_size": 36, "line_spacing": 1.0},
        ],
    }

    result = agent._apply_final_font_uplift(state)

    item = result["font_uplift_report"]["items"][0]
    assert result["design_layout"][0]["font_size"] == 36
    assert not item["accepted"]
    assert item["reason"] in {
        "original_font_exceeds_box_keep_layout_font",
        "no_safe_larger_font_size",
    }
