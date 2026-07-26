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

from eval_aware_poster_gen.generation.core.agents.reader_goal_planner import (
    GoalCoverageEvaluator,
    ReaderGoalPlanner,
)
from eval_aware_poster_gen.generation.core.agents.eval_aware_balancer import EvalAwareBalancerAgent
from eval_aware_poster_gen.generation.core.agents.reader_state_agent import ReaderSimulationStateAgent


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
