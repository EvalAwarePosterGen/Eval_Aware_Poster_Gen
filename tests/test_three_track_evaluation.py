from __future__ import annotations

from eval_aware_poster_gen.evaluation.evaluate import (
    _diagnostic_ours_only_metrics,
    _official_score_from_components,
    _poster_artifact_status,
    _summarize_failure_aware,
)
from eval_aware_poster_gen.manifest import write_json


def test_artifact_status_counts_missing_poster_as_generation_failure(tmp_path):
    paper_dir = tmp_path / "0008"
    content_dir = paper_dir / "content"
    content_dir.mkdir(parents=True)
    (content_dir / "raw.md").write_text("# paper", encoding="utf-8")
    write_json(content_dir / "structured_sections.json", {"sections": []})
    write_json(content_dir / "reader_goals.json", {"reader_goals": []})

    status = _poster_artifact_status(paper_dir)

    assert status["artifact.poster_available"] == 0
    assert status["generation.failure"] == 1
    assert status["artifact.trace_available"] == 1
    assert status["artifact.failure_stage"] == "curator_or_storyboard"


def test_official_score_uses_hard_gate_cap():
    scores = _official_score_from_components({
        "qa_answerability": 0.95,
        "checklist_fulfillment": 0.95,
        "scan_understanding": 0.95,
        "visual_text_grounding": 0.95,
        "readability": 0.95,
        "layout_balance": 0.95,
        "visual_hierarchy": 0.95,
        "aesthetic_coherence": 0.95,
        "hard_gate_cap": 0.80,
    })

    assert scores["reader_facing_score_uncapped"] == 0.95
    assert scores["reader_facing_score"] == 0.80


def test_diagnostic_external_method_is_unavailable_even_with_trace(tmp_path):
    paper_dir = tmp_path / "postergen" / "0001"
    content_dir = paper_dir / "content"
    content_dir.mkdir(parents=True)
    write_json(content_dir / "reader_goals.json", {"reader_goals": [{"goal_id": "g1"}]})

    metrics = _diagnostic_ours_only_metrics(
        paper_dir,
        method_family="external",
        artifact_status={"artifact.failure_stage": "complete", "artifact.poster_available": 1},
    )

    assert metrics["diagnostic.ours_only.status"] == "unavailable"
    assert "diagnostic.ours_only.reader_goal_fulfillment" not in metrics


def test_diagnostic_ours_reads_trace_and_failure_stage(tmp_path):
    paper_dir = tmp_path / "ours" / "0030"
    content_dir = paper_dir / "content"
    content_dir.mkdir(parents=True)
    write_json(content_dir / "goal_coverage_report.json", {"overall_score": 0.7, "must_goal_coverage": 0.5})
    write_json(content_dir / "metric_scores.json", {
        "overall_score": 0.83,
        "layout": {"overflow_count": 0},
        "content": {"source_fidelity_proxy": 1.0},
    })
    write_json(content_dir / "metric_optimizer_trace.json", [{"current_score": 0.80, "selected": "compress"}])
    write_json(content_dir / "layout_safe_repair_report.json", {
        "pre_repair": {"overflow_count": 1},
        "post_repair": {"overflow_count": 0},
    })

    metrics = _diagnostic_ours_only_metrics(
        paper_dir,
        method_family="ours",
        artifact_status={"artifact.failure_stage": "renderer_or_artifact_export", "artifact.poster_available": 0},
    )

    assert metrics["diagnostic.ours_only.status"] == "generation_failed"
    assert metrics["diagnostic.ours_only.failure_stage"] == "renderer_or_artifact_export"
    assert metrics["diagnostic.ours_only.reader_goal_fulfillment"] == 0.7
    assert metrics["diagnostic.ours_only.optimizer_delta"] == 0.03
    assert metrics["diagnostic.ours_only.overflow_rescue_success"] == 1.0


def test_failure_aware_summary_reports_success_only_and_penalized_means():
    rows = [
        {"method": "ours", "generation.success": 1, "official.image_only.reader_facing_score": 0.8},
        {"method": "ours", "generation.success": 0},
    ]

    summary = _summarize_failure_aware(
        rows,
        score_fields=["official.image_only.reader_facing_score"],
        failure_penalty=0.0,
    )

    assert summary == [{
        "method": "ours",
        "attempted": 2,
        "success": 1,
        "failure": 1,
        "success_rate": 0.5,
        "official.image_only.reader_facing_score.success_only_mean": 0.8,
        "official.image_only.reader_facing_score.failure_penalized_mean": 0.4,
    }]
