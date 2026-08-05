from __future__ import annotations

from eval_aware_poster_gen.evaluation import evaluate as evaluate_module
from eval_aware_poster_gen.evaluation.evaluate import (
    DEFAULT_FAILURE_AWARE_SCORE_FIELDS,
    _as_report_dict,
    _diagnostic_ours_only_metrics,
    _legacy_original_metrics,
    _official_score_from_components,
    _poster_artifact_status,
    _section_visual_grounding_report,
    _summarize_failure_aware,
)
from eval_aware_poster_gen.evaluation.planner_eval import _deterministic_metrics as planner_deterministic_metrics
from eval_aware_poster_gen.manifest import write_json
from eval_aware_poster_gen.reader_pass_rubric import (
    READER_PASS_KEYS,
    official_image_only_score_schema,
    reader_pass_trace,
)


def test_reader_pass_rubric_keeps_stable_keys_and_new_semantics():
    assert READER_PASS_KEYS == ("skim_5s", "understand_30s", "deep_read")
    trace = reader_pass_trace()
    assert trace[0]["name"] == "skim_5s"
    assert "visual entry" in trace[0]["label"]
    assert trace[1]["score_field"] == "understand_30s_score"
    assert trace[2]["score_field"] == "deep_read_score"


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
        "skim_5s_score": 0.95,
        "understand_30s_score": 0.95,
        "deep_read_score": 0.95,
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
    assert scores["reader_task_balance_score"] == 0.95
    assert "poster_proxy_score" not in scores


def test_official_score_does_not_mix_legacy_proxy_dimensions():
    scores = _official_score_from_components({
        "qa_answerability": 0.8,
        "checklist_fulfillment": 0.8,
        "scan_understanding": 0.8,
        "visual_text_grounding": 0.8,
        "readability": 0.1,
        "layout_balance": 0.1,
        "visual_hierarchy": 0.1,
        "aesthetic_coherence": 0.1,
        "hard_gate_cap": 1.0,
    })

    assert scores["reader_utility_score"] == 0.8
    assert scores["reader_facing_score_uncapped"] == 0.8
    assert scores["reader_facing_score"] == 0.8
    assert "poster_proxy_score" not in scores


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


def test_legacy_metrics_exports_overall_formula_subscores(monkeypatch, tmp_path):
    paper_dir = tmp_path / "0001"
    paper_dir.mkdir()
    (paper_dir / "0001.png").write_bytes(b"png")

    monkeypatch.setattr(evaluate_module, "_internal_metrics", lambda *args, **kwargs: {
        "internal.overall_score": 0.77,
        "internal.subscores.content_fidelity": 0.81,
        "internal.subscores.paperquiz_coverage": 0.82,
        "internal.subscores.layout_health": 0.83,
        "internal.subscores.readability": 0.84,
        "internal.subscores.aesthetic_proxy": 0.85,
        "internal.layout.layout_health": 0.83,
    })
    monkeypatch.setattr(evaluate_module, "_vlm_report", lambda *args, **kwargs: {
        "internal.vlm.readability": 0.91,
        "internal.vlm.layout_balance": 0.92,
    })
    monkeypatch.setattr(evaluate_module, "_qa_eval_report", lambda *args, **kwargs: {
        "avg_detail_accuracy": 0.93,
        "avg_understanding_accuracy": 0.94,
    })
    monkeypatch.setattr(evaluate_module, "_checklist_eval_report", lambda *args, **kwargs: {
        "common_score": 0.95,
        "specific_score": 0.96,
    })

    metrics = _legacy_original_metrics(
        paper_dir,
        tmp_path / "assets" / "0001",
        {"models": {}, "poster": {"width": 54, "height": 36}},
        skip_existing=False,
    )

    assert metrics["legacy.original_metrics.overall_score"] == 0.77
    assert metrics["legacy.original_metrics.subscores.content_fidelity"] == 0.81
    assert metrics["legacy.original_metrics.subscores.paperquiz_coverage"] == 0.82
    assert metrics["legacy.original_metrics.subscores.layout_health"] == 0.83
    assert metrics["legacy.original_metrics.subscores.readability"] == 0.84
    assert metrics["legacy.original_metrics.subscores.aesthetic_proxy"] == 0.85


def test_section_visual_grounding_does_not_penalize_optional_missing_visual(tmp_path):
    paper_dir = tmp_path / "0001"
    content_dir = paper_dir / "content"
    content_dir.mkdir(parents=True)
    write_json(content_dir / "story_board.json", {
        "spatial_content_plan": {
            "sections": [{
                "section_id": "overview",
                "section_title": "Overview",
                "design_role": "problem",
                "text_content": ["The paper studies scalable annotation without citing a required figure."],
                "visual_assets": [],
            }]
        }
    })

    report = _section_visual_grounding_report(paper_dir)

    assert report["status"] == "complete"
    assert report["overall_score"] == 1.0
    assert report["evaluated_visual_count"] == 0
    assert report["wrong_visual_count"] == 0
    assert report["missing_required_visual_count"] == 0
    assert report["no_visual_section_count"] == 1
    assert report["visual_optional_policy"] == "no penalty for absent content visual"


def test_section_visual_grounding_scores_relevant_method_visual_high(tmp_path):
    paper_dir = tmp_path / "0002"
    content_dir = paper_dir / "content"
    assets_dir = paper_dir / "assets"
    content_dir.mkdir(parents=True)
    assets_dir.mkdir()
    write_json(content_dir / "story_board.json", {
        "spatial_content_plan": {
            "sections": [{
                "section_id": "method",
                "section_title": "Hierarchical SVMs",
                "design_role": "method",
                "text_content": ["The method uses hierarchical SVM classifiers organized as parent-child models."],
                "source_evidence": [{
                    "section_name": "Implementation",
                    "evidence_text": "Hierarchical SVM classifiers form parent and child models for cell type annotation.",
                }],
                "visual_assets": [{
                    "visual_id": "figure_1",
                    "visual_purpose": "Hierarchical SVM workflow for parent-child classifiers.",
                    "placement_rationale": "This method visual explains the model organization.",
                }],
            }]
        }
    })
    write_json(assets_dir / "figures.json", {
        "1": {
            "caption": "Hierarchical SVM classifier workflow showing parent and child cell type models.",
            "aspect": 1.5,
        }
    })
    write_json(content_dir / "classified_visuals.json", {
        "key_visual": "figure_1",
        "method_workflow": ["figure_1"],
    })
    write_json(content_dir / "structured_sections.json", {
        "paper_sections": [{
            "section_name": "Implementation",
            "section_type": "method",
            "content": "Hierarchical SVM classifiers form parent and child models.",
            "contains_figures": ["figure_1"],
        }]
    })

    report = _section_visual_grounding_report(paper_dir)

    assert report["overall_score"] >= 0.75
    assert report["wrong_visual_count"] == 0
    assert report["evaluated_visual_count"] == 1
    assert report["per_section_visual_grounding"][0]["visuals"][0]["verdict"] == "grounded"


def test_section_visual_grounding_penalizes_wrong_or_logo_visual_more_than_missing(tmp_path):
    paper_dir = tmp_path / "0003"
    content_dir = paper_dir / "content"
    assets_dir = paper_dir / "assets"
    content_dir.mkdir(parents=True)
    assets_dir.mkdir()
    write_json(content_dir / "story_board.json", {
        "spatial_content_plan": {
            "sections": [
                {
                    "section_id": "method",
                    "section_title": "Training Method",
                    "design_role": "method",
                    "text_content": ["The method trains a retrieval augmented verifier for factual question answering."],
                    "visual_assets": [{
                        "visual_id": "figure_1",
                        "visual_purpose": "Publisher logo placeholder.",
                        "placement_rationale": "BMC logo used as decorative filler.",
                    }],
                },
                {
                    "section_id": "result",
                    "section_title": "Accuracy Result",
                    "design_role": "result",
                    "text_content": ["The accuracy result is shown in Figure 2."],
                    "visual_assets": [],
                },
            ]
        }
    })
    write_json(assets_dir / "figures.json", {
        "1": {
            "caption": "BMC publisher logo check for updates",
            "aspect": 1.0,
        }
    })
    write_json(content_dir / "classified_visuals.json", {
        "problem_illustration": ["figure_1"],
    })

    report = _section_visual_grounding_report(paper_dir)

    assert report["wrong_visual_count"] == 1
    assert report["missing_required_visual_count"] == 1
    assert report["overall_score"] < 0.65
    assert report["per_section_visual_grounding"][0]["visuals"][0]["verdict"] == "wrong_visual"


def test_failure_aware_defaults_include_legacy_formula_subscores():
    for field in [
        "official.image_only.skim_5s_score",
        "official.image_only.understand_30s_score",
        "official.image_only.deep_read_score",
        "official.image_only.reader_task_balance_score",
        "official.image_only.qa_answerability",
        "official.image_only.checklist_fulfillment",
        "official.image_only.scan_understanding",
        "official.image_only.visual_text_grounding",
        "official.image_only.readability",
        "official.image_only.layout_balance",
        "official.image_only.visual_hierarchy",
        "official.image_only.aesthetic_coherence",
        "official.image_only.hard_gate_cap",
        "legacy.original_metrics.subscores.content_fidelity",
        "legacy.original_metrics.subscores.paperquiz_coverage",
        "legacy.original_metrics.subscores.layout_health",
        "legacy.original_metrics.subscores.readability",
        "legacy.original_metrics.subscores.aesthetic_proxy",
        "legacy.original_metrics.section_visual_grounding",
        "diagnostic.ours_only.accepted_optimizer_actions",
    ]:
        assert field in DEFAULT_FAILURE_AWARE_SCORE_FIELDS


def test_official_image_only_schema_includes_reader_pass_scores():
    schema = official_image_only_score_schema()

    assert '"skim_5s_score": 0.0' in schema
    assert '"understand_30s_score": 0.0' in schema
    assert '"deep_read_score": 0.0' in schema


def test_planner_stage_role_alignment_flags_problem_in_skim():
    reader_goals = {
        "reader_goals": [
            {
                "goal_id": "g1",
                "stage": "skim_5s",
                "answer_type": "problem",
                "question": "What problem does the paper solve?",
                "expected_answer": "A concise problem statement.",
                "priority": "must",
            },
            {
                "goal_id": "g2",
                "stage": "understand_30s",
                "answer_type": "method",
                "question": "What method is proposed?",
                "expected_answer": "A concise method statement.",
                "priority": "must",
            },
            {
                "goal_id": "g3",
                "stage": "deep_read",
                "answer_type": "evidence",
                "question": "Which evidence supports the result?",
                "expected_answer": "A figure or table supports the claim.",
                "priority": "should",
            },
        ]
    }

    metrics = planner_deterministic_metrics(reader_goals, {"paper_sections": []}, {})

    assert metrics["stage_role_alignment"] == 0.6666666666666666
    assert metrics["invalid_stage_role_goals"][0]["goal_id"] == "g1"


def test_as_report_dict_unwraps_judge_list_response():
    report = _as_report_dict([{"readability": 0.9}])

    assert report["readability"] == 0.9
    assert report["response_wrapped_in_list"] is True


def test_as_report_dict_marks_list_without_object_invalid():
    report = _as_report_dict([0.1, 0.2])

    assert report["status"] == "invalid_response"
    assert report["reason"] == "json_list_without_object"
