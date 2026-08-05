"""
Main workflow pipeline for paper-to-poster generation
"""

import argparse
import os
import json
import time
from pathlib import Path
from dotenv import load_dotenv
from typing import List, Dict, Any, Optional, Callable

# langgraph imports
from langgraph.graph import StateGraph, START, END

from eval_aware_poster_gen.generation.core.state.poster_state import create_state, PosterState
from eval_aware_poster_gen.generation.core.agents.parser import parser_node
from eval_aware_poster_gen.generation.core.agents.reader_goal_planner import (
    goal_coverage_evaluator_node,
    reader_goal_planner_node,
)
from eval_aware_poster_gen.generation.core.agents.curator import curator_node
from eval_aware_poster_gen.generation.core.agents.eval_aware_layout import eval_aware_layout_node
from eval_aware_poster_gen.generation.core.agents.section_title_designer import section_title_designer_node
from eval_aware_poster_gen.generation.core.agents.color_agent import color_agent_node
from eval_aware_poster_gen.generation.core.agents.stylist_agent import stylist_agent_node
from eval_aware_poster_gen.generation.core.agents.font_agent import font_agent_node
from eval_aware_poster_gen.generation.core.agents.renderer import renderer_node
from eval_aware_poster_gen.generation.core.agents.post_render_vlm_critic import post_render_vlm_critic_node
from eval_aware_poster_gen.utils.logging_utils import log_agent_info, log_agent_success, log_agent_error

PACKAGE_ROOT = Path(__file__).resolve().parents[3]
PROJECT_ROOT = PACKAGE_ROOT.parent
env_path = PROJECT_ROOT / ".env"
package_env_path = PACKAGE_ROOT / ".env"
if env_path.exists():
    load_dotenv(env_path, override=True)
if package_env_path.exists():
    load_dotenv(package_env_path, override=True)


def create_timing_wrapper(node_func: Callable, component_name: str) -> Callable:
    """Wrap agent node with timing tracking"""
    def wrapper(state: PosterState) -> PosterState:
        start_time = time.time()
        result = node_func(state)
        end_time = time.time()
        elapsed = round(end_time - start_time, 2)

        if component_name == "parser":
            result["timing_metrics"].parser_time = elapsed
        elif component_name == "reader_goal_planner":
            result["timing_metrics"].reader_goal_planner_time = elapsed
        elif component_name == "curator":
            result["timing_metrics"].curator_time = elapsed
        elif component_name == "goal_coverage_evaluator":
            result["timing_metrics"].goal_coverage_evaluator_time = elapsed
        elif component_name == "layout_optimizer":
            result["timing_metrics"].layout_optimizer_time = elapsed
        elif component_name == "color_agent":
            result["timing_metrics"].color_agent_time = elapsed
        elif component_name == "stylist_agent":
            result["timing_metrics"].stylist_agent_time = elapsed
        elif component_name == "font_agent":
            result["timing_metrics"].font_agent_time = elapsed
        elif component_name == "section_title_designer":
            result["timing_metrics"].title_designer_time = elapsed
        elif component_name == "renderer":
            result["timing_metrics"].renderer_time = elapsed

        return result
    return wrapper

def create_workflow_graph(enable_post_render_vlm: bool = True) -> StateGraph:
    """create the langgraph workflow"""
    graph = StateGraph(PosterState)

    graph.add_node("parser", create_timing_wrapper(parser_node, "parser"))
    graph.add_node("reader_goal_planner", create_timing_wrapper(reader_goal_planner_node, "reader_goal_planner"))
    graph.add_node("curator", create_timing_wrapper(curator_node, "curator"))
    graph.add_node("goal_coverage_evaluator", create_timing_wrapper(goal_coverage_evaluator_node, "goal_coverage_evaluator"))
    graph.add_node("color_agent", create_timing_wrapper(color_agent_node, "color_agent"))
    graph.add_node("stylist_agent", create_timing_wrapper(stylist_agent_node, "stylist_agent"))
    graph.add_node("section_title_designer", create_timing_wrapper(section_title_designer_node, "section_title_designer"))
    graph.add_node("layout_optimizer", create_timing_wrapper(eval_aware_layout_node, "layout_optimizer"))
    graph.add_node("font_agent", create_timing_wrapper(font_agent_node, "font_agent"))
    graph.add_node("renderer", create_timing_wrapper(renderer_node, "renderer"))
    if enable_post_render_vlm:
        graph.add_node("post_render_vlm_critic", post_render_vlm_critic_node)

    graph.add_edge(START, "parser")
    graph.add_edge("parser", "reader_goal_planner")
    graph.add_edge("reader_goal_planner", "curator")
    graph.add_edge("curator", "goal_coverage_evaluator")
    graph.add_edge("goal_coverage_evaluator", "color_agent")
    graph.add_edge("color_agent", "stylist_agent")
    graph.add_edge("stylist_agent", "section_title_designer")
    graph.add_edge("section_title_designer", "layout_optimizer")
    graph.add_edge("layout_optimizer", "font_agent")
    graph.add_edge("font_agent", "renderer")
    if enable_post_render_vlm:
        graph.add_edge("renderer", "post_render_vlm_critic")
        graph.add_edge("post_render_vlm_critic", END)
    else:
        graph.add_edge("renderer", END)

    return graph


def save_timing_log(state: PosterState):
    """Save timing and cost metrics to log file"""
    output_dir = Path(state["output_dir"])
    log_path = output_dir / "timing_cost_log.json"

    metrics = state["timing_metrics"]
    total_time = metrics.get_total_time()

    api_calls_by_agent = {}
    total_input_tokens = 0
    total_output_tokens = 0

    for call in metrics.api_calls:
        if call.agent not in api_calls_by_agent:
            api_calls_by_agent[call.agent] = {
                "count": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "calls": []
            }
        api_calls_by_agent[call.agent]["count"] += 1
        api_calls_by_agent[call.agent]["input_tokens"] += call.input_tokens
        api_calls_by_agent[call.agent]["output_tokens"] += call.output_tokens
        api_calls_by_agent[call.agent]["calls"].append({
            "type": call.call_type,
            "input_tokens": call.input_tokens,
            "output_tokens": call.output_tokens,
            "timestamp": call.timestamp
        })
        total_input_tokens += call.input_tokens
        total_output_tokens += call.output_tokens

    log_data = {
        "overall": {
            "total_runtime_seconds": total_time,
            "total_runtime_minutes": round(total_time / 60, 2),
            "total_api_calls": metrics.get_api_call_count(),
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
            "total_tokens": total_input_tokens + total_output_tokens
        },
        "component_timing": {
            "parser": {
                "time_seconds": round(metrics.parser_time, 2),
                "percentage": metrics.get_component_percentage(metrics.parser_time)
            },
            "reader_goal_planner": {
                "time_seconds": round(metrics.reader_goal_planner_time, 2),
                "percentage": metrics.get_component_percentage(metrics.reader_goal_planner_time)
            },
            "curator": {
                "time_seconds": round(metrics.curator_time, 2),
                "percentage": metrics.get_component_percentage(metrics.curator_time)
            },
            "goal_coverage_evaluator": {
                "time_seconds": round(metrics.goal_coverage_evaluator_time, 2),
                "percentage": metrics.get_component_percentage(metrics.goal_coverage_evaluator_time)
            },
            "layout_optimizer": {
                "time_seconds": round(metrics.layout_optimizer_time, 2),
                "percentage": metrics.get_component_percentage(metrics.layout_optimizer_time)
            },
            "color_agent": {
                "time_seconds": round(metrics.color_agent_time, 2),
                "percentage": metrics.get_component_percentage(metrics.color_agent_time)
            },
            "stylist_agent": {
                "time_seconds": round(metrics.stylist_agent_time, 2),
                "percentage": metrics.get_component_percentage(metrics.stylist_agent_time)
            },
            "font_agent": {
                "time_seconds": round(metrics.font_agent_time, 2),
                "percentage": metrics.get_component_percentage(metrics.font_agent_time)
            },
            "title_designer": {
                "time_seconds": round(metrics.title_designer_time, 2),
                "percentage": metrics.get_component_percentage(metrics.title_designer_time)
            },
            "renderer": {
                "time_seconds": round(metrics.renderer_time, 2),
                "percentage": metrics.get_component_percentage(metrics.renderer_time)
            }
        },
        "api_calls_by_agent": api_calls_by_agent,
        "model_info": {
            "text_model": f"{state['text_model'].provider}/{state['text_model'].model_name}",
            "vision_model": f"{state['vision_model'].provider}/{state['vision_model'].model_name}"
        }
    }

    with open(log_path, 'w', encoding='utf-8') as f:
        json.dump(log_data, f, indent=2)

    log_agent_success("pipeline", f"Timing log saved to: {log_path}")
    return log_data


def save_method_meta(state: PosterState, args: argparse.Namespace, timing_log: Dict[str, Any]):
    """Save benchmark-facing metadata for this generation run."""
    output_dir = Path(state["output_dir"])
    pptx_path = output_dir / f"{state['poster_name']}.pptx"
    png_path = output_dir / f"{state['poster_name']}.png"
    content_dir = output_dir / "content"
    meta_path = output_dir / "method_meta.json"
    raw_coverage = state.get("raw_goal_coverage_report") or {}
    augmented_coverage = state.get("augmented_goal_coverage_report") or state.get("goal_coverage_report") or {}
    raw_score = raw_coverage.get("overall_score")
    augmented_score = augmented_coverage.get("overall_score")
    coverage_delta = None
    if raw_score is not None and augmented_score is not None:
        try:
            coverage_delta = round(float(augmented_score) - float(raw_score), 4)
        except (TypeError, ValueError):
            coverage_delta = None

    method_name = args.method_name
    if not method_name:
        method_name = "eval_aware"

    meta = {
        "method": method_name,
        "dataset": args.dataset_name,
        "paper_id": args.paper_id,
        "paper_path": str(Path(args.paper_path)),
        "poster_name": state["poster_name"],
        "output_dir": str(output_dir),
        "poster_png": str(png_path) if png_path.exists() else None,
        "poster_pptx": str(pptx_path) if pptx_path.exists() else None,
        "content_dir": str(content_dir) if content_dir.exists() else None,
        "poster_width": state["poster_width"],
        "poster_height": state["poster_height"],
        "use_eval_aware": True,
        "text_model": f"{state['text_model'].provider}/{state['text_model'].model_name}",
        "vision_model": f"{state['vision_model'].provider}/{state['vision_model'].model_name}",
        "runtime_seconds": timing_log.get("overall", {}).get("total_runtime_seconds"),
        "total_api_calls": timing_log.get("overall", {}).get("total_api_calls"),
        "total_tokens": timing_log.get("overall", {}).get("total_tokens"),
        "eval_aware_options": state.get("eval_aware_options") or {},
        "post_render_vlm_enabled": not args.disable_post_render_vlm,
        "reader_goals_enabled": bool(state.get("reader_goals")),
        "reader_goal_count": len((state.get("reader_goals") or {}).get("reader_goals", [])),
        "goal_conditioning_enabled": not args.disable_goal_conditioning,
        "reader_goals_oracle_path": (state.get("eval_aware_options") or {}).get("reader_goals_oracle_path"),
        "goal_coverage_score": (state.get("goal_coverage_report") or {}).get("overall_score"),
        "must_goal_coverage": (state.get("goal_coverage_report") or {}).get("must_goal_coverage"),
        "raw_goal_coverage_score": raw_score,
        "augmented_goal_coverage_score": augmented_score,
        "goal_coverage_delta": coverage_delta,
        "raw_missing_goals": raw_coverage.get("missing_goals"),
        "augmented_missing_goals": augmented_coverage.get("missing_goals"),
        "storyboard_self_critique_score": (state.get("storyboard_self_critique") or {}).get("overall_self_critique_score"),
        "storyboard_schema_score": (state.get("storyboard_self_critique") or {}).get("schema_score"),
        "storyboard_evidence_grounding_score": (state.get("storyboard_self_critique") or {}).get("evidence_grounding_score"),
        "storyboard_layout_feasibility_score": (state.get("storyboard_self_critique") or {}).get("layout_feasibility_score"),
    }

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    log_agent_success("pipeline", f"Method metadata saved to: {meta_path}")
    return meta


def main():
    parser = argparse.ArgumentParser(description="EvalAwarePosterGen: scientific poster generation")
    parser.add_argument("--paper_path", type=str, required=True, help="Path to the PDF paper")
    parser.add_argument("--text_model", type=str, default="gpt-4o-2024-08-06",
                       choices=["gpt-4o-2024-08-06", "gpt-4.1-2025-04-14", "gpt-4.1-mini-2025-04-14", "claude-sonnet-4-20250514", "claude-opus-4.5", "gemini-2.5-pro", "glm-4.6", "glm-4.5", "glm-4.5-air", "glm-4", "kimi-k2-turbo-preview", "MiniMax-M2", "qwen3-max"],
                       help="Text model for content processing")
    parser.add_argument("--vision_model", type=str, default="gpt-4o-2024-08-06",
                       choices=["gpt-4o-2024-08-06", "gpt-4.1-2025-04-14", "gpt-4.1-mini-2025-04-14", "claude-sonnet-4-20250514", "claude-opus-4.5", "gemini-2.5-pro", "glm-4.6v", "glm-4.5v", "glm-4v", "moonshot-v1-8k-vision-preview", "MiniMax-M2", "qwen3-vl-plus"],
                       help="Vision model for image analysis")
    parser.add_argument("--poster_width", type=float, default=54, help="Poster width in inches")
    parser.add_argument("--poster_height", type=float, default=36, help="Poster height in inches")
    parser.add_argument("--url", type=str, help="URL for QR code on poster") # TODO
    parser.add_argument("--logo", type=str, default="./data/Robustness_Reprogramming_for_Representation_Learning/logo.png", help="Path to conference/journal logo")
    parser.add_argument("--aff_logo", type=str, default="./data/Robustness_Reprogramming_for_Representation_Learning/aff.png", help="Path to affiliation logo")
    parser.add_argument("--output_dir", type=str, default=None, help="Explicit output directory for this run")
    parser.add_argument("--output_suffix", type=str, default="", help="Suffix appended to default output/<paper_name>")
    parser.add_argument("--method_name", type=str, default=None, help="Benchmark method name written to method_meta.json")
    parser.add_argument("--dataset_name", type=str, default=None, help="Benchmark dataset name written to method_meta.json")
    parser.add_argument("--paper_id", type=str, default=None, help="Benchmark paper id written to method_meta.json")
    parser.add_argument("--disable_metric_optimizer", action="store_true", help="Skip metric-guided optimizer inside eval-aware layout")
    parser.add_argument("--disable_repair", action="store_true", help="Skip reader-critic repair inside eval-aware layout")
    parser.add_argument("--use_old_repair", action="store_true", help="Use legacy direct repair instead of layout-safe repair compiler")
    parser.add_argument("--disable_llm_reader_critic", action="store_true", help="Use deterministic reader critic only")
    parser.add_argument("--disable_reader_critic", action="store_true", help="Skip reader critic entirely")
    parser.add_argument(
        "--reader_critic_passes",
        type=str,
        default=None,
        help="Comma-separated active reader critic passes, e.g. skim_5s,understand_30s,deep_read",
    )
    parser.add_argument("--disable_reader_personas", action="store_true", help="Use single generic reviewer instead of multi-persona reader critic")
    parser.add_argument("--disable_qa_grounding", action="store_true", help="Skip PaperQuiz QA grounding in the reader critic")
    parser.add_argument("--qa_path", type=str, default=None, help="Path to a PaperQuiz qa.json to ground the reader critic")
    parser.add_argument("--disable_stylist", action="store_true", help="Skip LLM stylist; use config typography defaults")
    parser.add_argument("--disable_post_render_vlm", action="store_true", help="Skip generation-time post-render VLM critic; use offline run_vlm_eval instead")
    parser.add_argument("--reader_goals_oracle_path", type=str, default=None, help="Use an existing reader_goals.json as the coverage oracle and skip the planner LLM call")
    parser.add_argument("--reader_goals_oracle_template", type=str, default=None, help="Template for per-paper reader_goals.json; supports {paper_id}")
    parser.add_argument("--disable_reader_goal_planner", action="store_true", help="Skip global reader-goal planning for ablation")
    parser.add_argument("--disable_reader_state_agent", action="store_true", help="Skip section-level reader-state enrichment for ablation")
    parser.add_argument("--disable_goal_conditioning", action="store_true", help="Do not pass reader goals to Curator; coverage still uses reader_goals as oracle")
    
    args = parser.parse_args()
    
    # poster dimensions: fix width to 54", adjust height by ratio
    input_ratio = args.poster_width / args.poster_height
    # check poster ratio: lower bound 1.4 (ISO A paper size), upper bound 2 (human vision limit)
    if input_ratio > 2 or input_ratio < 1.4:
        print(f"[error] Poster ratio is out of range: {input_ratio}. Please use a ratio between 1.4 and 2.")
        return 1
    
    final_width = 54.0
    final_height = final_width / input_ratio
    
    # check .env file
    if env_path.exists():
        print(f"[ok] .env file found at: {env_path}")
    else:
        print(f"[error] .env file NOT found")
    
    # check api keys
    required_keys = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "google": "GOOGLE_API_KEY", "zhipu": "ZHIPU_API_KEY", "moonshot": "MOONSHOT_API_KEY", "Minimax": "MINIMAX_API_KEY", "Alibaba": "ALIBABA_API_KEY"}
    model_providers = {"claude-sonnet-4-20250514": "anthropic", "claude-opus-4.5": "anthropic", "claude-opus-4-5-20251101": "anthropic", "gemini": "google", "gemini-2.5-pro": "google",
                      "gpt-4o-2024-08-06": "openai", "gpt-4.1-2025-04-14": "openai", "gpt-4.1-mini-2025-04-14": "openai",
                      "glm-4.6": "zhipu", "glm-4.6v": "zhipu", "glm-4.5": "zhipu", "glm-4.5-air": "zhipu", "glm-4.5v": "zhipu", "glm-4": "zhipu", "glm-4v": "zhipu",
                      "kimi-k2-turbo-preview": "moonshot", "moonshot-v1-8k-vision-preview": "moonshot",
                      "qwen3-max": "Alibaba", "qwen3-vl-plus": "Alibaba",
                      "MiniMax-M2":"Minimax",}
    
    needed_keys = set()
    if args.text_model in model_providers:
        needed_keys.add(required_keys[model_providers[args.text_model]])
    if args.vision_model in model_providers:
        needed_keys.add(required_keys[model_providers[args.vision_model]])
    
    missing = [k for k in needed_keys if not os.getenv(k)]
    if missing:
        print(f"[error] Missing API keys: {missing}")
        return 1
    
    # get pdf path
    pdf_path = args.paper_path
    if not pdf_path or not Path(pdf_path).exists():
        print("[error] PDF not found")
        return 1
    
    print(f"EvalAwarePosterGen Pipeline")
    print(f"PDF: {pdf_path}")
    print(f"Models: {args.text_model}/{args.vision_model}")
    print(f"Size: {final_width}\" x {final_height:.2f}\"")
    print("Eval-aware optimizer: enabled")
    print(f"Conference Logo: {args.logo}")
    print(f"Affiliation Logo: {args.aff_logo}")
    
    try:
        state = create_state(
            pdf_path, args.text_model, args.vision_model,
            final_width, final_height,
            args.url, args.logo, args.aff_logo,
            output_dir=args.output_dir,
            output_suffix=args.output_suffix,
        )
        reader_goals_oracle_path = args.reader_goals_oracle_path
        if args.reader_goals_oracle_template:
            oracle_paper_id = args.paper_id or Path(pdf_path).stem
            reader_goals_oracle_path = args.reader_goals_oracle_template.format(paper_id=oracle_paper_id)

        if reader_goals_oracle_path and not args.disable_reader_goal_planner:
            oracle_path = Path(reader_goals_oracle_path)
            if not oracle_path.exists():
                log_agent_error("pipeline", f"Reader goals oracle not found: {oracle_path}")
                return 1
            with open(oracle_path, "r", encoding="utf-8") as f:
                state["reader_goals"] = json.load(f)
            log_agent_info("pipeline", f"Loaded reader goals oracle: {oracle_path}")

        if args.disable_goal_conditioning:
            state["curator_reader_goals"] = {}
            log_agent_info("pipeline", "Goal conditioning disabled: Curator will not see reader_goals")

        state["eval_aware_options"] = {
            "disable_reader_goal_planner": args.disable_reader_goal_planner,
            "disable_reader_state_agent": args.disable_reader_state_agent,
            "disable_metric_optimizer": args.disable_metric_optimizer,
            "disable_repair": args.disable_repair,
            "use_old_repair": args.use_old_repair,
            "disable_llm_reader_critic": args.disable_llm_reader_critic,
            "disable_reader_critic": args.disable_reader_critic,
            "reader_critic_passes": [
                part.strip()
                for part in args.reader_critic_passes.split(",")
                if part.strip()
            ] if args.reader_critic_passes else None,
            "disable_reader_personas": args.disable_reader_personas,
            "disable_qa_grounding": args.disable_qa_grounding,
            "disable_stylist": args.disable_stylist,
            "disable_goal_conditioning": args.disable_goal_conditioning,
            "reader_goals_oracle_path": str(Path(reader_goals_oracle_path)) if reader_goals_oracle_path else None,
            "reader_goals_oracle_template": args.reader_goals_oracle_template,
        }

        if args.qa_path:
            qa_file = Path(args.qa_path)
            if qa_file.exists():
                with open(qa_file, "r", encoding="utf-8") as f:
                    state["qa_items"] = json.load(f)
                log_agent_info("pipeline", f"Loaded PaperQuiz QA from: {qa_file}")
            else:
                log_agent_error("pipeline", f"--qa_path not found, will generate QA on the fly: {qa_file}")

        state["timing_metrics"].pipeline_start = time.time()

        log_agent_info("pipeline", "creating workflow graph")
        graph = create_workflow_graph(
            enable_post_render_vlm=not args.disable_post_render_vlm,
        )
        workflow = graph.compile()

        log_agent_info("pipeline", "executing workflow")
        final_state = workflow.invoke(state)

        final_state["timing_metrics"].pipeline_end = time.time()

        if final_state.get("errors"):
            log_agent_error("pipeline", f"Pipeline errors: {final_state['errors']}")
            return 1
        required_outputs = ["story_board", "design_layout", "color_scheme", "styled_layout"]
        missing = [out for out in required_outputs if not final_state.get(out)]
        if missing:
            log_agent_error("pipeline", f"Missing outputs: {missing}")
            return 1
        
        log_agent_success("pipeline", "Pipeline completed successfully")

        # full pipeline summary
        log_agent_success("pipeline", "Full pipeline complete")

        timing_log = save_timing_log(final_state)
        save_method_meta(final_state, args, timing_log)
        total_time = timing_log["overall"]["total_runtime_seconds"]
        total_calls = timing_log["overall"]["total_api_calls"]

        log_agent_info("pipeline", f"Total runtime: {total_time}s ({total_time/60:.2f} minutes)")
        log_agent_info("pipeline", f"Total API calls: {total_calls}")
        log_agent_info("pipeline", f"Total tokens: {final_state['tokens'].input_text} ->{final_state['tokens'].output_text}")

        output_path = Path(final_state["output_dir"]) / f"{final_state['poster_name']}.pptx"
        log_agent_info("pipeline", f"Final poster saved to: {output_path}")

        return 0
        
    except Exception as e:
        log_agent_error("pipeline", f"Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
