"""Shared PaperQuiz-style QA generation.

Single source of truth for the QA prompt so that eval-asset building
(`eval_data/make_assets.py`) and generation-time reader-critic grounding
(`generation/core/agents/reader_critic_agent.py`) stay in sync.
"""

from __future__ import annotations

from typing import Any, Dict


def build_qa_prompt(paper_text: str) -> str:
    """PaperQuiz-style question-generation prompt for a paper's text."""
    return f"""
Create PaperQuiz-style evaluation questions for this scientific paper.
Return strict JSON with:
{{
  "source": "generated_from_paper",
  "questions": [
    {{"id": "q1", "type": "understanding", "question": "...", "answer": "...", "evidence": "..."}},
    {{"id": "q2", "type": "detail", "question": "...", "answer": "...", "evidence": "..."}}
  ]
}}
Use 6-8 questions. Cover problem, method, evidence/results, and limitations.

Paper text:
{paper_text}
"""


def generate_qa(paper_text: str, model_name: str, agent_name: str = "eval_data_qa") -> Dict[str, Any]:
    """Generate QA using a throwaway state (for offline eval-asset building)."""
    from eval_aware_poster_gen.generation.core.state.poster_state import TimingMetrics, _get_model_config
    from eval_aware_poster_gen.utils.langgraph_utils import LangGraphAgent, extract_json

    state = {"timing_metrics": TimingMetrics()}
    agent = LangGraphAgent(
        "scientific poster evaluation asset builder",
        _get_model_config(model_name),
        state,
        agent_name,
    )
    response = agent.step(build_qa_prompt(paper_text))
    data = extract_json(response.content)
    data["model"] = model_name
    data["input_tokens"] = response.input_tokens
    data["output_tokens"] = response.output_tokens
    return data


def generate_qa_with_state(paper_text: str, state: Any, agent_name: str = "reader_critic_qa") -> Dict[str, Any]:
    """Generate QA inside the generation pipeline, using the live PosterState.

    Uses the run's configured text model and records token usage on the shared
    ``state["tokens"]`` accountant.
    """
    from eval_aware_poster_gen.utils.langgraph_utils import LangGraphAgent, extract_json

    agent = LangGraphAgent(
        "scientific poster PaperQuiz question generator",
        state["text_model"],
        state,
        agent_name,
    )
    response = agent.step(build_qa_prompt(paper_text))
    state["tokens"].add_text(response.input_tokens, response.output_tokens)
    return extract_json(response.content)
