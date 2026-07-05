"""Optional VLM critique after the poster preview has been rendered."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any, Dict

from jinja2 import Template

from eval_aware_poster_gen.generation.core.agents.vlm_score_utils import sanitize_vlm_report
from eval_aware_poster_gen.generation.core.config.poster_config import load_config
from eval_aware_poster_gen.generation.core.state.poster_state import PosterState
from eval_aware_poster_gen.utils.langgraph_utils import LangGraphAgent, extract_json, load_prompt
from eval_aware_poster_gen.utils.logging_utils import log_agent_info, log_agent_success, log_agent_warning


class PostRenderVLMCritic:
    """Runs a final image-based critic when a PNG preview is available."""

    def __init__(self):
        self.name = "post_render_vlm_critic"
        self.config = load_config()
        self.prompt = load_prompt("config/prompts/post_render_vlm_critic.txt")

    def __call__(self, state: PosterState) -> PosterState:
        if not self.config.get("eval_aware", {}).get("post_render_vlm", {}).get("enabled", True):
            return state

        png_path = self._find_preview_png(state)
        if not png_path:
            log_agent_warning(self.name, "PNG preview not found; skipping VLM critique")
            state["post_render_vlm_report"] = {
                "status": "skipped",
                "reason": "PNG preview not found. Install LibreOffice or provide a rendered image for final VLM judging.",
            }
            self._save_report(state)
            return state

        log_agent_info(self.name, f"running VLM critique on {png_path.name}")
        try:
            report = self._run_vlm(state, png_path)
            state["post_render_vlm_report"] = report
            state["current_agent"] = self.name
            self._save_report(state)
            log_agent_success(self.name, "post-render VLM critique complete")
        except Exception as exc:
            log_agent_warning(self.name, f"VLM critique failed: {exc}")
            state["post_render_vlm_report"] = {
                "status": "failed",
                "reason": str(exc),
            }
            self._save_report(state)
        return state

    def _run_vlm(self, state: PosterState, png_path: Path) -> Dict[str, Any]:
        prompt = Template(self.prompt).render(
            metric_scores=json.dumps(state.get("metric_scores") or {}, indent=2),
            reader_critic_report=json.dumps(state.get("reader_critic_report") or {}, indent=2),
        )
        image_data = base64.b64encode(png_path.read_bytes()).decode()
        messages = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_data}"}},
        ]
        agent = LangGraphAgent("final visual judge for scientific poster images", state["vision_model"], state, self.name)
        response = agent.step(json.dumps(messages))
        state["tokens"].add_vision(response.input_tokens, response.output_tokens)
        report = extract_json(response.content)
        report["status"] = "complete"
        report["image_path"] = str(png_path)
        report = sanitize_vlm_report(report)
        return report

    def _find_preview_png(self, state: PosterState) -> Path:
        output_dir = Path(state["output_dir"])
        expected = output_dir / f"{state['poster_name']}.png"
        if expected.exists():
            return expected
        candidates = sorted(output_dir.glob("*.png"))
        return candidates[0] if candidates else None

    def _save_report(self, state: PosterState):
        output_dir = Path(state["output_dir"]) / "content"
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "post_render_vlm_report.json", "w", encoding="utf-8") as f:
            json.dump(state.get("post_render_vlm_report", {}), f, indent=2)


def post_render_vlm_critic_node(state: PosterState) -> Dict[str, Any]:
    result = PostRenderVLMCritic()(state)
    return {
        **state,
        "post_render_vlm_report": result.get("post_render_vlm_report"),
        "tokens": result.get("tokens"),
        "current_agent": result.get("current_agent"),
        "errors": result.get("errors", []),
    }


