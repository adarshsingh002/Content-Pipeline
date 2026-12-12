"""Single-prompt baselines (SPEC §11).

- Baseline A: one call, same model, same profile instructions (spec + type guidance) as the Writer.
- Baseline B (token-matched): one call that plans, drafts, self-reviews and then outputs the
  final post after `===FINAL===`. `max_tokens` is set so that prompt + completion ≈
  `target_tokens` (the pipeline's median total for the topic). The actual total and the
  actual/target ratio are recorded. If the output is cut off before the marker, the last
  "## DRAFT" section is used and `final_found = False`.

Both see no research. That is the point: they are what a single prompt gets.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Literal

from pipeline import Config, load_config
from pipeline.agents.base import load_prompt, render
from pipeline.agents.writer import render_spec
from pipeline.llm.client import LLM, estimate_tokens
from pipeline.post_types import get_profile
from pipeline.state import AgentCall, PipelineState, count_words
from pipeline.telemetry import Telemetry, total_cost, total_tokens

FINAL_MARKER = "===FINAL==="
MAX_OUTPUT_TOKENS = 32_000            # provider ceiling for one completion (llama-3.3-70b on Groq: 32,768)
MIN_OUTPUT_TOKENS = 1_024


@dataclass
class BaselineResult:
    system: Literal["baseline_a", "baseline_b"]
    topic: str
    title: str
    markdown: str
    word_count: int
    calls: list[AgentCall]
    total_tokens: int
    cost_usd: float
    latency_s: float
    target_tokens: int | None = None
    token_ratio: float | None = None          # actual total / target (B only)
    max_tokens: int | None = None
    final_found: bool = True
    raw: str = field(default="", repr=False)


def _title(md: str, fallback: str) -> str:
    m = re.search(r"^#\s+(.+)$", md, re.M)
    return m.group(1).strip() if m else fallback


def extract_final(text: str) -> tuple[str, bool]:
    if FINAL_MARKER in text:
        return text.split(FINAL_MARKER, 1)[1].strip(), True
    m = re.search(r"^##\s*DRAFT\s*$(.*?)(?=^##\s*REVIEW\s*$|\Z)", text, re.S | re.M)
    return (m.group(1).strip() if m else text.strip()), False


def run_baseline(
    llm: LLM,
    topic: str,
    *,
    post_type: str = "tutorial",
    audience: str | None = None,
    target_tokens: int | None = None,
    config: Config | None = None,
    metrics_path=None,
) -> BaselineResult:
    """Baseline A when `target_tokens` is None, else Baseline B matched to `target_tokens`."""
    cfg = config or load_config()
    profile = get_profile(post_type)
    audience = audience or profile.default_audience
    system_name = "baseline_b" if target_tokens else "baseline_a"
    blocks = load_prompt("baseline")
    values = dict(spec=render_spec(profile), type_guidance=profile.writer_guidance.strip(), topic=topic,
                  audience=audience, budget="", **profile.prompt_values("baseline"))

    max_tokens = None
    if target_tokens:
        draft_msgs = [render(blocks["system"], **values), render(blocks["token_matched"], **values)]
        prompt_est = estimate_tokens("\n".join(draft_msgs))
        max_tokens = max(MIN_OUTPUT_TOKENS, min(MAX_OUTPUT_TOKENS, target_tokens - prompt_est))
        values["budget"] = f"{max_tokens:,}"
    block = "token_matched" if target_tokens else "single"
    messages = [{"role": "system", "content": render(blocks["system"], **values)},
                {"role": "user", "content": render(blocks[block], **values)}]

    state = PipelineState(run_id=f"{system_name}", post_type=post_type, topic=topic, audience=audience)
    tel = Telemetry(state, config=cfg, metrics_path=metrics_path)
    t0 = time.perf_counter()
    res = tel.chat(llm, messages, agent=system_name, temperature=cfg.temperature.get("writer", 0.7),
                   max_tokens=max_tokens)
    latency = time.perf_counter() - t0

    text = res.text
    final_found = True
    if target_tokens:
        text, final_found = extract_final(text)
    markdown = text.strip() + "\n"
    tokens = total_tokens(state)
    return BaselineResult(
        system=system_name, topic=topic, title=_title(markdown, topic), markdown=markdown,
        word_count=count_words(markdown), calls=list(state.calls), total_tokens=tokens,
        cost_usd=total_cost(state), latency_s=latency, target_tokens=target_tokens,
        token_ratio=(tokens / target_tokens) if target_tokens else None, max_tokens=max_tokens,
        final_found=final_found, raw=res.text,
    )
