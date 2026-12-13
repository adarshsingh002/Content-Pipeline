"""Per-call telemetry (SPEC §9, §6.6).

`Telemetry.chat()` wraps every LLM call. Each attempt, retries included, is timed,
priced and recorded three ways:
  1. appended to `state.calls` as an `AgentCall` (attempt = 1, 2, ...),
  2. written as one line to `runs/metrics.jsonl` under a file lock (eval runs in parallel),
  3. emitted as a `call` event.

Transport errors (`LLMTransportError`) are retried `transport_retries` times with
exponential backoff (1 s, 2 s; never more than 5 s). When the primary model keeps failing
and `config.fallback_model` is set, the same retries are then made on that model. JSON-parse retries are the agent's job (step 4). It calls
`chat()` again with `attempt=previous.call.attempt + 1` so numbering continues.

Token counts come from the provider. When it reports none, they are estimated with
tiktoken (chars/4 if tiktoken is unavailable) and the metrics line carries
`"estimated": true`. `AgentCall` (§5) has no `estimated` field, so the flag lives
in metrics.jsonl only.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from filelock import FileLock

from pipeline import Config, load_config
from pipeline.events import Emitter
from pipeline.llm.client import LLM, LLMTransportError, Message, Usage, estimate_tokens
from pipeline.state import AgentCall, PipelineState

DEFAULT_METRICS_PATH = Path("runs") / "metrics.jsonl"
TRANSPORT_RETRIES = 2                               # §6.6: backoff 1 s, 2 s
MAX_RETRY_AFTER_S = 5.0                             # no wait between attempts is ever longer than this


@dataclass
class TrackedResponse:
    text: str
    usage: Usage
    call: AgentCall                # the successful attempt's record


# --------------------------------------------------------------------------- maths

def cost_usd(model: str, prompt_tokens: int, completion_tokens: int, config: Config) -> float:
    """USD cost from `config.prices_per_million`. Models without a price cost 0.0."""
    price = config.prices_per_million.get(model)
    if price is None:
        return 0.0
    return (prompt_tokens * price.in_ + completion_tokens * price.out) / 1_000_000


def total_tokens(state: PipelineState) -> int:
    return sum(c.prompt_tokens + c.completion_tokens for c in state.calls)


def total_cost(state: PipelineState) -> float:
    return sum(c.cost_usd for c in state.calls)


def summarize(state: PipelineState) -> dict[str, Any]:
    """Per-agent and total calls / tokens / latency / cost (CLI table, API totals)."""
    agents: dict[str, dict[str, float]] = defaultdict(
        lambda: {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "latency_ms": 0.0, "cost_usd": 0.0})
    for c in state.calls:
        a = agents[c.agent]
        a["calls"] += 1
        a["prompt_tokens"] += c.prompt_tokens
        a["completion_tokens"] += c.completion_tokens
        a["latency_ms"] += c.latency_ms
        a["cost_usd"] += c.cost_usd
    totals = {k: sum(a[k] for a in agents.values())
              for k in ("calls", "prompt_tokens", "completion_tokens", "latency_ms", "cost_usd")}
    totals["total_tokens"] = totals["prompt_tokens"] + totals["completion_tokens"]
    return {"agents": dict(agents), "totals": totals,
            "revisions": state.revision_round, "stop_reason": state.stop_reason}


# --------------------------------------------------------------------------- metrics file

def write_metrics(path: str | Path, record: dict[str, Any]) -> None:
    """Append one JSON line to `path` while holding `<path>.lock` (safe across processes)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with FileLock(str(path) + ".lock", timeout=30):
        with path.open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()


# --------------------------------------------------------------------------- wrapper

class Telemetry:
    def __init__(
        self,
        state: PipelineState,
        *,
        config: Config | None = None,
        metrics_path: str | Path | None = DEFAULT_METRICS_PATH,   # None = don't write
        emitter: Emitter | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.state = state
        self.config = config or load_config()
        self.metrics_path = Path(metrics_path) if metrics_path is not None else None
        self.emitter = emitter
        self._sleep = sleep
        self._clock = clock

    def chat(
        self,
        llm: LLM,
        messages: list[Message],
        *,
        agent: str,
        round: int = 0,
        step: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
        json_mode: bool = False,
        attempt: int = 1,
        transport_retries: int = TRANSPORT_RETRIES,
        max_tokens: int | None = None,
    ) -> TrackedResponse:
        model = model or llm.model
        if temperature is None:
            temperature = self.config.temperature.get(agent, 0.7)

        models = [model]
        fb = self.config.fallback_model
        # Only for the configured provider's default model: an explicit model or another provider is left alone.
        if (fb and fb != model and model == self.config.model
                and getattr(llm, "provider", self.config.provider) == self.config.provider):
            models.append(fb)

        for mi, model in enumerate(models):
            for retry in range(transport_retries + 1):
                start = self._clock()
                try:
                    extra = {"max_tokens": max_tokens} if max_tokens else {}
                    text, usage = llm.chat(messages, model=model, temperature=temperature,
                                           json_mode=json_mode, agent=agent, step=step, **extra)
                except LLMTransportError as e:
                    latency = (self._clock() - start) * 1000
                    self._record(agent, round, step, model, attempt, latency, None, error=str(e))
                    attempt += 1
                    if retry == transport_retries:
                        if mi == len(models) - 1:
                            raise
                        break                                 # primary exhausted: switch to the fallback, no wait
                    wait = 2.0 ** retry                       # 1 s, 2 s, ...
                    if e.retry_after:                         # 429: the provider says how long
                        wait = max(wait, e.retry_after)
                    self._sleep(min(wait, MAX_RETRY_AFTER_S))
                    continue
                except Exception as e:  # non-retryable: record the attempt, then let the agent decide
                    latency = (self._clock() - start) * 1000
                    self._record(agent, round, step, model, attempt, latency, None, error=f"{type(e).__name__}: {e}")
                    raise
                latency = (self._clock() - start) * 1000
                if usage is None:
                    prompt = "\n".join(m.get("content", "") for m in messages)
                    usage = Usage(prompt_tokens=estimate_tokens(prompt),
                                  completion_tokens=estimate_tokens(text), estimated=True)
                call = self._record(agent, round, step, model, attempt, latency, usage)
                return TrackedResponse(text=text, usage=usage, call=call)
        raise AssertionError("unreachable")  # pragma: no cover

    # ------------------------------------------------------------------ internals

    def _record(self, agent: str, round: int, step: str | None, model: str, attempt: int,
                latency_ms: float, usage: Usage | None, error: str | None = None) -> AgentCall:
        pt = usage.prompt_tokens if usage else 0       # failed attempts: provider reported nothing
        ct = usage.completion_tokens if usage else 0
        call = AgentCall(
            agent=agent, round=round, prompt_tokens=max(0, pt), completion_tokens=max(0, ct),
            latency_ms=max(0.0, latency_ms), cost_usd=cost_usd(model, max(0, pt), max(0, ct), self.config),
            model=model, attempt=attempt,
        )
        self.state.calls.append(call)
        if self.metrics_path is not None:
            write_metrics(self.metrics_path, {
                "ts": time.time(), "run_id": self.state.run_id, "post_type": self.state.post_type,
                **call.model_dump(), "step": step,
                "estimated": bool(usage and usage.estimated), "error": error,
            })
        if self.emitter is not None:
            self.emitter.emit("call", call)
        return call
