"""LangGraph wiring, guarded(), routers and publish (SPEC §6).

    final = run_pipeline(PipelineState(...), deps, cancel=CancelToken(), runs_dir="runs")

All state changes happen inside nodes; routers are pure functions of state (§6.3).
`guarded()` wraps every agent node and can halt it before any LLM call (§6.4). Halted
runs, and runs whose agent failed (§6.6), are routed to `publish`.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import threading
import time
from pathlib import Path
from statistics import fmean
from typing import Any, Callable

from langgraph.graph import END, START, StateGraph

from pipeline.agents.base import AgentDeps, AgentError, BaseAgent
from pipeline.agents.editor import Editor
from pipeline.agents.fact_checker import FactChecker
from pipeline.agents.researcher import Researcher
from pipeline.agents.writer import Writer
from pipeline.events import Emitter, EventSink, JsonlSink, ListSink
from pipeline.state import Draft, PipelineState, best_draft
from pipeline.telemetry import DEFAULT_METRICS_PATH, total_tokens

log = logging.getLogger(__name__)

AGENTS: dict[str, type[BaseAgent]] = {
    "researcher": Researcher, "writer": Writer, "editor": Editor, "fact_checker": FactChecker,
}


class CancelToken:
    """Thread-safe cancel flag, set by the API; read by guarded() before every agent node."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()


def max_steps(state: PipelineState, deps: AgentDeps) -> int:
    """Agent-step cap (§6.5): 2 * max_revisions + 6 unless config pins a number."""
    return deps.config.step_cap(state.max_revisions)


# --------------------------------------------------------------------------- routers (pure, §6.3)

def halted(s: PipelineState) -> str | None:
    return "publish" if s.halt else None


def after_researcher(s: PipelineState) -> str:
    return halted(s) or "writer"


def after_writer(s: PipelineState) -> str:
    return halted(s) or ("fact_checker" if s.drafts[-1].mode == "fact_fix" else "editor")


def after_editor(s: PipelineState) -> str:
    return halted(s) or ("writer" if s.writer_mode == "revision" else "fact_checker")


def after_fact_checker(s: PipelineState) -> str:
    return halted(s) or ("writer" if s.writer_mode == "fact_fix" else "publish")


# --------------------------------------------------------------------------- guard (§6.4, §6.6)

def estimate_next_call(state: PipelineState, agent: str, deps: AgentDeps) -> int:
    """Mean tokens of this agent's earlier (non-empty) calls in the run, else the config default."""
    prior = [c.prompt_tokens + c.completion_tokens for c in state.calls
             if c.agent == agent and c.prompt_tokens + c.completion_tokens > 0]
    return round(fmean(prior)) if prior else deps.config.token_estimates.get(agent, 5000)


def guard_reason(state: PipelineState, agent: str, deps: AgentDeps, cancel: CancelToken | None) -> str | None:
    if cancel is not None and cancel.cancelled:
        return "cancelled"
    if state.step_count >= max_steps(state, deps):
        return "step_limit"
    if total_tokens(state) + estimate_next_call(state, agent, deps) > state.token_budget:
        return "token_budget"
    return None


def guarded(agent: BaseAgent, deps: AgentDeps, cancel: CancelToken | None = None
            ) -> Callable[[PipelineState], dict[str, Any]]:
    name = agent.name

    def emit_guard(reason: str) -> None:
        if deps.emitter is not None:
            deps.emitter.emit("guard", {"reason": reason})

    def node(state: PipelineState) -> dict[str, Any]:
        reason = guard_reason(state, name, deps, cancel)
        if reason:
            log.info("guard halted %s: %s", name, reason)
            emit_guard(reason)
            return {"halt": reason}                      # no LLM call
        try:
            updates = agent(state)
        except AgentError as e:
            log.warning("agent error in %s: %s", name, e)
            reason = f"agent_error:{name}"
            emit_guard(reason)
            return {"calls": e.calls, "halt": reason, "step_count": state.step_count + 1}
        return {**updates, "step_count": state.step_count + 1}

    node.__name__ = f"guarded_{name}"
    return node


# --------------------------------------------------------------------------- publish (§6.2)

def published_draft(state: PipelineState) -> Draft | None:
    fixes = [d for d in state.drafts if d.mode == "fact_fix"]
    if fixes:
        return fixes[-1]
    return best_draft(state) or (state.drafts[-1] if state.drafts else None)


def warnings_appendix(state: PipelineState, draft: Draft) -> str:
    report = state.fact_checks[-1] if state.fact_checks else None
    lines = ["", "---", "", "## Fact-check warnings", ""]
    if report is None or report.draft_version != draft.version:
        why = f" (run stopped: {state.halt})" if state.halt else ""
        lines.append(f"_This version was not fact-checked{why}._")
    else:
        bad = [c for c in report.checks if c.status != "supported"]
        lines.append(f"Fact-check support rate: {report.support_rate:.0%}. "
                     "These claims could not be verified against the sources:")
        lines.append("")
        lines += [f"- **{c.status}**: {c.claim}" + (f" — {c.note}" if c.note else "") for c in bad]
        if not bad:
            lines.append("- (none)")
    return "\n".join(lines) + "\n"


def make_publish(deps: AgentDeps, runs_dir: Path, trace: ListSink | None):
    def publish(state: PipelineState) -> dict[str, Any]:
        draft = published_draft(state)
        report = state.fact_checks[-1] if state.fact_checks else None
        checked_ok = bool(draft and report and report.passed and report.draft_version == draft.version)

        if state.halt == "cancelled":
            status = "cancelled"
        elif draft is None:
            status = "failed"
        elif checked_ok and not state.halt:
            status = "published"
        else:
            status = "published_with_warnings"

        if state.halt:
            stop_reason = state.halt
        elif state.stop_reason:
            stop_reason = state.stop_reason
        elif report is not None:
            stop_reason = "fact_check_passed" if report.passed else "fact_check_failed"
        else:
            stop_reason = "no_draft"

        article = None
        if draft is not None and status in ("published", "published_with_warnings"):
            article = draft.markdown if status == "published" else draft.markdown.rstrip() + "\n" + warnings_appendix(state, draft)

        final = state.model_copy(update=dict(
            status=status, stop_reason=stop_reason,
            published_version=draft.version if article is not None else None))

        out = runs_dir / state.run_id
        out.mkdir(parents=True, exist_ok=True)
        if article is not None:
            (out / "article.md").write_text(article, encoding="utf-8")
        (out / "state.json").write_text(final.model_dump_json(indent=2), encoding="utf-8")

        if deps.emitter is not None:
            deps.emitter.emit("run_finished", {
                "status": status, "stop_reason": stop_reason, "article_markdown": article,
                "best_version": final.published_version, "total_tokens": total_tokens(state)})
        (out / "trace.json").write_text(json.dumps(build_trace(final, trace), indent=2, ensure_ascii=False),
                                        encoding="utf-8")
        return {"status": status, "stop_reason": stop_reason, "published_version": final.published_version}

    return publish


def build_trace(state: PipelineState, trace: ListSink | None) -> dict[str, Any]:
    nodes: list[dict[str, Any]] = []
    guards: list[dict[str, Any]] = []
    open_node: dict[str, Any] | None = None
    for e in (trace.events if trace else []):
        if e.event == "node_started":
            open_node = {**e.data, "started": e.ts}
            nodes.append(open_node)
        elif e.event == "node_finished" and open_node is not None:
            open_node.update(finished=e.ts, summary=e.data["summary"],
                             duration_ms=round((e.ts - open_node["started"]) * 1000, 1))
            open_node = None
        elif e.event == "guard":
            guards.append({"ts": e.ts, **e.data})
        elif e.event == "run_finished":
            nodes.append({"node": "publish", "started": e.ts, "summary": e.data["status"]})
    return {"run_id": state.run_id, "status": state.status, "stop_reason": state.stop_reason,
            "published_version": state.published_version, "step_count": state.step_count,
            "total_tokens": total_tokens(state), "nodes": nodes, "guards": guards,
            "calls": [c.model_dump() for c in state.calls]}


# --------------------------------------------------------------------------- build / run

def build_graph(deps: AgentDeps, cancel: CancelToken | None = None, *, runs_dir: str | Path = "runs",
                trace: ListSink | None = None):
    g = StateGraph(PipelineState)
    for name, cls in AGENTS.items():
        g.add_node(name, guarded(cls(deps), deps, cancel))
    g.add_node("publish", make_publish(deps, Path(runs_dir), trace))

    g.add_edge(START, "researcher")
    g.add_conditional_edges("researcher", after_researcher, ["writer", "publish"])
    g.add_conditional_edges("writer", after_writer, ["editor", "fact_checker", "publish"])
    g.add_conditional_edges("editor", after_editor, ["writer", "fact_checker", "publish"])
    g.add_conditional_edges("fact_checker", after_fact_checker, ["writer", "publish"])
    g.add_edge("publish", END)
    return g.compile()


def run_pipeline(
    state: PipelineState,
    deps: AgentDeps,
    *,
    cancel: CancelToken | None = None,
    runs_dir: str | Path = "runs",
    sinks: list[EventSink] | None = None,
    emitter: Emitter | None = None,
) -> PipelineState:
    """Run one request end to end. Writes runs/<run_id>/{article.md, state.json, trace.json, events.jsonl}."""
    runs_dir = Path(runs_dir)
    trace = ListSink()
    em = emitter or Emitter()
    em.sinks = [*em.sinks, *(sinks or []), JsonlSink(runs_dir / state.run_id / "events.jsonl"), trace]
    metrics = deps.metrics_path if deps.metrics_path is not None else runs_dir / DEFAULT_METRICS_PATH.name
    run_deps = dataclasses.replace(deps, emitter=em, metrics_path=metrics)

    graph = build_graph(run_deps, cancel, runs_dir=runs_dir, trace=trace)
    limit = max_steps(state, run_deps) + 5
    t0 = time.perf_counter()
    result = graph.invoke(state, {"recursion_limit": limit})
    final = PipelineState.model_validate(result)
    log.info("run %s finished in %.2fs: %s", state.run_id, time.perf_counter() - t0, final.status)
    return final
