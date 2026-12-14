"""Event models and sinks (SPEC §10.3).

Every event is an `Event` envelope `{id, event, ts, data}`; `data` is validated against
the model registered for its name in `EVENT_MODELS`. The SSE stream sends
`id:` = `Event.id`, `event:` = `Event.event` and `data:` = JSON of `Event.data`.

    emitter = Emitter([ConsoleSink(), ListSink(), JsonlSink(path)])
    emitter.emit("guard", GuardEvent(reason="token_budget"))   # or a plain dict
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Literal, Protocol, TextIO

from pydantic import BaseModel, ConfigDict

from pipeline.state import (
    AgentCall, Draft, EditorReview, FactCheckReport, ResearchNotes,
)

NodeName = Literal["researcher", "writer", "editor", "fact_checker", "publish"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- payloads

class NodeStartedEvent(_Strict):
    node: NodeName
    step: int
    round: int | None = None                                        # optional (§10.3 "round?")
    mode: Literal["initial", "revision", "fact_fix"] | None = None  # writer only


class NodeFinishedEvent(_Strict):
    node: NodeName
    step: int
    summary: str


class PublicSource(_Strict):
    """`Source` without `content` (content is for the Fact-Checker only)."""
    id: str
    title: str
    url: str | None
    snippet: str
    quality_score: int | None = None
    quality_tier: str | None = None
    quality_breakdown: dict[str, int] | None = None


class ResearchEvent(_Strict):
    queries: list[str]
    key_points: list[str]
    subtopics: list[str]
    examples: list[str]
    complexity_facts: list[str]
    pitfalls: list[str]
    sources: list[PublicSource]

    @classmethod
    def from_notes(cls, notes: ResearchNotes) -> ResearchEvent:
        data = notes.model_dump(exclude={"sources": {"__all__": {"content"}}})
        return cls.model_validate(data)


class DraftEvent(Draft):
    model_config = ConfigDict(extra="forbid")
    revision_round: int

    @classmethod
    def from_draft(cls, draft: Draft, revision_round: int) -> DraftEvent:
        return cls(**draft.model_dump(), revision_round=revision_round)


class ReviewEvent(EditorReview):
    model_config = ConfigDict(extra="forbid")


class FactCheckEvent(FactCheckReport):
    model_config = ConfigDict(extra="forbid")


class CallEvent(AgentCall):
    model_config = ConfigDict(extra="forbid")


class GuardEvent(_Strict):
    reason: str


class RunFinishedEvent(_Strict):
    status: Literal["published", "published_with_warnings", "failed", "cancelled"]
    stop_reason: str | None
    article_markdown: str | None
    best_version: int | None          # = published_version
    total_tokens: int


class ErrorEvent(_Strict):
    message: str
    node: NodeName | None = None


class ResearchActivityEvent(_Strict):
    kind: str
    queries: list[str] = []
    query: str | None = None
    provider: str | None = None
    url: str | None = None
    domain: str | None = None
    title: str | None = None
    status: str | None = None
    count: int | None = None
    http_status: int | None = None
    detail: str | None = None


EVENT_MODELS: dict[str, type[BaseModel]] = {
    "node_started": NodeStartedEvent,
    "node_finished": NodeFinishedEvent,
    "research": ResearchEvent,
    "research_activity": ResearchActivityEvent,
    "draft": DraftEvent,
    "review": ReviewEvent,
    "fact_check": FactCheckEvent,
    "call": CallEvent,
    "guard": GuardEvent,
    "run_finished": RunFinishedEvent,
    "error": ErrorEvent,
}
# Optional fields dropped from the wire when None (the "?" fields in §10.3).
_OMIT_IF_NONE = {"node_started": {"round", "mode"}, "error": {"node"}}


class Event(BaseModel):
    id: int
    event: str
    ts: float
    data: dict[str, Any]

    @classmethod
    def build(cls, id: int, event: str, data: BaseModel | dict[str, Any], ts: float | None = None) -> Event:
        return cls(id=id, event=event, ts=time.time() if ts is None else ts, data=validate_payload(event, data))

    def payload(self) -> BaseModel:
        return EVENT_MODELS[self.event].model_validate(self.data)


def validate_payload(event: str, data: BaseModel | dict[str, Any]) -> dict[str, Any]:
    """Validate `data` against the model for `event` and return its wire-form dict."""
    if event not in EVENT_MODELS:
        raise ValueError(f"unknown event {event!r}; expected one of {list(EVENT_MODELS)}")
    model = EVENT_MODELS[event]
    raw = data.model_dump() if isinstance(data, BaseModel) else data
    out = model.model_validate(raw).model_dump(mode="json")
    for key in _OMIT_IF_NONE.get(event, ()):
        if out.get(key) is None:
            out.pop(key, None)
    return out


# --------------------------------------------------------------------------- sinks

class EventSink(Protocol):
    def handle(self, event: Event) -> None: ...


class ListSink:
    """Keeps every event in memory (API replay, tests). `on_event` is called after append."""

    def __init__(self, on_event: Callable[[Event], None] | None = None) -> None:
        self.events: list[Event] = []
        self._on_event = on_event

    def handle(self, event: Event) -> None:
        self.events.append(event)
        if self._on_event:
            self._on_event(event)

    def names(self) -> list[str]:
        return [e.event for e in self.events]


class JsonlSink:
    """Appends one JSON line per event (runs/<run_id>/events.jsonl)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def handle(self, event: Event) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(event.model_dump_json() + "\n")


class ConsoleSink:
    """One human-readable line per event, for the CLI."""

    def __init__(self, stream: TextIO | None = None, *, show_calls: bool = True) -> None:
        self.stream = stream
        self.show_calls = show_calls

    def handle(self, event: Event) -> None:
        line = format_event(event, show_calls=self.show_calls)
        if line:
            print(line, file=self.stream or sys.stdout, flush=True)


def format_event(event: Event, *, show_calls: bool = True) -> str | None:
    d, e = event.data, event.event
    if e == "node_started":
        extra = "".join(f" {k}={d[k]}" for k in ("round", "mode") if k in d)
        return f"▶ [{d['step']:>2}] {d['node']}{extra}"
    if e == "node_finished":
        return f"✓ [{d['step']:>2}] {d['node']}: {d['summary']}"
    if e == "research":
        return f"  research: {len(d['queries'])} queries, {len(d['sources'])} sources, {len(d['key_points'])} key points"
    if e == "draft":
        return f"  draft v{d['version']} ({d['mode']}): {d['word_count']} words"
    if e == "review":
        override = f" (LLM said {d['llm_verdict']})" if d["llm_verdict"] != d["verdict"] else ""
        return f"  review r{d['round']} v{d['draft_version']}: {d['overall']:.2f} → {d['verdict']}{override}, {len(d['issues'])} issues"
    if e == "fact_check":
        return f"  fact-check v{d['draft_version']}: {d['support_rate']:.0%} supported → {'pass' if d['passed'] else 'fail'}"
    if e == "call":
        if not show_calls:
            return None
        return (f"  · {d['agent']} #{d['attempt']}: {d['prompt_tokens']}+{d['completion_tokens']} tok, "
                f"{d['latency_ms']:.0f} ms, ${d['cost_usd']:.5f}")
    if e == "guard":
        return f"! guard: {d['reason']}"
    if e == "run_finished":
        return f"■ {d['status']}{' · ' + d['stop_reason'] if d['stop_reason'] else ''} · {d['total_tokens']} tokens"
    if e == "error":
        return f"✗ error{' in ' + d['node'] if d.get('node') else ''}: {d['message']}"
    return None


class Emitter:
    """Validates events, assigns increasing ids, and fans them out to sinks. Thread-safe."""

    def __init__(self, sinks: list[EventSink] | None = None, *, start_id: int = 1) -> None:
        self.sinks: list[EventSink] = list(sinks or [])
        self._next_id = start_id
        self._lock = threading.Lock()

    def emit(self, event: str, data: BaseModel | dict[str, Any]) -> Event:
        with self._lock:
            ev = Event.build(self._next_id, event, data)
            self._next_id += 1
            for sink in self.sinks:
                sink.handle(ev)
        return ev


def read_jsonl(path: str | Path) -> list[Event]:
    return [Event.model_validate_json(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


__all__ = [*(m.__name__ for m in EVENT_MODELS.values()), "PublicSource", "Event", "EVENT_MODELS",
           "EventSink", "ListSink", "JsonlSink", "ConsoleSink", "Emitter", "format_event",
           "validate_payload", "read_jsonl"]
