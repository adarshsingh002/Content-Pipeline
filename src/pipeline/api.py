"""FastAPI app, RunManager and SSE (SPEC §10.2–10.4).

Threading: each run executes `run_pipeline` in a worker thread (`asyncio.to_thread`). A
`LiveSink` appends events to the run's in-memory list under a lock and wakes streamers
with `loop.call_soon_threadsafe(changed.set)`. Events also go to runs/<id>/events.jsonl
(written by run_pipeline), so a run that is no longer in memory is replayed from disk.

SSE: `GET /api/runs/{id}/events` sends every event with id > Last-Event-ID (the header, or
the `last_event_id` query parameter), then live events, and closes after `run_finished` or
`error`. sse-starlette sends a comment heartbeat every 15 s.

API keys are never accepted: they come from `.env` only (RunRequest forbids extra fields).
"""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, conint, constr
from sse_starlette.sse import EventSourceResponse

from pipeline import REPO_ROOT, Config, load_config
from pipeline.agents.base import AgentDeps
from pipeline.emotions import Emotion, EmotionExamples
from pipeline.events import Emitter, Event, read_jsonl
from pipeline.feedback import Change, FeedbackStore, Rating
from pipeline.graph import CancelToken, run_pipeline
from pipeline.llm.client import LLM, enabled_providers, get_llm, resolve_provider
from pipeline.post_types import all_profiles, load_post_types
from pipeline.state import PipelineState
from pipeline.telemetry import summarize

log = logging.getLogger(__name__)

WEB_DIR = REPO_ROOT / "web"
HEARTBEAT_S = 15
TERMINAL = {"run_finished", "error"}


class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")          # no api keys or anything else

    post_type: str                                      # must exist in post_types.yaml
    topic: constr(min_length=3, max_length=200)
    context: constr(max_length=4000) = ""
    audience: constr(min_length=2, max_length=120)
    emotion: Emotion | None = None                      # only for post types that offer it (linkedin)
    provider: str | None = None                         # must be an enabled provider; never accept API keys
    max_revisions: conint(ge=0, le=3) = 3
    token_budget: conint(ge=10_000, le=200_000) = 80_000


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rating: Rating
    changes: list[Change] = []


# --------------------------------------------------------------------------- run manager

@dataclass
class RunRecord:
    run_id: str
    request: RunRequest
    loop: asyncio.AbstractEventLoop
    created: float = field(default_factory=time.time)
    cancel: CancelToken = field(default_factory=CancelToken)
    events: list[Event] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    done: bool = False
    state: PipelineState | None = None
    task: asyncio.Task | None = None

    def snapshot(self, after: int) -> list[Event]:
        with self.lock:
            return [e for e in self.events if e.id > after]


class LiveSink:
    """Runs on the worker thread: store the event, wake streamers on the event loop."""

    def __init__(self, rec: RunRecord) -> None:
        self.rec = rec

    def handle(self, event: Event) -> None:
        with self.rec.lock:
            self.rec.events.append(event)
        self.rec.loop.call_soon_threadsafe(self.rec.changed.set)


LLMFactory = Callable[[RunRequest, str], LLM]


class RunManager:
    def __init__(self, *, config: Config, runs_dir: Path, mock: bool, mock_latency_s: float = 0.15,
                 llm_factory: LLMFactory | None = None, cxx: str | None = "auto") -> None:
        self.config = config
        self.runs_dir = Path(runs_dir)
        self.mock = mock
        self.mock_latency_s = mock_latency_s
        self.llm_factory = llm_factory
        self.cxx = cxx
        self.runs: dict[str, RunRecord] = {}
        self.feedback = FeedbackStore(self.runs_dir / "feedback.jsonl")

    # -- providers

    def providers(self) -> list[str]:
        return ["mock"] if self.mock else [*enabled_providers(), "mock"]

    def check_provider(self, provider: str | None) -> str:
        if self.mock:
            return "mock"
        chosen = resolve_provider(provider, self.config)
        if chosen not in self.providers():
            raise HTTPException(422, f"provider {chosen!r} is not enabled; enabled: {self.providers()}")
        return chosen

    def running(self) -> int:
        return sum(not r.done for r in self.runs.values())

    # -- lifecycle

    def make_deps(self, req: RunRequest, provider: str) -> AgentDeps:
        from pipeline.tools.search import MockSearch

        if self.llm_factory is not None:
            llm = self.llm_factory(req, provider)
        elif provider == "mock":
            llm = get_llm("mock", post_type=req.post_type, topic=req.topic, latency_s=self.mock_latency_s)
        else:
            llm = get_llm(provider, config=self.config)
        search = MockSearch() if getattr(llm, "provider", "") == "mock" else None
        return AgentDeps(llm=llm, config=self.config, search=search, cxx=self.cxx,
                         emotions=EmotionExamples.from_config(self.config.emotions),
                         feedback=self.feedback)

    async def start(self, req: RunRequest, provider: str) -> RunRecord:
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)
        rec = RunRecord(run_id=run_id, request=req, loop=asyncio.get_running_loop())
        self.runs[run_id] = rec
        # config.yaml's max_revisions / token_budget are server-side ceilings on what a client may ask for
        state = PipelineState(run_id=run_id, post_type=req.post_type, topic=req.topic, context=req.context,
                              audience=req.audience, emotion=req.emotion,
                              max_revisions=min(req.max_revisions, self.config.max_revisions),
                              token_budget=min(req.token_budget, self.config.token_budget))
        deps = self.make_deps(req, provider)
        rec.task = asyncio.create_task(self._run(rec, state, deps))
        return rec

    async def _run(self, rec: RunRecord, state: PipelineState, deps: AgentDeps) -> None:
        try:
            rec.state = await asyncio.to_thread(self._work, rec, state, deps)
        finally:
            rec.done = True
            rec.changed.set()

    def _work(self, rec: RunRecord, state: PipelineState, deps: AgentDeps) -> PipelineState:
        em = Emitter([LiveSink(rec)])
        try:
            return run_pipeline(state, deps, cancel=rec.cancel, runs_dir=self.runs_dir, emitter=em)
        except Exception as e:  # unrecoverable: a bug, not an agent error (those publish)
            log.exception("run %s crashed", rec.run_id)
            em.emit("error", {"message": f"{type(e).__name__}: {e}"})
            final = state.model_copy(update={"status": "failed", "stop_reason": "internal_error"})
            out = self.runs_dir / rec.run_id
            out.mkdir(parents=True, exist_ok=True)
            (out / "state.json").write_text(final.model_dump_json(indent=2), encoding="utf-8")
            return final

    # -- lookups (memory first, then disk)

    def load_state(self, run_id: str) -> PipelineState | None:
        rec = self.runs.get(run_id)
        if rec is not None and rec.state is not None:
            return rec.state
        path = self.runs_dir / run_id / "state.json"
        if rec is None and _safe_id(run_id) and path.is_file():
            return PipelineState.model_validate_json(path.read_text(encoding="utf-8"))
        return None

    def exists(self, run_id: str) -> bool:
        return run_id in self.runs or (_safe_id(run_id) and (self.runs_dir / run_id).is_dir())


def _safe_id(run_id: str) -> bool:
    return bool(run_id) and all(c.isalnum() or c in "-_" for c in run_id)


# --------------------------------------------------------------------------- app

def create_app(*, mock: bool = False, config: Config | None = None, runs_dir: str | Path = "runs",
               mock_latency_s: float = 0.15, llm_factory: LLMFactory | None = None,
               cxx: str | None = "auto", web_dir: Path | None = WEB_DIR) -> FastAPI:
    cfg = config or load_config()
    manager = RunManager(config=cfg, runs_dir=Path(runs_dir), mock=mock, mock_latency_s=mock_latency_s,
                         llm_factory=llm_factory, cxx=cxx)
    profiles = load_post_types()
    app = FastAPI(title="Content pipeline", version="0.1.0")
    app.state.manager = manager

    if cfg.api.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=cfg.api.cors_origins, allow_methods=["GET", "POST"],
                           allow_headers=["Content-Type", "Last-Event-ID"])

    def get_rec_or_404(run_id: str) -> None:
        if not manager.exists(run_id):
            raise HTTPException(404, f"run {run_id!r} not found")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "providers": manager.providers(), "mock": manager.mock}

    @app.get("/api/post-types")
    def post_types() -> list[dict[str, Any]]:
        return [p.frontend_view() for p in all_profiles()]

    @app.post("/api/runs", status_code=202)
    async def create_run(req: RunRequest) -> dict[str, str]:
        profile = profiles.get(req.post_type)
        if profile is None:
            raise HTTPException(422, f"unknown post_type {req.post_type!r}; expected one of {list(profiles)}")
        if profile.context.required and len(req.context.strip()) < profile.context.min_chars:
            raise HTTPException(422, f"{profile.label} requires context ({profile.context.label}), "
                                     f"at least {profile.context.min_chars} characters")
        if req.emotion and not profile.emotions:
            raise HTTPException(422, f"{profile.label} does not support an emotion")
        provider = manager.check_provider(req.provider)
        if manager.running() >= cfg.api.max_concurrent_runs:
            raise HTTPException(429, f"{cfg.api.max_concurrent_runs} runs already in progress; try again later")
        rec = await manager.start(req, provider)
        return {"run_id": rec.run_id}

    @app.get("/api/runs")
    def list_runs(limit: int = 20) -> list[dict[str, Any]]:
        items: dict[str, dict[str, Any]] = {}
        if manager.runs_dir.is_dir():
            for p in manager.runs_dir.glob("*/state.json"):
                try:
                    s = PipelineState.model_validate_json(p.read_text(encoding="utf-8"))
                except Exception:
                    continue
                items[s.run_id] = {"run_id": s.run_id, "status": s.status, "post_type": s.post_type,
                                   "topic": s.topic, "created": p.parent.stat().st_mtime}
        for rec in manager.runs.values():
            s = rec.state
            items[rec.run_id] = {"run_id": rec.run_id, "status": s.status if s else "running",
                                 "post_type": rec.request.post_type, "topic": rec.request.topic,
                                 "created": rec.created}
        return sorted(items.values(), key=lambda x: x["created"], reverse=True)[:max(1, min(limit, 200))]

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        get_rec_or_404(run_id)
        s = manager.load_state(run_id)
        if s is None:                                   # still running
            rec = manager.runs[run_id]
            return {"status": "running", "stop_reason": None, "published_version": None,
                    "post_type": rec.request.post_type, "topic": rec.request.topic, "totals": None}
        return {"status": s.status, "stop_reason": s.stop_reason, "published_version": s.published_version,
                "post_type": s.post_type, "topic": s.topic, "totals": summarize(s)["totals"]}

    @app.get("/api/runs/{run_id}/article.md")
    def article(run_id: str) -> PlainTextResponse:
        get_rec_or_404(run_id)
        s = manager.load_state(run_id)
        path = manager.runs_dir / run_id / "article.md"
        if s is None or s.status not in ("published", "published_with_warnings") or not path.is_file():
            raise HTTPException(404, "article not published (yet)")
        return PlainTextResponse(path.read_text(encoding="utf-8"), media_type="text/markdown; charset=utf-8",
                                 headers={"Content-Disposition": f'attachment; filename="{run_id}.md"'})

    @app.post("/api/runs/{run_id}/cancel")
    def cancel(run_id: str) -> dict[str, Any]:
        get_rec_or_404(run_id)
        rec = manager.runs.get(run_id)
        if rec is None or rec.done:
            return {"ok": True, "already_finished": True}
        rec.cancel.cancel()
        return {"ok": True, "already_finished": False}

    @app.post("/api/runs/{run_id}/feedback")
    def feedback(run_id: str, req: FeedbackRequest) -> dict[str, Any]:
        get_rec_or_404(run_id)
        s = manager.load_state(run_id)
        if s is None or s.status not in ("published", "published_with_warnings"):
            raise HTTPException(409, "feedback is accepted once the post is published")
        manager.feedback.save(run_id, s.post_type, req.rating, req.changes)   # post type from the run, not the client
        return {"ok": True}

    @app.get("/api/runs/{run_id}/events")
    async def events(run_id: str, request: Request, last_event_id: int | None = None) -> EventSourceResponse:
        get_rec_or_404(run_id)
        header = request.headers.get("last-event-id")
        try:
            start = int(header) if header else (last_event_id or 0)
        except ValueError:
            start = 0
        rec = manager.runs.get(run_id)
        return EventSourceResponse(_stream(rec, manager.runs_dir / run_id / "events.jsonl", start),
                                   ping=HEARTBEAT_S)

    if web_dir is not None and Path(web_dir).is_dir():
        app.mount("/", StaticFiles(directory=str(web_dir), html=True), name="web")
    return app


def _sse(e: Event) -> dict[str, Any]:
    return {"id": str(e.id), "event": e.event, "data": json.dumps(e.data, ensure_ascii=False)}


async def _stream(rec: RunRecord | None, jsonl: Path, after: int):
    if rec is None:                                     # not in memory: replay from disk
        if jsonl.is_file():
            for e in read_jsonl(jsonl):
                if e.id > after:
                    yield _sse(e)
        return
    last = after
    while True:
        rec.changed.clear()                             # clear BEFORE reading so no wake-up is lost
        for e in rec.snapshot(last):
            yield _sse(e)
            last = e.id
            if e.event in TERMINAL:
                return
        if rec.done and not rec.snapshot(last):
            return
        await rec.changed.wait()
