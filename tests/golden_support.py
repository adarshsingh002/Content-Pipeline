"""Snapshots of today's behaviour for the six original post types (tests/golden/*.json).

`snapshot(post_type)` runs the whole graph offline with MockLLM + MockSearch and returns the
normalised event stream plus every prompt the agents rendered. tests/test_golden.py compares
it with the stored JSON, so any change to the old types' prompts, events or API shape fails.
Regenerate (only when a change is intended) with: cd tests && python golden_support.py
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from pipeline import Config
from pipeline.agents.base import AgentDeps, load_prompt, render
from pipeline.events import Emitter, ListSink
from pipeline.graph import run_pipeline
from pipeline.llm.mock import MockLLM
from pipeline.post_types import get_profile
from pipeline.state import PipelineState
from pipeline.tools.search import MockSearch

GOLDEN = Path(__file__).parent / "golden"
OLD_TYPES = ["tutorial", "editorial", "cheatsheet", "blog", "linkedin", "thread"]
CONTEXT = "Assume readers know prefix sums. Mention one Codeforces round."


def snapshot(post_type: str) -> dict:
    p = get_profile(post_type)
    llm = MockLLM(post_type=post_type, topic="segment tree")
    sink = ListSink()
    deps = AgentDeps(llm=llm, config=Config(), emitter=Emitter([sink]), search=MockSearch(), cxx=None,
                     sleep=lambda _: None)
    state = PipelineState(run_id="golden", post_type=post_type, topic="segment tree", context=CONTEXT,
                          audience=p.default_audience)
    with tempfile.TemporaryDirectory() as tmp:
        final = run_pipeline(state, deps, runs_dir=tmp)
    events = []
    for e in sink.events:
        d = json.loads(json.dumps(e.data))
        d.pop("latency_ms", None)
        events.append({"event": e.event, "data": d})
    prompts = [{"agent": c.agent, "step": c.step, "messages": c.messages} for c in llm.calls]
    return {"status": final.status, "events": events, "prompts": prompts}


def without_emotions(view: dict) -> dict:
    """The one additive key (linkedin only), so the snapshot still proves every original field is unchanged."""
    return {k: v for k, v in view.items() if k != "emotions"}


def static_snapshot() -> dict:
    """Things that do not need a run: frontend profile views and the eval judge/baseline prompts."""
    from pipeline.baseline import render_spec

    judge = load_prompt("judge")
    base = load_prompt("baseline")
    tut = get_profile("tutorial")
    values = dict(spec=render_spec(tut), type_guidance=tut.writer_guidance.strip(), topic="t",
                  audience="a", budget="", **tut.prompt_values("baseline"))
    return {
        "post_types": {i: without_emotions(get_profile(i).frontend_view()) for i in OLD_TYPES},
        "judge": {"system": render(judge["system"], **tut.prompt_values("judge")),
                  "user": render(judge["user"], topic="t", article_1="A", article_2="B")},
        "baseline": {k: render(base[k], **values) for k in ("system", "single", "token_matched")},
    }


if __name__ == "__main__":  # pragma: no cover
    GOLDEN.mkdir(exist_ok=True)
    for t in OLD_TYPES:
        (GOLDEN / f"{t}.json").write_text(json.dumps(snapshot(t), indent=1, ensure_ascii=False, sort_keys=True))
    (GOLDEN / "static.json").write_text(json.dumps(static_snapshot(), indent=1, ensure_ascii=False, sort_keys=True))
    print("wrote", sorted(p.name for p in GOLDEN.iterdir()))
