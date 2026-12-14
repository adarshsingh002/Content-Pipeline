"""Feedback memory: saved ratings and picks become style notes for later Writer prompts."""

from __future__ import annotations

import time

from fastapi.testclient import TestClient

from pipeline import Config
from pipeline.api import create_app
from pipeline.feedback import CHANGES, FeedbackStore
from pipeline.llm.mock import MockLLM

BODY = {"post_type": "tutorial", "topic": "segment tree", "audience": "ICPC contestants", "provider": "mock"}


def store(tmp_path, **kw):
    return FeedbackStore(tmp_path / "feedback.jsonl", **kw)


def test_no_file_means_no_notes(tmp_path):
    assert store(tmp_path).notes("linkedin") == []


def test_picks_become_notes_for_that_post_type_only(tmp_path):
    s = store(tmp_path)
    s.save("r1", "linkedin", "needs_improvement", ["too_long", "missed_details"])
    assert s.notes("linkedin") == [CHANGES["too_long"], CHANGES["missed_details"]]
    assert s.notes("blog") == []


def test_rating_alone_adds_no_note_and_keeps_older_ones(tmp_path):
    s = store(tmp_path)
    s.save("r1", "blog", "needs_improvement", ["too_formal"])
    s.save("r2", "blog", "satisfactory", [])
    assert s.notes("blog") == [CHANGES["too_formal"]]


def test_newer_opposite_pick_wins(tmp_path):
    s = store(tmp_path)
    s.save("r1", "blog", "needs_improvement", ["too_long"])
    s.save("r2", "blog", "needs_improvement", ["too_short"])
    assert s.notes("blog") == [CHANGES["too_short"]]


def test_notes_are_capped_newest_first(tmp_path):
    s = store(tmp_path, max_notes=2)
    s.save("r1", "blog", "unsatisfactory", ["too_long"])
    s.save("r2", "blog", "unsatisfactory", ["too_formal"])
    s.save("r3", "blog", "unsatisfactory", ["too_technical"])
    assert s.notes("blog") == [CHANGES["too_technical"], CHANGES["too_formal"]]


def test_resubmitting_a_run_replaces_its_entry(tmp_path):
    s = store(tmp_path)
    s.save("r1", "blog", "needs_improvement", ["too_long"])
    s.save("r1", "blog", "satisfactory", [])
    assert s.notes("blog") == []


def test_damaged_lines_are_skipped(tmp_path):
    s = store(tmp_path)
    s.save("r1", "blog", "needs_improvement", ["too_long"])
    with s.path.open("a", encoding="utf-8") as f:
        f.write("not json\n")
    assert s.notes("blog") == [CHANGES["too_long"]]


# --------------------------------------------------------------------------- API and Writer prompt

class Recorder(MockLLM):
    def __init__(self, seen, **kw):
        super().__init__(**kw)
        self.seen = seen

    def chat(self, messages, **kw):
        if kw.get("agent") == "writer":
            self.seen.append(messages[-1]["content"])
        return super().chat(messages, **kw)


def run(client, **body):
    run_id = client.post("/api/runs", json={**BODY, **body}).json()["run_id"]
    for _ in range(700):
        if client.get(f"/api/runs/{run_id}").json()["status"] != "running":
            return run_id
        time.sleep(0.02)
    raise AssertionError("run did not finish")


def make_client(tmp_path, seen):
    app = create_app(mock=True, runs_dir=tmp_path, mock_latency_s=0, cxx=None, config=Config(),
                     llm_factory=lambda req, provider: Recorder(seen, post_type=req.post_type, topic=req.topic))
    return TestClient(app)


def test_saved_feedback_reaches_the_next_writer_prompt(tmp_path):
    seen: list[str] = []
    with make_client(tmp_path, seen) as client:
        first = run(client)
        assert CHANGES["too_formal"] not in seen[0]
        r = client.post(f"/api/runs/{first}/feedback",
                        json={"rating": "needs_improvement", "changes": ["too_formal"]})
        assert r.status_code == 200 and r.json() == {"ok": True}
        seen.clear()
        run(client)
    assert CHANGES["too_formal"] in seen[0]


def test_feedback_validation(tmp_path):
    with make_client(tmp_path, []) as client:
        assert client.post("/api/runs/nope/feedback", json={"rating": "satisfactory"}).status_code == 404
        rid = run(client)
        for bad in ({"rating": "great"}, {"rating": "satisfactory", "changes": ["louder"]},
                    {"rating": "satisfactory", "comment": "x"}):
            assert client.post(f"/api/runs/{rid}/feedback", json=bad).status_code == 422
    assert not (tmp_path / "feedback.jsonl").exists()
