"""API tests (SPEC §14) via FastAPI TestClient, all on MockLLM."""

from __future__ import annotations

import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

from pipeline import Config
from pipeline.api import create_app
from pipeline.events import EVENT_MODELS
from pipeline.llm.mock import MockLLM
from pipeline.post_types import all_profiles

BODY = {"post_type": "tutorial", "topic": "segment tree", "audience": "ICPC contestants", "provider": "mock"}


def parse_sse(lines) -> list[dict]:
    events, cur = [], {}
    for raw in lines:
        line = raw.rstrip("\r")
        if not line:
            if "event" in cur:
                events.append(cur)
            cur = {}
        elif line.startswith(":"):
            continue
        else:
            k, _, v = line.partition(":")
            cur[k] = v[1:] if v.startswith(" ") else v
    return events


def stream(client, run_id, last_id=None):
    headers = {"Last-Event-ID": str(last_id)} if last_id is not None else {}
    with client.stream("GET", f"/api/runs/{run_id}/events", headers=headers) as r:
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
        return parse_sse(r.iter_lines())


def wait_done(client, run_id, timeout=15):
    t = time.time()
    while time.time() - t < timeout:
        s = client.get(f"/api/runs/{run_id}").json()["status"]
        if s != "running":
            return s
        time.sleep(0.02)
    raise AssertionError("run did not finish")


@pytest.fixture
def client(tmp_path):
    app = create_app(mock=True, runs_dir=tmp_path, mock_latency_s=0, cxx=None, config=Config())
    with TestClient(app) as c:
        yield c


# --------------------------------------------------------------------------- validation

def test_health_and_post_types(client):
    assert client.get("/api/health").json() == {"ok": True, "providers": ["mock"], "mock": True}
    pts = client.get("/api/post-types").json()
    assert [p["id"] for p in pts] == [p.id for p in all_profiles()]
    assert set(pts[0]) == {"id", "label", "blurb", "tag", "words", "code", "sections", "audiences", "context", "examples"}


def test_editorial_with_empty_context_422(client):
    r = client.post("/api/runs", json={**BODY, "post_type": "editorial", "context": "   "})
    assert r.status_code == 422 and "context" in r.json()["detail"].lower()


def test_unknown_type_422(client):
    assert client.post("/api/runs", json={**BODY, "post_type": "haiku"}).status_code == 422


@pytest.mark.parametrize("bad", [
    {"topic": "ab"}, {"audience": "x"}, {"context": "x" * 4001}, {"max_revisions": 4},
    {"token_budget": 5000}, {"api_key": "sk-123"},
])
def test_request_schema_422(client, bad):
    assert client.post("/api/runs", json={**BODY, **bad}).status_code == 422


def test_disabled_provider_422_when_not_mock(tmp_path):
    app = create_app(mock=False, runs_dir=tmp_path, config=Config(), web_dir=None)
    with TestClient(app) as c:
        assert c.get("/api/health").json() == {"ok": True, "providers": ["mock"], "mock": False}
        r = c.post("/api/runs", json={**BODY, "provider": "groq"})
        assert r.status_code == 422 and "not enabled" in r.json()["detail"]


def test_third_concurrent_run_429(tmp_path):
    gate = threading.Event()

    def blocked_llm(req, provider):
        def wait(messages):
            gate.wait(10)
            return {"queries": ["q"]}
        return MockLLM(script={"researcher.queries": [wait]}, post_type=req.post_type, topic=req.topic)

    app = create_app(mock=True, runs_dir=tmp_path, cxx=None, config=Config(), llm_factory=blocked_llm)
    with TestClient(app) as c:
        a = c.post("/api/runs", json=BODY)
        b = c.post("/api/runs", json=BODY)
        assert (a.status_code, b.status_code) == (202, 202)
        third = c.post("/api/runs", json=BODY)
        assert third.status_code == 429
        gate.set()
        assert wait_done(c, a.json()["run_id"]) == "published"
        wait_done(c, b.json()["run_id"])
        assert c.post("/api/runs", json=BODY).status_code == 202      # capacity is back


# --------------------------------------------------------------------------- run + stream

def test_mock_run_streams_to_run_finished(client):
    r = client.post("/api/runs", json=BODY)
    assert r.status_code == 202
    run_id = r.json()["run_id"]
    evs = stream(client, run_id)
    assert evs[-1]["event"] == "run_finished"
    assert [int(e["id"]) for e in evs] == list(range(1, len(evs) + 1))
    for e in evs:
        EVENT_MODELS[e["event"]].model_validate(json.loads(e["data"]))      # every event validates
    finished = json.loads(evs[-1]["data"])
    assert finished["status"] == "published"

    wait_done(client, run_id)
    art = client.get(f"/api/runs/{run_id}/article.md")
    assert art.status_code == 200 and art.text == finished["article_markdown"]
    assert art.headers["content-type"].startswith("text/markdown")
    info = client.get(f"/api/runs/{run_id}").json()
    assert info["status"] == "published" and info["published_version"] == 1 and info["totals"]["calls"] == 5
    assert client.get("/api/runs").json()[0]["run_id"] == run_id


def test_reconnect_with_last_event_id_replays_only_later(client):
    run_id = client.post("/api/runs", json=BODY).json()["run_id"]
    full = stream(client, run_id)
    later = stream(client, run_id, last_id=5)
    assert [e["id"] for e in later] == [e["id"] for e in full[5:]]
    assert later[0]["id"] == "6"
    q = client.get(f"/api/runs/{run_id}/events?last_event_id={len(full) - 1}")
    assert [e["event"] for e in parse_sse(q.text.splitlines())] == ["run_finished"]


def test_replay_from_disk_after_restart(tmp_path):
    app = create_app(mock=True, runs_dir=tmp_path, mock_latency_s=0, cxx=None, config=Config())
    with TestClient(app) as c:
        run_id = c.post("/api/runs", json=BODY).json()["run_id"]
        full = stream(c, run_id)
        wait_done(c, run_id)
    fresh = create_app(mock=True, runs_dir=tmp_path, cxx=None, config=Config())
    with TestClient(fresh) as c:
        assert stream(c, run_id) == full
        assert stream(c, run_id, last_id=3) == full[3:]
        assert c.get(f"/api/runs/{run_id}").json()["status"] == "published"
        assert c.get(f"/api/runs/{run_id}/article.md").status_code == 200


def test_cancel(tmp_path):
    gate = threading.Event()

    def slow_llm(req, provider):
        def wait(messages):
            gate.wait(10)
            return {"queries": ["q"]}
        return MockLLM(script={"researcher.queries": [wait]}, post_type=req.post_type, topic=req.topic)

    app = create_app(mock=True, runs_dir=tmp_path, cxx=None, config=Config(), llm_factory=slow_llm)
    with TestClient(app) as c:
        run_id = c.post("/api/runs", json=BODY).json()["run_id"]
        assert c.post(f"/api/runs/{run_id}/cancel").json() == {"ok": True, "already_finished": False}
        gate.set()
        evs = stream(c, run_id)
        assert json.loads(evs[-1]["data"])["status"] == "cancelled"
        assert {"reason": "cancelled"} in [json.loads(e["data"]) for e in evs if e["event"] == "guard"]
        assert wait_done(c, run_id) == "cancelled"
        assert c.get(f"/api/runs/{run_id}/article.md").status_code == 404


def test_crash_emits_error_and_nothing_after(tmp_path):
    def broken(req, provider):
        def boom(messages):
            raise ZeroDivisionError("bug")
        return MockLLM(script={"researcher.queries": [boom]}, post_type=req.post_type, topic=req.topic)

    app = create_app(mock=True, runs_dir=tmp_path, cxx=None, config=Config(), llm_factory=broken)
    with TestClient(app) as c:
        run_id = c.post("/api/runs", json=BODY).json()["run_id"]
        evs = stream(c, run_id)
        assert evs[-1]["event"] == "error" and "ZeroDivisionError" in evs[-1]["data"]
        assert wait_done(c, run_id) == "failed"


def test_unknown_run_404(client):
    for path in ("", "/events", "/article.md"):
        assert client.get(f"/api/runs/nope{path}").status_code == 404
    assert client.post("/api/runs/nope/cancel").status_code == 404
    assert client.get("/api/runs/..%2F..%2Fetc/article.md").status_code == 404


def test_article_404_until_published(tmp_path):
    gate = threading.Event()

    def slow_llm(req, provider):
        def wait(messages):
            gate.wait(10)
            return {"queries": ["q"]}
        return MockLLM(script={"researcher.queries": [wait]}, post_type=req.post_type, topic=req.topic)

    app = create_app(mock=True, runs_dir=tmp_path, cxx=None, config=Config(), llm_factory=slow_llm)
    with TestClient(app) as c:
        run_id = c.post("/api/runs", json=BODY).json()["run_id"]
        assert c.get(f"/api/runs/{run_id}/article.md").status_code == 404
        assert c.get(f"/api/runs/{run_id}").json()["status"] == "running"
        gate.set()
        wait_done(c, run_id)
        assert c.get(f"/api/runs/{run_id}/article.md").status_code == 200


def test_frontend_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "DEFAULT_POST_TYPES" in r.text


def test_config_ceilings_cap_what_a_client_asks_for(tmp_path):
    """The web UI always sends max_revisions=3 and token_budget=80000; config.yaml can lower both."""
    app = create_app(mock=True, runs_dir=tmp_path, mock_latency_s=0, cxx=None,
                     config=Config(max_revisions=1, token_budget=50_000))
    with TestClient(app) as c:
        rid = c.post("/api/runs", json={**BODY, "max_revisions": 3, "token_budget": 80_000}).json()["run_id"]
        wait_done(c, rid)
        rec = app.state.manager.runs[rid]
        assert rec.state.max_revisions == 1 and rec.state.token_budget == 50_000
        rid = c.post("/api/runs", json={**BODY, "max_revisions": 0, "token_budget": 20_000}).json()["run_id"]
        wait_done(c, rid)
        rec = app.state.manager.runs[rid]
        assert rec.state.max_revisions == 0 and rec.state.token_budget == 20_000     # lower asks are kept
