from __future__ import annotations

import json
import subprocess
import sys
import threading

import pytest

from pipeline import Config
from pipeline.events import Emitter, ListSink
from pipeline.llm import client as client_mod
from pipeline.llm.client import LLMResponseError, LLMTransportError, Usage
from pipeline.llm.mock import MockLLM
from pipeline.state import PipelineState
from pipeline.telemetry import Telemetry, cost_usd, summarize, total_tokens, write_metrics

CFG = Config()
MSGS = [{"role": "user", "content": "hello"}]


def state() -> PipelineState:
    return PipelineState(run_id="run-1", post_type="tutorial", topic="x", audience="y")


class FakeClock:
    def __init__(self, step_s: float = 0.25):
        self.t, self.step = 0.0, step_s

    def __call__(self) -> float:
        self.t += self.step
        return self.t


def lines(path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines()]


# --------------------------------------------------------------------------- cost maths

def test_cost_one_million_each_way():
    assert cost_usd("llama-3.3-70b-versatile", 1_000_000, 1_000_000, CFG) == pytest.approx(0.59 + 0.79)


def test_cost_small_call_exact():
    # 1500 * 0.59/1e6 + 700 * 0.79/1e6 = 0.000885 + 0.000553
    assert cost_usd("llama-3.3-70b-versatile", 1500, 700, CFG) == pytest.approx(0.001438, abs=1e-12)


def test_cost_unpriced_model_is_zero():
    assert cost_usd("mock-1", 10_000, 10_000, CFG) == 0.0


def test_cost_uses_config_prices():
    cfg = Config.model_validate({"prices_per_million": {"m": {"in": 2.0, "out": 10.0}}})
    assert cost_usd("m", 500_000, 100_000, cfg) == pytest.approx(1.0 + 1.0)


# --------------------------------------------------------------------------- wrapper

def make(tmp_path, llm_model="llama-3.3-70b-versatile", **kw):
    s, sink = state(), ListSink()
    tel = Telemetry(s, config=CFG, metrics_path=tmp_path / "metrics.jsonl", emitter=Emitter([sink]),
                    sleep=kw.pop("sleep", lambda _: None), clock=FakeClock())
    return s, sink, tel


def test_successful_call_recorded_everywhere(tmp_path):
    s, sink, tel = make(tmp_path)
    llm = MockLLM(model="llama-3.3-70b-versatile")
    res = tel.chat(llm, MSGS, agent="editor", round=2, json_mode=True)

    assert s.calls == [res.call]
    c = res.call
    assert (c.agent, c.round, c.attempt, c.model) == ("editor", 2, 1, "llama-3.3-70b-versatile")
    assert (c.prompt_tokens, c.completion_tokens) == (res.usage.prompt_tokens, res.usage.completion_tokens)
    assert c.latency_ms == pytest.approx(250.0)
    assert c.cost_usd == pytest.approx(cost_usd(c.model, c.prompt_tokens, c.completion_tokens, CFG))
    assert llm.calls[0].temperature == CFG.temperature["editor"]       # per-agent default

    [line] = lines(tmp_path / "metrics.jsonl")
    assert line["run_id"] == "run-1" and line["agent"] == "editor" and line["estimated"] is False
    assert line["error"] is None
    assert sink.names() == ["call"] and sink.events[0].data == c.model_dump()
    assert total_tokens(s) == c.prompt_tokens + c.completion_tokens


def test_transport_retries_recorded_with_increasing_attempts(tmp_path):
    sleeps = []
    s, sink, tel = make(tmp_path, sleep=sleeps.append)
    llm = MockLLM(script={"writer": [LLMTransportError("reset"), LLMTransportError("503"), {"ok": 1}]})
    res = tel.chat(llm, MSGS, agent="writer", round=1)

    assert [c.attempt for c in s.calls] == [1, 2, 3]
    assert res.call.attempt == 3
    assert sleeps == [1.0, 2.0]                                         # §6.6 backoff
    assert [c.prompt_tokens for c in s.calls[:2]] == [0, 0]
    recs = lines(tmp_path / "metrics.jsonl")
    assert [r["error"] is not None for r in recs] == [True, True, False]
    assert sink.names() == ["call"] * 3


def test_transport_retries_exhausted_raises_after_recording(tmp_path):
    s, _, tel = make(tmp_path)
    llm = MockLLM(script={"writer": [LLMTransportError("x")] * 3})
    with pytest.raises(LLMTransportError):
        tel.chat(llm, MSGS, agent="writer")
    assert [c.attempt for c in s.calls] == [1, 2, 3]


def test_non_transport_errors_are_recorded_and_not_retried(tmp_path):
    s, _, tel = make(tmp_path)
    llm = MockLLM(script={"editor": [LLMResponseError("400")]})
    with pytest.raises(LLMResponseError):
        tel.chat(llm, MSGS, agent="editor")
    assert len(s.calls) == 1 and len(llm.calls) == 1


def test_attempt_numbering_continues_for_parse_retries(tmp_path):
    s, _, tel = make(tmp_path)
    llm = MockLLM()
    first = tel.chat(llm, MSGS, agent="editor")
    second = tel.chat(llm, MSGS, agent="editor", attempt=first.call.attempt + 1)
    assert [c.attempt for c in s.calls] == [1, 2] and second.call.attempt == 2


class NoUsageLLM:
    provider, model = "fake", "llama-3.3-70b-versatile"

    def chat(self, messages, model=None, temperature=0.7, json_mode=False, *, agent=None, step=None):
        return "four token reply", None


def test_missing_usage_is_estimated_and_flagged(tmp_path, monkeypatch):
    monkeypatch.setattr("pipeline.telemetry.estimate_tokens", lambda text: len(text.split()))
    s, _, tel = make(tmp_path)
    res = tel.chat(NoUsageLLM(), MSGS, agent="researcher")
    assert res.usage.estimated and (res.call.prompt_tokens, res.call.completion_tokens) == (1, 3)
    assert lines(tmp_path / "metrics.jsonl")[0]["estimated"] is True


def test_provider_estimated_flag_is_propagated(tmp_path):
    class EstimatedLLM(NoUsageLLM):
        def chat(self, *a, **k):
            return "x", Usage(prompt_tokens=5, completion_tokens=1, estimated=True)

    _, _, tel = make(tmp_path)
    tel.chat(EstimatedLLM(), MSGS, agent="editor")
    assert lines(tmp_path / "metrics.jsonl")[0]["estimated"] is True


def test_estimate_tokens_falls_back_without_tiktoken(monkeypatch):
    import builtins
    real_import = builtins.__import__
    monkeypatch.setattr(builtins, "__import__",
                        lambda name, *a, **k: (_ for _ in ()).throw(ImportError()) if name == "tiktoken" else real_import(name, *a, **k))
    assert client_mod.estimate_tokens("x" * 400) == 100


def test_metrics_path_none_writes_nothing(tmp_path):
    s = state()
    Telemetry(s, config=CFG, metrics_path=None).chat(MockLLM(), MSGS, agent="editor")
    assert len(s.calls) == 1 and not list(tmp_path.iterdir())


def test_summarize_per_agent_and_totals(tmp_path):
    s, _, tel = make(tmp_path)
    llm = MockLLM(model="llama-3.3-70b-versatile")
    for agent in ("researcher", "writer", "writer", "editor"):
        tel.chat(llm, MSGS, agent=agent)
    summary = summarize(s)
    assert summary["agents"]["writer"]["calls"] == 2
    assert summary["totals"]["calls"] == 4
    assert summary["totals"]["total_tokens"] == total_tokens(s)
    assert summary["totals"]["cost_usd"] == pytest.approx(sum(c.cost_usd for c in s.calls))


# --------------------------------------------------------------------------- concurrency

def test_concurrent_metrics_writes_threads(tmp_path):
    path = tmp_path / "metrics.jsonl"
    payload = "y" * 5000                                    # large lines make interleaving visible

    def worker(t: int):
        for i in range(40):
            write_metrics(path, {"t": t, "i": i, "pad": payload})

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    recs = lines(path)
    assert len(recs) == 8 * 40
    assert {(r["t"], r["i"]) for r in recs} == {(t, i) for t in range(8) for i in range(40)}


def test_concurrent_metrics_writes_processes(tmp_path):
    path = tmp_path / "metrics.jsonl"
    code = ("import sys; from pipeline.telemetry import write_metrics\n"
            "for i in range(50): write_metrics(sys.argv[1], {'p': int(sys.argv[2]), 'i': i, 'pad': 'z' * 8000})")
    procs = [subprocess.Popen([sys.executable, "-c", code, str(path), str(p)]) for p in range(4)]
    assert all(p.wait(timeout=60) == 0 for p in procs)
    recs = lines(path)
    assert len(recs) == 200
    assert {(r["p"], r["i"]) for r in recs} == {(p, i) for p in range(4) for i in range(50)}


def test_retry_after_is_honoured_and_capped(tmp_path):
    sleeps = []
    s, _, tel = make(tmp_path, sleep=sleeps.append)
    llm = MockLLM(script={"writer": [LLMTransportError("429", retry_after=17), LLMTransportError("429", retry_after=600),
                                     {"ok": 1}]})
    tel.chat(llm, MSGS, agent="writer")
    assert sleeps == [5.0, 5.0] and [c.attempt for c in s.calls] == [1, 2, 3]


def _fb_tel(tmp_path, sleeps):
    cfg = Config(model="m-main", fallback_model="m-lite", provider="mock")
    s = state()
    return s, Telemetry(s, config=cfg, metrics_path=None, sleep=sleeps.append, clock=FakeClock())


def test_fallback_model_used_after_primary_exhausts_retries(tmp_path):
    sleeps = []
    s, tel = _fb_tel(tmp_path, sleeps)
    llm = MockLLM(script={"writer": [LLMTransportError("503")] * 3 + [{"ok": 1}]})
    llm.model = "m-main"
    r = tel.chat(llm, MSGS, agent="writer")
    assert [c.model for c in s.calls] == ["m-main"] * 3 + ["m-lite"]
    assert r.call.model == "m-lite" and [c.attempt for c in s.calls] == [1, 2, 3, 4]
    assert sleeps == [1.0, 2.0] and max(sleeps) <= 5.0       # no wait on the switch itself


def test_fallback_also_failing_raises(tmp_path):
    s, tel = _fb_tel(tmp_path, [])
    llm = MockLLM(script={"writer": [LLMTransportError("503")] * 6})
    llm.model = "m-main"
    with pytest.raises(LLMTransportError):
        tel.chat(llm, MSGS, agent="writer")
    assert [c.model for c in s.calls] == ["m-main"] * 3 + ["m-lite"] * 3


def test_explicit_model_gets_no_fallback(tmp_path):
    s, tel = _fb_tel(tmp_path, [])
    llm = MockLLM(script={"writer": [LLMTransportError("503")] * 3})
    with pytest.raises(LLMTransportError):
        tel.chat(llm, MSGS, agent="writer", model="other")
    assert {c.model for c in s.calls} == {"other"}
