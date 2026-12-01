"""Provider client tests. All HTTP goes through httpx.MockTransport; nothing leaves the process."""

from __future__ import annotations

import json

import httpx
import pytest

from pipeline import Config
from pipeline.llm import client as client_mod
from pipeline.llm.client import (
    LLMConfigError, LLMResponseError, LLMTransportError, ProviderClient, enabled_providers, get_llm,
    resolve_model,
)
from pipeline.llm.mock import MockLLM

MSGS = [{"role": "system", "content": "Be terse. JSON."}, {"role": "user", "content": "hi"}]


def _client(provider: str, handler) -> ProviderClient:
    return ProviderClient(provider, "sk-test", "m-default", http=httpx.Client(transport=httpx.MockTransport(handler)))


def test_no_keys_means_no_enabled_providers():
    assert enabled_providers() == []


def test_enabled_providers_reads_env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    assert enabled_providers() == ["gemini"]


@pytest.mark.parametrize("provider", ["groq", "gemini", "openai"])
def test_missing_key_raises_config_error(provider):
    with pytest.raises(LLMConfigError, match="not set"):
        get_llm(provider)


def test_unknown_provider_raises():
    with pytest.raises(LLMConfigError):
        get_llm("anthropic-direct")


def test_mock_provider_needs_no_key():
    llm = get_llm("mock", post_type="thread")
    assert isinstance(llm, MockLLM) and llm.profile.id == "thread"


def test_provider_selected_from_config_and_env(monkeypatch):
    assert isinstance(get_llm(config=Config(provider="mock")), MockLLM)
    monkeypatch.setenv("PIPELINE_PROVIDER", "mock")
    assert isinstance(get_llm(config=Config(provider="groq")), MockLLM)


def test_model_resolution():
    cfg = Config(provider="groq", model="llama-x")
    assert resolve_model("groq", cfg) == "llama-x"
    assert resolve_model("gemini", cfg) == "gemini-2.5-flash"


def test_get_llm_builds_provider_client_without_leaking_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    llm = get_llm("openai", config=Config(provider="groq"))
    assert isinstance(llm, ProviderClient) and llm.model == "gpt-4o-mini"
    assert "sk-secret" not in repr(llm)


@pytest.mark.parametrize("provider,host", [("groq", "api.groq.com"), ("openai", "api.openai.com")])
def test_openai_compatible_request_and_parse(provider, host):
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["url"], seen["auth"], seen["body"] = req.url, req.headers["authorization"], json.loads(req.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"ok": true}'}}],
                                         "usage": {"prompt_tokens": 11, "completion_tokens": 3}})

    text, usage = _client(provider, handler).chat(MSGS, temperature=0.2, json_mode=True)
    assert text == '{"ok": true}'
    assert (usage.prompt_tokens, usage.completion_tokens, usage.estimated) == (11, 3, False)
    assert seen["url"].host == host and seen["auth"] == "Bearer sk-test"
    assert seen["body"] == {"model": "m-default", "messages": MSGS, "temperature": 0.2,
                            "response_format": {"type": "json_object"}}


def test_gemini_request_and_parse():
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["req"] = req
        return httpx.Response(200, json={
            "candidates": [{"content": {"parts": [{"text": "hel"}, {"text": "lo"}]}}],
            "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 2}})

    text, usage = _client("gemini", handler).chat(
        MSGS + [{"role": "assistant", "content": "a"}], model="gemini-x", json_mode=True)
    req = seen["req"]
    body = json.loads(req.content)
    assert (text, usage.prompt_tokens, usage.completion_tokens) == ("hello", 7, 2)
    assert req.url.path.endswith("/models/gemini-x:generateContent")
    assert "key=" not in str(req.url) and req.headers["x-goog-api-key"] == "sk-test"
    assert body["systemInstruction"] == {"parts": [{"text": "Be terse. JSON."}]}
    assert [c["role"] for c in body["contents"]] == ["user", "model"]
    assert body["generationConfig"] == {"temperature": 0.7, "responseMimeType": "application/json"}  # gemini-x: no thinking cfg


def test_missing_usage_is_estimated(monkeypatch):
    monkeypatch.setattr(client_mod, "estimate_tokens", lambda text: 42)
    handler = lambda req: httpx.Response(200, json={"choices": [{"message": {"content": "x"}}]})  # noqa: E731
    _, usage = _client("groq", handler).chat(MSGS)
    assert usage.estimated and usage.prompt_tokens == 42


@pytest.mark.parametrize("status,exc", [(429, LLMTransportError), (503, LLMTransportError),
                                        (400, LLMResponseError), (401, LLMResponseError)])
def test_http_errors_are_classified(status, exc):
    with pytest.raises(exc):
        _client("openai", lambda req: httpx.Response(status, text="nope")).chat(MSGS)


def test_network_errors_are_transport_errors():
    def handler(req):
        raise httpx.ConnectError("refused", request=req)

    with pytest.raises(LLMTransportError):
        _client("groq", handler).chat(MSGS)


def test_malformed_body_is_response_error():
    with pytest.raises(LLMResponseError):
        _client("groq", lambda req: httpx.Response(200, json={"weird": 1})).chat(MSGS)


def test_groq_json_validate_failed_is_invalid_json():
    from pipeline.llm.client import LLMInvalidJSON
    body = {"error": {"message": "Failed to generate JSON.", "code": "json_validate_failed",
                      "failed_generation": '{"title": "T", "markdown": "bad \\escape"'}}
    with pytest.raises(LLMInvalidJSON) as ei:
        _client("groq", lambda req: httpx.Response(400, json=body)).chat(MSGS, json_mode=True)
    assert ei.value.failed_generation.startswith('{"title"')


def test_429_carries_retry_after():
    with pytest.raises(LLMTransportError) as ei:
        _client("groq", lambda req: httpx.Response(429, headers={"retry-after": "17"})).chat(MSGS)
    assert ei.value.retry_after == 17.0


def test_gemini_thinking_tokens_count_as_output():
    handler = lambda req: httpx.Response(200, json={  # noqa: E731
        "candidates": [{"content": {"parts": [{"text": "x"}]}}],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "thoughtsTokenCount": 40}})
    _, usage = _client("gemini", handler).chat(MSGS)
    assert usage.completion_tokens == 45


def test_gemini_429_retry_delay_from_body():
    body = {"error": {"code": 429, "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "23s"}]}}
    with pytest.raises(LLMTransportError) as ei:
        _client("gemini", lambda req: httpx.Response(429, json=body)).chat(MSGS)
    assert ei.value.retry_after == 23.0


def test_gemini_25_thinking_turned_off():
    seen = {}

    def handler(req):
        seen.update(json.loads(req.content))
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "x"}]}}]})

    _client("gemini", handler).chat(MSGS, model="gemini-2.5-flash")
    assert seen["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}
