"""Provider-agnostic chat wrapper (SPEC §2, §6.6).

    llm = get_llm("groq")                      # or "gemini", "openai", "mock"
    text, usage = llm.chat(messages, model=None, temperature=0.7, json_mode=True)

The provider comes from (first match): the explicit argument, $PIPELINE_PROVIDER,
config.yaml `provider`. API keys come only from the environment / `.env`
(GROQ_API_KEY, GEMINI_API_KEY, OPENAI_API_KEY) and are never accepted as arguments
from callers outside this module.

Each `chat()` makes exactly one HTTP request. Retries with backoff and JSON-parse
retries belong to the agent layer (§6.6) so every attempt can be recorded as an
`AgentCall`. Transport problems raise `LLMTransportError` (retryable); bad requests
and malformed responses raise `LLMResponseError` (not retryable).
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, Protocol

import httpx
from pydantic import BaseModel

from pipeline import Config, load_config

if TYPE_CHECKING:
    from pipeline.llm.mock import MockLLM

Message = dict[str, str]          # {"role": "system" | "user" | "assistant", "content": str}

PROVIDERS: tuple[str, ...] = ("groq", "gemini", "openai")
ENV_KEYS: dict[str, str] = {
    "groq": "GROQ_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "openai": "OPENAI_API_KEY",
}
# Used when the selected provider differs from config.yaml `provider` (whose `model`
# is then for another provider) and no model is given explicitly.
DEFAULT_MODELS: dict[str, str] = {
    "groq": "qwen/qwen3.8-27b",
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-4o-mini",
}
_OPENAI_COMPAT_URLS: dict[str, str] = {
    "groq": "https://api.groq.com/openai/v1/chat/completions",
    "openai": "https://api.openai.com/v1/chat/completions",
}
_GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
_RETRYABLE_STATUS = {408, 409, 429}
# Gemini 2.5 "thinking" tokens are billed as output and would exhaust the §12 token budget, which was
# sized for a non-thinking model; 0 turns thinking off (user decision, 2026-12-02).
GEMINI_THINKING_BUDGET = 0


# --------------------------------------------------------------------------- types

class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    estimated: bool = False       # True when the provider did not report usage

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class LLMError(Exception):
    """Base class for LLM wrapper errors."""


class LLMConfigError(LLMError):
    """Unknown provider or missing API key."""


class LLMTransportError(LLMError):
    """Network failure, timeout, 429 or 5xx. Safe to retry."""

    def __init__(self, message: str, *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after       # seconds, from the provider's Retry-After header


class LLMResponseError(LLMError):
    """4xx (other than 408/409/429) or a response we cannot parse. Not retryable."""


class LLMInvalidJSON(LLMResponseError):
    """The provider rejected the model's own output as invalid JSON (Groq `json_validate_failed`).

    `failed_generation` holds the rejected text, so the agent can feed it back and retry
    exactly like a local JSON-parse failure.
    """

    def __init__(self, message: str, failed_generation: str) -> None:
        super().__init__(message)
        self.failed_generation = failed_generation


def _retry_after(resp: httpx.Response) -> float | None:
    """Seconds to wait: the Retry-After header, or Gemini's RetryInfo.retryDelay ("17s") in the body."""
    try:
        return float(resp.headers["retry-after"])
    except (KeyError, ValueError):
        pass
    try:
        for d in resp.json().get("error", {}).get("details", []):
            delay = d.get("retryDelay")
            if isinstance(delay, str) and delay.endswith("s"):
                return float(delay[:-1])
    except (ValueError, AttributeError):
        pass
    return None


class LLM(Protocol):
    provider: str
    model: str

    def chat(
        self,
        messages: list[Message],
        model: str | None = None,
        temperature: float = 0.7,
        json_mode: bool = False,
        *,
        agent: str | None = None,
        step: str | None = None,
        max_tokens: int | None = None,
    ) -> tuple[str, Usage]: ...


# --------------------------------------------------------------------------- env

def load_env() -> None:
    """Load `.env` from the working directory (or a parent) without overriding real env vars.

    Set PIPELINE_SKIP_DOTENV=1 to disable (the test suite does).
    """
    if os.environ.get("PIPELINE_SKIP_DOTENV"):
        return
    from dotenv import find_dotenv, load_dotenv

    load_dotenv(find_dotenv(usecwd=True), override=False)


def enabled_providers() -> list[str]:
    """Real providers whose API key is set."""
    load_env()
    return [p for p in PROVIDERS if os.environ.get(ENV_KEYS[p], "").strip()]


def resolve_provider(provider: str | None = None, config: Config | None = None) -> str:
    cfg = config or load_config()
    return provider or os.environ.get("PIPELINE_PROVIDER") or cfg.provider


def resolve_model(provider: str, config: Config | None = None) -> str:
    cfg = config or load_config()
    if provider == cfg.provider:
        return cfg.model
    return DEFAULT_MODELS.get(provider, cfg.model)


def estimate_tokens(text: str) -> int:
    """Fallback token count when a provider reports no usage."""
    try:
        import tiktoken

        return len(tiktoken.get_encoding("cl100k_base").encode(text))
    except Exception:  # tiktoken missing or its encoding not downloadable
        return max(1, len(text) // 4)


# --------------------------------------------------------------------------- client

class ProviderClient:
    """One real provider. Groq and OpenAI use the OpenAI chat API; Gemini its native API."""

    def __init__(
        self,
        provider: str,
        api_key: str,
        model: str,
        *,
        timeout: float = 120.0,
        http: httpx.Client | None = None,
    ) -> None:
        if provider not in PROVIDERS:
            raise LLMConfigError(f"unknown provider {provider!r}; expected one of {PROVIDERS}")
        self.provider = provider
        self.model = model
        self._api_key = api_key
        self._http = http or httpx.Client(timeout=timeout)

    def __repr__(self) -> str:  # never show the key
        return f"ProviderClient(provider={self.provider!r}, model={self.model!r})"

    def chat(
        self,
        messages: list[Message],
        model: str | None = None,
        temperature: float = 0.7,
        json_mode: bool = False,
        *,
        agent: str | None = None,   # accepted for interface parity with MockLLM; unused
        step: str | None = None,
        max_tokens: int | None = None,   # cap on completion tokens (Baseline B)
    ) -> tuple[str, Usage]:
        model = model or self.model
        if self.provider == "gemini":
            url, headers, body = self._gemini_request(messages, model, temperature, json_mode)
            if max_tokens:
                body["generationConfig"]["maxOutputTokens"] = max_tokens
        else:
            url, headers, body = self._openai_request(messages, model, temperature, json_mode)
            if max_tokens:
                body["max_tokens"] = max_tokens

        try:
            resp = self._http.post(url, headers=headers, json=body)
        except httpx.HTTPError as e:  # connect/read errors, timeouts
            raise LLMTransportError(f"{self.provider}: {type(e).__name__}: {e}") from e

        if resp.status_code in _RETRYABLE_STATUS or resp.status_code >= 500:
            raise LLMTransportError(f"{self.provider}: HTTP {resp.status_code}", retry_after=_retry_after(resp))
        if resp.status_code == 400:
            try:
                err = resp.json().get("error", {})
            except ValueError:
                err = {}
            if err.get("code") == "json_validate_failed":
                raise LLMInvalidJSON(f"{self.provider}: provider rejected invalid JSON output",
                                     err.get("failed_generation") or "")
        if resp.status_code >= 400:
            raise LLMResponseError(f"{self.provider}: HTTP {resp.status_code}: {resp.text[:300]}")
        try:
            data = resp.json()
        except ValueError as e:
            raise LLMResponseError(f"{self.provider}: response is not JSON") from e

        if self.provider == "gemini":
            text, usage = self._parse_gemini(data)
        else:
            text, usage = self._parse_openai(data)
        if usage is None:
            prompt_text = "\n".join(m.get("content", "") for m in messages)
            usage = Usage(prompt_tokens=estimate_tokens(prompt_text),
                          completion_tokens=estimate_tokens(text), estimated=True)
        return text, usage

    # -- OpenAI-compatible (groq, openai)

    def _openai_request(self, messages, model, temperature, json_mode):
        body: dict[str, Any] = {"model": model, "messages": messages, "temperature": temperature}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self._api_key}"}
        return _OPENAI_COMPAT_URLS[self.provider], headers, body

    def _parse_openai(self, data: dict) -> tuple[str, Usage | None]:
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as e:
            raise LLMResponseError(f"{self.provider}: unexpected response shape") from e
        u = data.get("usage") or {}
        if "prompt_tokens" in u and "completion_tokens" in u:
            return text, Usage(prompt_tokens=u["prompt_tokens"], completion_tokens=u["completion_tokens"])
        return text, None

    # -- Gemini native

    def _gemini_request(self, messages, model, temperature, json_mode):
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        contents = [
            {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
            for m in messages if m["role"] != "system"
        ]
        gen: dict[str, Any] = {"temperature": temperature}
        if json_mode:
            gen["responseMimeType"] = "application/json"
        if GEMINI_THINKING_BUDGET is not None and "2.5" in model:
            gen["thinkingConfig"] = {"thinkingBudget": GEMINI_THINKING_BUDGET}
        body: dict[str, Any] = {"contents": contents, "generationConfig": gen}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        headers = {"x-goog-api-key": self._api_key}  # header, so the key never appears in URLs/logs
        return _GEMINI_URL.format(model=model), headers, body

    def _parse_gemini(self, data: dict) -> tuple[str, Usage | None]:
        try:
            parts = data["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts)
        except (KeyError, IndexError, TypeError) as e:
            reason = (data.get("promptFeedback") or {}).get("blockReason")
            raise LLMResponseError(f"gemini: no candidate text{f' (blocked: {reason})' if reason else ''}") from e
        u = data.get("usageMetadata") or {}
        if "promptTokenCount" in u:
            # Thinking models bill thoughtsTokenCount as output, reported apart from candidatesTokenCount.
            return text, Usage(prompt_tokens=u["promptTokenCount"],
                               completion_tokens=u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0))
        return text, None


# --------------------------------------------------------------------------- factory

def get_llm(
    provider: str | None = None,
    *,
    config: Config | None = None,
    model: str | None = None,
    **mock_kwargs: Any,
) -> LLM:
    """Build the LLM for `provider` (see module docstring for how it is resolved).

    `provider="mock"` returns a `MockLLM(**mock_kwargs)`.
    """
    cfg = config or load_config()
    provider = resolve_provider(provider, cfg)
    if provider == "mock":
        from pipeline.llm.mock import MockLLM

        return MockLLM(**mock_kwargs)
    if provider not in PROVIDERS:
        raise LLMConfigError(f"unknown provider {provider!r}; expected one of {PROVIDERS + ('mock',)}")
    load_env()
    key = os.environ.get(ENV_KEYS[provider], "").strip()
    if not key:
        raise LLMConfigError(f"{ENV_KEYS[provider]} is not set (add it to .env)")
    return ProviderClient(provider, key, model or resolve_model(provider, cfg))


def chat(
    messages: list[Message],
    model: str | None = None,
    temperature: float = 0.7,
    json_mode: bool = False,
    *,
    provider: str | None = None,
) -> tuple[str, Usage]:
    """One-off convenience call through `get_llm(provider)`."""
    return get_llm(provider).chat(messages, model=model, temperature=temperature, json_mode=json_mode)
