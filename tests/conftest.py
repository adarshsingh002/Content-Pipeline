"""Test-wide guards: no API keys, no .env, no network."""

from __future__ import annotations

import socket

import pytest

from pipeline.llm.client import ENV_KEYS


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in [*ENV_KEYS.values(), "TAVILY_API_KEY", "PIPELINE_PROVIDER", "PIPELINE_CONFIG"]:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("PIPELINE_SKIP_DOTENV", "1")

    def _no_network(*args, **kwargs):
        raise RuntimeError("network access is disabled in tests")

    monkeypatch.setattr(socket.socket, "connect", _no_network)
    monkeypatch.setattr(socket.socket, "connect_ex", _no_network)
