"""The six original post types must behave exactly as before the general-topic/RAG work."""

from __future__ import annotations

import json

import pytest

from golden_support import GOLDEN, OLD_TYPES, snapshot, static_snapshot


def _load(name: str):
    return json.loads((GOLDEN / f"{name}.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("post_type", OLD_TYPES)
def test_events_and_prompts_unchanged(post_type):
    got = json.loads(json.dumps(snapshot(post_type), sort_keys=True))
    want = _load(post_type)
    assert got["status"] == want["status"]
    assert got["events"] == want["events"]
    assert got["prompts"] == want["prompts"]


def test_static_views_unchanged():
    assert json.loads(json.dumps(static_snapshot(), sort_keys=True)) == _load("static")
