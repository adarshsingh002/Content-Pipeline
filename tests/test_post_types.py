from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from pipeline.post_types import (
    DEFAULT_PATH, FRONTEND_FIELDS, PostTypeProfile, get_profile, load_post_types,
)

INDEX_HTML = (Path(__file__).resolve().parents[1] / "web" / "index.html").read_text(encoding="utf-8")

# SPEC §4.2: id -> (words, code, context_required, min_chars, sections, (n_queries, max_sources), claims, threshold)
SPEC_TABLE = {
    "tutorial": ((900, 1500), "required", False, 0,
                 ["Intuition", "Formal idea", "Algorithm", "Complexity", "Implementation",
                  "Worked example", "Common pitfalls", "Practice problems"], (6, 8), (10, 20), 0.85),
    "editorial": ((600, 1000), "required", True, 20,
                  ["Problem summary", "Key observation", "Approach", "Why it works", "Complexity",
                   "Implementation"], (4, 6), (8, 15), 0.85),
    "cheatsheet": ((300, 600), "required", False, 0,
                   ["When to use", "Core template", "Variants", "Complexity", "Gotchas"], (4, 6), (8, 15), 0.85),
    "blog": ((800, 1200), "optional", False, 0,
             ["Hook", "Background", "The idea", "An example", "Takeaways"], (5, 8), (8, 15), 0.80),
    "linkedin": ((150, 300), "none", True, 20, [], (2, 4), (3, 6), 0.80),
    "thread": ((120, 450), "none", False, 0, [], (3, 5), (4, 8), 0.80),
}


@pytest.fixture(scope="module")
def profiles() -> dict[str, PostTypeProfile]:
    return load_post_types()


def test_all_profiles_load_in_order(profiles):
    # the six original profiles first and unchanged; the general-topic ones are appended after them
    assert list(profiles) == ["tutorial", "editorial", "cheatsheet", "blog", "linkedin", "thread",
                              "explainer", "biography", "news_brief", "report"]
    assert all(isinstance(p, PostTypeProfile) for p in profiles.values())


@pytest.mark.parametrize("pid", list(SPEC_TABLE))
def test_profile_matches_spec_table(profiles, pid):
    words, code, ctx_req, min_chars, sections, (nq, ms), claims, threshold = SPEC_TABLE[pid]
    p = profiles[pid]
    assert p.words == words
    assert p.code == code
    assert p.context.required is ctx_req
    assert p.context.min_chars == min_chars
    assert p.sections == sections
    assert (p.research.n_queries, p.research.max_sources) == (nq, ms)
    assert p.fact_check.claims == claims
    assert p.fact_check.threshold == pytest.approx(threshold)
    assert p.editor_rubric.strip() and p.writer_guidance.strip()


def test_thread_limits(profiles):
    assert profiles["thread"].limits == {"max_chars_per_post": 280, "posts_min": 5, "posts_max": 10}


@pytest.mark.parametrize("pid", list(SPEC_TABLE))
def test_ui_fields_copied_verbatim_from_frontend(profiles, pid):
    """blurb/tag/audiences/context/examples must equal DEFAULT_POST_TYPES in web/index.html."""
    p = profiles[pid]
    js = lambda s: json.dumps(s, ensure_ascii=False)  # JS double-quoted string literal  # noqa: E731
    start = INDEX_HTML.index(f'id:"{pid}"')
    end = INDEX_HTML.find("{ id:", start + 1)
    block = INDEX_HTML[start:end if end != -1 else INDEX_HTML.index("];", start)]
    assert f"label:{js(p.label)}" in block
    assert f"tag:{js(p.tag)}" in block
    assert f"blurb:{js(p.blurb)}" in block
    assert f"audiences:[{','.join(js(a) for a in p.audiences)}]" in block
    assert f"examples:[{','.join(js(e) for e in p.examples)}]" in block
    assert f"label:{js(p.context.label)}, required:{str(p.context.required).lower()}" in block
    assert f"placeholder:{js(p.context.placeholder)}" in block


def test_frontend_view_has_exactly_the_frontend_fields(profiles):
    view = profiles["thread"].frontend_view()
    assert set(view) == set(FRONTEND_FIELDS)
    assert view["words"] == [120, 450]
    assert set(view["context"]) == {"label", "required", "placeholder", "min_chars"}
    json.dumps(view)  # serialisable


def test_get_profile_unknown_raises():
    assert get_profile("tutorial").id == "tutorial"
    with pytest.raises(KeyError):
        get_profile("haiku")


def _raw() -> list[dict]:
    return yaml.safe_load(DEFAULT_PATH.read_text(encoding="utf-8"))


@pytest.mark.parametrize("mutate", [
    lambda d: d.update(words=[1500, 900]),
    lambda d: d.update(code="sometimes"),
    lambda d: d["context"].update(required=True, min_chars=0),
    lambda d: d["fact_check"].update(threshold=1.5),
    lambda d: d["fact_check"].update(claims=[20, 10]),
    lambda d: d.update(audiences=[]),
    lambda d: d.update(sections=["Intro", "intro"]),
    lambda d: d.pop("editor_rubric"),
])
def test_invalid_profiles_rejected(mutate):
    data = _raw()[0]
    mutate(data)
    with pytest.raises(ValidationError):
        PostTypeProfile.model_validate(data)


def test_duplicate_ids_rejected(tmp_path):
    raw = _raw()
    (tmp_path / "pt.yaml").write_text(yaml.safe_dump(raw + [raw[0]]), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_post_types(tmp_path / "pt.yaml")
