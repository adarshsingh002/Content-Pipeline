from __future__ import annotations

import shutil

import pytest
from helpers import apply, make_deps
from test_editor import written
from test_writer import draft, researched, review

from pipeline.agents.editor import Editor
from pipeline.agents.fact_checker import FactChecker, compile_cpp, extract_cpp, target_draft
from pipeline.agents.writer import Writer
from pipeline.llm.mock import MockLLM
from pipeline.post_types import all_profiles, get_profile

GXX = shutil.which("g++")
needs_gxx = pytest.mark.skipif(GXX is None, reason="g++ not available")

GOOD_CPP = "```cpp\n#include <bits/stdc++.h>\nusing namespace std;\nint main(){ vector<long long> a(3); " \
           "cout << accumulate(a.begin(), a.end(), 0LL) << '\\n'; }\n```"
BROKEN_CPP = "```cpp\n#include <bits/stdc++.h>\nint main(){ int x = ; return y }\n```"


def claims(n_supported, n_unsupported=0, n_contradicted=0):
    c = [{"claim": f"s{i}", "status": "supported", "source_ids": ["S1"], "note": None} for i in range(n_supported)]
    c += [{"claim": f"u{i}", "status": "unsupported", "source_ids": [], "note": "missing"} for i in range(n_unsupported)]
    c += [{"claim": f"c{i}", "status": "contradicted", "source_ids": ["S2"], "note": "wrong"} for i in range(n_contradicted)]
    return {"checks": c}


def run_fc(state, *responses, cxx=None):
    llm = MockLLM(post_type=state.post_type, script={"fact_checker": list(responses)} if responses else None)
    deps, sink = make_deps(llm, post_type=state.post_type, cxx=cxx)
    return FactChecker(deps)(state), llm, sink


def with_markdown(state, md):
    d = state.drafts[-1].model_copy(update={"markdown": md})
    return state.model_copy(update={"drafts": [*state.drafts[:-1], d]})


# --------------------------------------------------------------------------- basics

@pytest.mark.parametrize("profile", all_profiles(), ids=lambda p: p.id)
def test_default_passes_every_type(profile):
    upd, _, sink = run_fc(written(profile.id))
    [r] = upd["fact_checks"]
    assert r.passed and r.support_rate == 1.0 and r.compile is None and r.draft_version == 1
    assert profile.fact_check.claims[0] <= len(r.checks) <= profile.fact_check.claims[1]
    assert "writer_mode" not in upd and "fact_fix_used" not in upd
    assert sink.names() == ["node_started", "call", "fact_check", "node_finished"]


@pytest.mark.parametrize("n_sup,passed", [(17, True), (16, False)])
def test_threshold_from_profile(n_sup, passed):
    s = written()                                               # tutorial: 10–20 claims, threshold 0.85
    upd, _, _ = run_fc(s, claims(n_sup, 20 - n_sup))
    r = upd["fact_checks"][0]
    assert r.support_rate == pytest.approx(n_sup / 20) and r.passed is passed


def test_lower_threshold_for_blog():
    upd, _, _ = run_fc(written("blog"), claims(8, 2))           # 0.80 >= 0.80
    assert upd["fact_checks"][0].passed


def test_contradicted_fails_even_above_threshold():
    upd, _, _ = run_fc(written(), claims(19, 0, 1))
    r = upd["fact_checks"][0]
    assert r.support_rate == 0.95 and not r.passed


def test_llm_support_rate_ignored():
    upd, _, _ = run_fc(written(), {**claims(5, 5), "support_rate": 1.0, "passed": True})
    r = upd["fact_checks"][0]
    assert r.support_rate == 0.5 and not r.passed


def test_failure_triggers_fact_fix_once():
    s = written()
    upd, _, _ = run_fc(s, claims(5, 5))
    assert upd["fact_fix_used"] is True and upd["writer_mode"] == "fact_fix"
    upd2, _, _ = run_fc(s.model_copy(update={"fact_fix_used": True}), claims(5, 5))
    assert "writer_mode" not in upd2 and "fact_fix_used" not in upd2


def test_claim_count_enforced():
    upd, llm, _ = run_fc(written(), claims(3), claims(30))
    assert len(llm.calls) == 2 and "at least 10" in llm.calls[1].messages[-1]["content"]
    assert len(upd["fact_checks"][0].checks) == 20


def test_supported_without_valid_source_becomes_unsupported():
    c = claims(10)
    c["checks"][0]["source_ids"] = ["S99"]
    c["checks"][1]["source_ids"] = ["S99", "S1", "S1"]
    upd, _, _ = run_fc(written(), c)
    checks = upd["fact_checks"][0].checks
    assert checks[0].status == "unsupported" and checks[0].source_ids == []
    assert checks[1].status == "supported" and checks[1].source_ids == ["S1"]


# --------------------------------------------------------------------------- which draft

def test_checks_best_not_last_and_fact_fix_when_present():
    s = written()
    best = draft(1, "BEST")
    s = s.model_copy(update=dict(drafts=[best, draft(2, "WORSE", "revision")],
                                 reviews=[review(1, 1, "i", 8.4), review(2, 2, "j", 7.0)]))
    assert target_draft(s).version == 1
    upd, llm, _ = run_fc(s)
    assert upd["fact_checks"][0].draft_version == 1 and "BEST" in llm.calls[0].prompt and "WORSE" not in llm.calls[0].prompt
    s2 = s.model_copy(update={"drafts": [*s.drafts, draft(3, "FIXED", "fact_fix")]})
    assert target_draft(s2).version == 3


# --------------------------------------------------------------------------- compile

def test_extract_cpp_blocks():
    md = f"x\n{GOOD_CPP}\n```python\nprint(1)\n```\n```c++\nint f();\n```\n"
    assert len(extract_cpp(md)) == 2


def test_compile_skipped_without_code_or_compiler():
    assert compile_cpp([], "g++").ok is None
    assert compile_cpp(["int main(){}"], None).ok is None


@needs_gxx
def test_good_cpp_compiles_with_bits_header():
    assert compile_cpp(extract_cpp(GOOD_CPP), GXX).ok is True


@needs_gxx
def test_broken_cpp_fails_fact_check():
    s = with_markdown(written(), written().drafts[0].markdown.split("```cpp")[0] + BROKEN_CPP + "\n")
    upd, _, _ = run_fc(s, claims(20), cxx="auto")
    r = upd["fact_checks"][0]
    assert r.compile is False and not r.passed
    last = r.checks[-1]
    assert (last.claim, last.status) == ("code compiles", "contradicted") and "error" in last.note
    assert "/tmp" not in last.note and "factcheck-" not in last.note
    assert upd["writer_mode"] == "fact_fix"


@needs_gxx
def test_mock_tutorial_code_compiles():
    upd, _, _ = run_fc(written(), cxx="auto")
    assert upd["fact_checks"][0].compile is True and upd["fact_checks"][0].passed


# --------------------------------------------------------------------------- §14 context control

def test_only_fact_checker_sees_source_content():
    s = researched()
    marker = "CONTENT-ONLY-MARKER-4242"
    s = s.model_copy(update={"research": s.research.model_copy(update={"sources": [
        src.model_copy(update={"content": f"{marker} {src.content}"}) for src in s.research.sources]})})

    wdeps, _ = make_deps()
    s = apply(s, Writer(wdeps)(s))
    edeps, _ = make_deps()
    s = apply(s, Editor(edeps)(s))
    fdeps, _ = make_deps()
    FactChecker(fdeps)(s)

    assert marker not in wdeps.llm.calls[0].prompt
    assert marker not in edeps.llm.calls[0].prompt
    fc_prompt = fdeps.llm.calls[0].prompt
    assert marker in fc_prompt
    assert "ZEBRA-BRIEF-7731" not in fc_prompt                  # no user context
    assert "<user_context>\n" not in fc_prompt
    assert get_profile("tutorial").editor_rubric[:30] not in fc_prompt


# --------------------------------------------------------------------------- token limits

def _src_blocks(llm):
    return llm.calls_for("fact_checker")[0].messages[1]["content"]


def test_fact_checker_sees_only_cited_sources_and_capped_text():
    s = written()
    big = [src.model_copy(update={"content": "WORD " * 1000}) for src in s.research.sources]
    s = s.model_copy(update={"research": s.research.model_copy(update={"sources": big})})
    s = with_markdown(s, "A claim [S2]. Another claim [S1, S3].\n")
    _, llm, _ = run_fc(s)
    prompt = _src_blocks(llm)
    assert "[S1]" in prompt and "[S2]" in prompt and "[S3]" in prompt and "[S4]" not in prompt
    assert prompt.count("WORD") <= 3 * 400 + 10                     # 2000 chars per source, not 5000


def test_fact_checker_shows_everything_when_the_draft_cites_nothing_or_filter_is_off():
    s = with_markdown(written(), "No citations at all.\n")
    _, llm, _ = run_fc(s)
    assert all(f"[S{i}]" in _src_blocks(llm) for i in range(1, len(s.research.sources) + 1))


def test_supported_claim_with_valid_evidence_preserved():
    s = written()
    excerpt = s.research.sources[0].content[:30].strip()
    checks = [
        {"claim": f"c{i}", "status": "supported", "source_ids": ["S1"], "note": None, "evidence": excerpt}
        for i in range(10)
    ]
    upd, _, _ = run_fc(s, {"checks": checks})
    report = upd["fact_checks"][0]
    assert report.passed is True
    assert all(c.status == "supported" and c.evidence == excerpt for c in report.checks)


def test_supported_claim_with_fabricated_evidence_downgraded():
    s = written()
    checks = [
        {"claim": "real", "status": "supported", "source_ids": ["S1"], "note": None,
         "evidence": s.research.sources[0].content[:25].strip()},
        *[{"claim": f"fake{i}", "status": "supported", "source_ids": ["S1"], "note": None,
           "evidence": "THIS TEXT DOES NOT EXIST IN ANY SOURCE"} for i in range(9)],
    ]
    upd, _, _ = run_fc(s, {"checks": checks})
    report = upd["fact_checks"][0]
    assert report.checks[0].status == "supported"
    for c in report.checks[1:]:
        assert c.status == "unsupported"
        assert c.evidence is None
        assert "cited evidence not found in source" in (c.note or "")


def test_supported_claim_with_uncited_source_evidence_downgraded():
    s = written()
    s2_excerpt = s.research.sources[1].content[:25].strip()
    checks = [
        {"claim": "real", "status": "supported", "source_ids": ["S1"], "note": None,
         "evidence": s.research.sources[0].content[:25].strip()},
        *[{"claim": f"wrong_src{i}", "status": "supported", "source_ids": ["S1"], "note": None,
           "evidence": s2_excerpt} for i in range(9)],
    ]
    upd, _, _ = run_fc(s, {"checks": checks})
    report = upd["fact_checks"][0]
    assert report.checks[0].status == "supported"
    for c in report.checks[1:]:
        assert c.status == "unsupported"
        assert c.evidence is None
        assert "cited evidence not found in source" in (c.note or "")
