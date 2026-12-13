"""format_check (SPEC §4.3): one test per rule, plus the mock's canned drafts passing."""

from __future__ import annotations

import pytest

from pipeline.format_check import format_check
from pipeline.llm.mock import default_draft
from pipeline.post_types import all_profiles, get_profile
from pipeline.state import count_words

CPP = "```cpp\nint main() { return 0; }\n```"


def words(n: int, cite: str = " [S1]") -> str:
    """Exactly n words (the citation's 'S1' counts as one)."""
    return " ".join(["word"] * (n - 1)) + cite if cite else " ".join(["word"] * n)


def sectioned(pid: str, n_words: int, sections: list[str] | None = None, code: bool = True,
              cite: bool = True) -> str:
    p = get_profile(pid)
    secs = p.sections if sections is None else sections
    head = "\n\n".join(f"## {s}\n\n" + ("Text [S1]." if cite else "Text.") for s in secs)
    md = head + ("\n\n" + CPP if code else "")
    pad = n_words - count_words(md)
    assert pad > 0
    return md + "\n\n" + " ".join(["word"] * pad) + "\n"


def thread(n: int, *, numbering=None, long_post: int | None = None, post_len: int = 0) -> str:
    posts = []
    for k in range(1, n + 1):
        prefix = numbering(k, n) if numbering else f"{k}/{n} "
        body = " ".join(["idea"] * 20)
        post = prefix + body
        if long_post == k:
            post = (post + " " + "x" * 400)[:post_len]
        posts.append(post)
    return "\n\n".join(posts) + "\n"


# --------------------------------------------------------------------------- baseline

@pytest.mark.parametrize("profile", all_profiles(), ids=lambda p: p.id)
def test_mock_canned_drafts_pass(profile):
    assert format_check(profile, default_draft(profile, "segment tree")["markdown"]) == []


def test_clean_tutorial_passes():
    assert format_check(get_profile("tutorial"), sectioned("tutorial", 1200)) == []


# --------------------------------------------------------------------------- rule 1: words ±10%

@pytest.mark.parametrize("n,ok", [(809, False), (810, True), (1650, True), (1651, False)])
def test_word_count_tolerance_is_ten_percent(n, ok):
    issues = format_check(get_profile("tutorial"), sectioned("tutorial", n))
    flagged = [i for i in issues if "words" in i]
    assert (flagged == []) is ok, issues
    if not ok:
        assert str(n) in flagged[0] and "900–1500" in flagged[0]


# --------------------------------------------------------------------------- rule 2: sections

def test_missing_section_flagged():
    secs = [s for s in get_profile("tutorial").sections if s != "Complexity"]
    issues = format_check(get_profile("tutorial"), sectioned("tutorial", 1200, secs))
    assert any("Complexity" in i and "missing" in i.lower() for i in issues), issues


def test_out_of_order_section_flagged():
    secs = list(get_profile("cheatsheet").sections)
    secs[1], secs[3] = secs[3], secs[1]           # Core template <-> Complexity
    issues = format_check(get_profile("cheatsheet"), sectioned("cheatsheet", 450, secs))
    assert any("order" in i.lower() for i in issues), issues
    assert not any("missing" in i.lower() for i in issues)


def test_section_match_is_case_insensitive_and_level_two_only():
    p = get_profile("cheatsheet")
    md = sectioned("cheatsheet", 450, [s.upper() for s in p.sections])
    assert format_check(p, md) == []
    demoted = md.replace("## VARIANTS", "### VARIANTS")
    assert any("Variants" in i for i in format_check(p, demoted))


def test_headings_inside_code_blocks_do_not_count():
    p = get_profile("cheatsheet")
    secs = [s for s in p.sections if s != "Gotchas"]
    md = sectioned("cheatsheet", 450, secs).replace("int main()", "## Gotchas\nint main()")
    assert any("Gotchas" in i for i in format_check(p, md))


# --------------------------------------------------------------------------- rule 3: code

def test_required_code_missing_flagged():
    issues = format_check(get_profile("editorial"), sectioned("editorial", 800, code=False))
    assert any("code block" in i for i in issues), issues


def test_forbidden_code_present_flagged():
    md = words(220) + "\n\n" + CPP + "\n"
    issues = format_check(get_profile("linkedin"), md)
    assert any("code block" in i for i in issues), issues


def test_optional_code_either_way():
    p = get_profile("blog")
    assert format_check(p, sectioned("blog", 1000, code=True)) == []
    assert format_check(p, sectioned("blog", 1000, code=False)) == []


# --------------------------------------------------------------------------- rule 4: thread

def test_valid_thread_passes():
    assert format_check(get_profile("thread"), thread(7)) == []


@pytest.mark.parametrize("n", [4, 11])
def test_thread_post_count_out_of_range(n):
    issues = format_check(get_profile("thread"), thread(n))
    assert any("posts" in i and "5–10" in i for i in issues), issues


def test_thread_flags_281_char_post_but_not_280():
    p = get_profile("thread")
    over = thread(7, long_post=4, post_len=281)
    assert [i for i in format_check(p, over) if "Post 4" in i and "281" in i]
    assert format_check(p, thread(7, long_post=4, post_len=280)) == []


@pytest.mark.parametrize("numbering", [
    lambda k, n: "",                       # no numbering
    lambda k, n: f"{k}. ",                 # wrong style
    lambda k, n: f"{k}/{n + 1} ",          # wrong total
    lambda k, n: f"{(k % n) + 1}/{n} ",    # wrong sequence
])
def test_thread_numbering_flagged(numbering):
    issues = format_check(get_profile("thread"), thread(7, numbering=numbering))
    assert any("numbered" in i for i in issues), issues


# --------------------------------------------------------------------------- rule 5: citations

def test_missing_citation_flagged():
    issues = format_check(get_profile("tutorial"), sectioned("tutorial", 1200, cite=False))
    assert any("[S#]" in i for i in issues), issues


@pytest.mark.parametrize("pid,md", [("linkedin", words(220, cite="")), ("thread", thread(7))])
def test_citations_optional_for_linkedin_and_thread(pid, md):
    assert "[S" not in md
    assert format_check(get_profile(pid), md) == []


# --------------------------------------------------------------------------- LaTeX (the page renders Markdown only)

def _latex_issues(md: str) -> list[str]:
    return [i for i in format_check(get_profile("explainer"), md) if "LaTeX" in i]


@pytest.mark.parametrize("bad", [r"The cost is $O(n \log n)$ here.", r"Distance is $$\infty$$.", r"We need \(x \le y\).",
                                 r"Take \min over edges.", r"A weight of \times 2"])
def test_latex_in_prose_is_flagged(bad):
    assert _latex_issues(bad)


@pytest.mark.parametrize("fine", ["Costs $5 and $10 in total.", "Use `dist[A] = min(∞, 0 + 5) = 5` here.",
                                  "Distance is ∞ ≤ 5 × 2 → done ≈ 10.",
                                  "```cpp\nprintf(\"a\\n\"); // \\infty is fine in code\n```\n"])
def test_latex_free_text_and_code_are_not_flagged(fine):
    assert not _latex_issues(fine)


def test_the_message_names_the_offending_commands():
    msg = _latex_issues(r"Use \infty and \le here.")[0]
    assert r"\infty" in msg and r"\le" not in msg.replace(r"\infty", "") or r"\le" in msg
    assert "Unicode" in msg


def test_writer_prompt_carries_the_formatting_rules_for_every_type():
    from pipeline.agents.base import load_prompt

    system = load_prompt("writer")["system"]
    assert "NEVER use LaTeX" in system and "indent the bullets by 4 spaces" in system and "∞ ≤ ≥ ≠ × → ≈" in system
