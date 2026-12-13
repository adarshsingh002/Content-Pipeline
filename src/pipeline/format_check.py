"""Deterministic per-type format checks (SPEC §4.3). No LLM involved.

`format_check(profile, draft)` returns concrete, human-readable issues ([] = clean).
The Editor prepends them to its issues and they force `verdict = "revise"` (§6.2).
"""

from __future__ import annotations

import re

from pipeline.post_types import PostTypeProfile
from pipeline.state import Draft, count_words

WORD_TOLERANCE = 0.10
CITATION_OPTIONAL = {"linkedin", "thread"}

_FENCE_RE = re.compile(r"^\s*(```|~~~)", re.M)
_FENCED_BLOCK_RE = re.compile(r"^\s*(```|~~~)[^\n]*\n.*?^\s*\1[^\n]*$", re.M | re.S)
_H2_RE = re.compile(r"^##[ \t]+(.+?)[ \t#]*$", re.M)           # exactly two hashes
_CITE_RE = re.compile(r"\[S\d+")
_POST_NUM_RE = re.compile(r"^(\d+)/(\d+)\s")
_INLINE_CODE_RE = re.compile(r"`[^`\n]*`")
_LATEX_RE = re.compile(r"\$\$|\\\(|\\\)|\\\[|\\\]|\\[A-Za-z]{2,}")      # $$, \( \) \[ \], \infty \min \times ...


def _strip_code(md: str) -> str:
    return _FENCED_BLOCK_RE.sub("", md)


def _norm_heading(h: str) -> str:
    h = re.sub(r"^\d+[.)]\s*", "", h.strip())          # "3. Complexity" -> "Complexity"
    return h.rstrip(":").strip().lower()


def format_check(profile: PostTypeProfile, draft: Draft | str) -> list[str]:
    md = draft.markdown if isinstance(draft, Draft) else draft
    issues: list[str] = []

    # 1. word count within the profile range ±10%
    lo, hi = profile.words
    n = count_words(md)
    if n < lo * (1 - WORD_TOLERANCE) or n > hi * (1 + WORD_TOLERANCE):
        issues.append(f"Length is {n} words; target is {lo}–{hi} words (±10%).")

    # 2. required ## sections present and in order (headings inside code ignored)
    if profile.sections:
        found = [_norm_heading(h) for h in _H2_RE.findall(_strip_code(md))]
        positions: list[tuple[str, int]] = []
        for sec in profile.sections:
            key = sec.lower()
            if key in found:
                positions.append((sec, found.index(key)))
            else:
                issues.append(f'Section "{sec}" is missing (expected a "## {sec}" heading).')
        order = [sec for sec, _ in sorted(positions, key=lambda t: t[1])]
        if order != [sec for sec, _ in positions]:
            issues.append("Sections are out of order; expected: " + " → ".join(profile.sections) + ".")

    # 3. code rule
    has_code = bool(_FENCE_RE.search(md))
    if profile.code == "required" and not has_code:
        issues.append("No fenced code block; this post type requires code.")
    elif profile.code == "none" and has_code:
        issues.append("Contains a fenced code block; this post type allows no code.")

    # 4. thread-style limits (any profile that declares them)
    if {"posts_min", "posts_max", "max_chars_per_post"} & profile.limits.keys():
        issues.extend(_thread_issues(profile, md))

    # 5. at least one [S#] citation
    if profile.id not in CITATION_OPTIONAL and not _CITE_RE.search(md):
        issues.append("No [S#] citations anywhere; cite sources inline on factual claims.")

    # 6. no LaTeX: the page renders Markdown only (code blocks and inline code may contain backslashes)
    prose = _INLINE_CODE_RE.sub("", _strip_code(md))
    found = list(dict.fromkeys(m.group(0) for m in _LATEX_RE.finditer(prose)))
    if found:
        issues.append("Contains LaTeX (" + ", ".join(found[:4]) + "); the page renders Markdown only. Use Unicode symbols "
                      "(∞ ≤ ≥ ≠ × → ≈) and put equations in `inline code`.")

    return issues


def _thread_issues(profile: PostTypeProfile, md: str) -> list[str]:
    posts = [p.strip() for p in re.split(r"\n\s*\n", md.strip()) if p.strip()]
    lim = profile.limits
    issues: list[str] = []

    pmin, pmax = lim.get("posts_min"), lim.get("posts_max")
    if (pmin is not None and len(posts) < pmin) or (pmax is not None and len(posts) > pmax):
        issues.append(f"Thread has {len(posts)} posts; expected {pmin}–{pmax} posts.")

    max_chars = lim.get("max_chars_per_post")
    if max_chars is not None:
        for k, post in enumerate(posts, start=1):
            if len(post) > max_chars:
                issues.append(f"Post {k} is {len(post)} characters; max is {max_chars}.")

    bad = []
    for k, post in enumerate(posts, start=1):
        m = _POST_NUM_RE.match(post)
        if not m or int(m.group(1)) != k or int(m.group(2)) != len(posts):
            bad.append(k)
    if bad:
        issues.append(f"Posts not numbered k/n (k/{len(posts)}): post " + ", ".join(map(str, bad)) + ".")
    return issues
