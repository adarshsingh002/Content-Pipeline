"""Scriptable, offline MockLLM (SPEC §14).

    llm = MockLLM(script={"editor": [REVISE, REVISE, APPROVE], "fact_checker": [FAIL, PASS]},
                  post_type="tutorial", topic="segment tree")
    text, usage = llm.chat(messages, json_mode=True, agent="editor")

Callers say who is calling with `agent=` (and optionally `step=`, e.g. the Researcher's
"queries" and "notes" calls). For each call the mock checks, in order:

1. the script under "agent.step" (only when `step` is given), then under "agent".
   Entries are used once each, in order. An entry can be:
   - `str`: returned as-is;
   - `dict` / `list` / pydantic model: returned as JSON;
   - an exception instance or class: raised (for transport/agent-error tests);
   - a callable `(messages) -> entry`: called, and its result handled as above.
2. When that script is missing or used up: the deterministic default response for
   (`agent`, `step`, `post_type`), or `MockScriptExhausted` if `strict=True`.

Default responses are a happy path: research notes citing S1..S4, a draft that fits the
profile (word range, sections in order, code rule, `[S#]` citations, thread limits), an
editor approval with all scores 9, and a fact-check where every claim is supported.

The JSON shapes of the defaults are provisional until build step 4 defines each agent's
LLM output model. Keep the two in sync.

Every call is recorded in `calls` (agent, step, messages, response) so tests can check
what each agent was shown.
"""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from typing import Any

from pydantic import BaseModel

from pipeline.llm.client import Message, Usage
from pipeline.post_types import PostTypeProfile, get_profile
from pipeline.state import count_words

ScriptEntry = Any  # str | dict | list | BaseModel | BaseException | type[BaseException] | Callable


class MockScriptExhausted(RuntimeError):
    """A strict MockLLM was called more times than its script allows."""


class MockCall(BaseModel):
    agent: str | None
    step: str | None
    messages: list[Message]
    model: str
    temperature: float
    json_mode: bool
    max_tokens: int | None = None
    response: str | None          # None when the entry raised
    error: str | None = None
    scripted: bool                # False = default response

    @property
    def prompt(self) -> str:
        return "\n\n".join(m["content"] for m in self.messages)


class MockLLM:
    provider = "mock"

    def __init__(
        self,
        script: dict[str, list[ScriptEntry]] | None = None,
        *,
        post_type: str = "tutorial",
        topic: str = "the technique",
        strict: bool = False,
        latency_s: float = 0.0,
        model: str = "mock-1",
    ) -> None:
        self.script: dict[str, list[ScriptEntry]] = {k: list(v) for k, v in (script or {}).items()}
        self.profile: PostTypeProfile = get_profile(post_type)
        self.topic = topic
        self.strict = strict
        self.latency_s = latency_s
        self.model = model
        self.calls: list[MockCall] = []
        self._cursor: dict[str, int] = defaultdict(int)
        self._default_count: dict[str, int] = defaultdict(int)

    # ------------------------------------------------------------------ public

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
    ) -> tuple[str, Usage]:
        if self.latency_s:
            time.sleep(self.latency_s)
        record = dict(agent=agent, step=step, messages=[dict(m) for m in messages],
                      model=model or self.model, temperature=temperature, json_mode=json_mode,
                      max_tokens=max_tokens)

        entry, scripted = self._next_entry(agent, step)
        try:
            text = self._materialise(entry, messages)
        except BaseException as e:
            self.calls.append(MockCall(**record, response=None, error=repr(e), scripted=scripted))
            raise
        self.calls.append(MockCall(**record, response=text, scripted=scripted))

        prompt_chars = sum(len(m.get("content", "")) for m in messages)
        usage = Usage(prompt_tokens=prompt_chars // 4 + 1, completion_tokens=len(text) // 4 + 1)
        return text, usage

    def calls_for(self, agent: str, step: str | None = None) -> list[MockCall]:
        return [c for c in self.calls if c.agent == agent and (step is None or c.step == step)]

    def remaining(self, key: str) -> int:
        """Unused scripted entries for `key` ("agent" or "agent.step")."""
        return len(self.script.get(key, [])) - self._cursor[key]

    # ------------------------------------------------------------------ script

    def _next_entry(self, agent: str | None, step: str | None) -> tuple[ScriptEntry, bool]:
        keys = ([f"{agent}.{step}"] if agent and step else []) + ([agent] if agent else [])
        for key in keys:
            if key in self.script and self._cursor[key] < len(self.script[key]):
                entry = self.script[key][self._cursor[key]]
                self._cursor[key] += 1
                return entry, True
        if self.strict:
            raise MockScriptExhausted(f"no scripted response left for agent={agent!r} step={step!r}")
        return (lambda messages: self._default(agent, step, messages)), False

    def _materialise(self, entry: ScriptEntry, messages: list[Message]) -> str:
        if isinstance(entry, BaseException):
            raise entry
        if isinstance(entry, type) and issubclass(entry, BaseException):
            raise entry("scripted failure")
        if callable(entry) and not isinstance(entry, (str, dict, list, BaseModel)):
            return self._materialise(entry(messages), messages)
        if isinstance(entry, str):
            return entry
        if isinstance(entry, BaseModel):
            return entry.model_dump_json()
        if isinstance(entry, (dict, list)):
            return json.dumps(entry, ensure_ascii=False)
        raise TypeError(f"unsupported script entry type: {type(entry).__name__}")

    # ------------------------------------------------------------------ defaults

    def _default(self, agent: str | None, step: str | None, messages: list[Message] | None = None) -> Any:
        if agent == "researcher":
            if step is None:  # no step given: alternate queries, notes, queries, ...
                n = self._default_count["researcher"]
                self._default_count["researcher"] += 1
                step = "queries" if n % 2 == 0 else "notes"
            return default_queries(self.profile, self.topic) if step == "queries" \
                else default_research_notes(self.profile, self.topic)
        if agent == "writer":
            return default_draft(self.profile, self.topic)
        if agent == "editor":
            return default_review()
        if agent == "fact_checker":
            return default_fact_check(self.profile, self.topic)
        if agent in ("baseline_a", "baseline_b"):
            return default_baseline(self.profile, self.topic, token_matched=agent == "baseline_b")
        if agent == "judge":
            return default_judge(messages or [])
        raise MockScriptExhausted(f"no default response for agent={agent!r}; script one")


# =========================================================================== defaults
# Pure functions of (profile, topic), so they are deterministic and usable in tests.

_QUERY_SUFFIXES = ["tutorial", "time complexity", "implementation", "example problems",
                   "common mistakes", "proof of correctness"]


def default_queries(profile: PostTypeProfile, topic: str) -> dict[str, Any]:
    n = profile.research.n_queries
    angles = profile.research.angles
    if angles:                      # planning profiles: angles first, then one query per angle (cycling)
        return {"angles": list(angles),
                "queries": [f"{topic} {angles[i % len(angles)]}" + ("" if i < len(angles) else f" overview {i // len(angles)}")
                            for i in range(n)]}
    return {"queries": [f"{topic} {_QUERY_SUFFIXES[i % len(_QUERY_SUFFIXES)]}" for i in range(n)]}


def _general_notes(profile: PostTypeProfile, topic: str) -> dict[str, Any]:
    return {
        "key_points": [
            f"{topic} began with a documented sequence of decisions and events [S1]",
            f"Supporters of {topic} cite measurable results, and the source attributes them to named bodies [S2]",
            f"Critics of {topic} raise specific objections, attributed in the source [S3]",
            f"Official figures on {topic} are given with dates [S1, S4]",
            f"Independent estimates differ from official figures on {topic} [S3, S4]",
            f"The outcome of {topic} is assessed differently by different sources [S2, S3]",
        ],
        "subtopics": list(profile.sections),
        "examples": [f"A dated event in {topic} [S1]", f"A second dated event in {topic} [S2]",
                     f"A third documented case in {topic} [S3]"],
        "complexity_facts": [f"A headline figure for {topic}, as published [S4]"],
        "pitfalls": [f"A disputed point about {topic}: sources disagree on its cause [S3]"],
    }


def default_research_notes(profile: PostTypeProfile, topic: str) -> dict[str, Any]:
    if profile.general:
        return _general_notes(profile, topic)
    light = profile.id in ("linkedin", "thread")
    return {
        "key_points": [
            f"Standard construction of {topic} and when it applies [S1]",
            f"Formal definition and the invariant {topic} maintains [S2]",
            f"Typical time and memory cost of {topic} [S1, S3]",
            f"Two canonical practice problems for {topic} [S3, S4]",
            f"The most frequent implementation bug and how to avoid it [S4]",
            f"Proof sketch of correctness [S2]",
        ],
        "subtopics": list(profile.sections) or ["hook", "insight", "takeaway"],
        "examples": [f"Classic practice problem on {topic} [S3]", f"Small worked input traced by hand [S1]"],
        "complexity_facts": [] if light else [f"Each query on {topic} runs in O(log n) [S1]",
                                              "Building the structure takes O(n) [S1]"],
        "pitfalls": [f"Off-by-one errors in inclusive vs exclusive bounds [S4]",
                     "Overflow when sums exceed 32-bit range [S4]"],
    }


def default_review() -> dict[str, Any]:
    return {
        "scores": {"accuracy": 9, "depth": 9, "clarity": 9, "structure": 9, "density": 9},
        "verdict": "approve",
        "issues": [],
        # Always present: the Editor ignores it on round 1 and fixes `total` itself on later rounds.
        "resolved_previous": {"resolved": 0, "total": 0},
    }


def default_fact_check(profile: PostTypeProfile, topic: str) -> dict[str, Any]:
    n = profile.fact_check.claims[0]
    return {"checks": [
        {"claim": f"Claim {i + 1} about {topic} stated in the draft", "status": "supported",
         "source_ids": [f"S{i % 4 + 1}"], "note": None}
        for i in range(n)
    ]}


_FILLER = [
    "{T} rests on one invariant that every operation preserves, and that invariant is what makes the analysis work [S{n}].",
    "Tracing it on a tiny input by hand is the fastest way to see why each step is needed [S{n}].",
    "The standard references agree on the construction and differ only in how they index the array [S{n}].",
    "Most wrong answers come from boundary handling rather than from the core idea [S{n}].",
    "Once the invariant is clear, the code follows almost line by line from the definition [S{n}].",
    "Contest problems usually hide {t} behind a story, so the skill is recognising the pattern [S{n}].",
]

_CPP = """```cpp
#include <bits/stdc++.h>
using namespace std;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    int n, q;
    cin >> n >> q;
    vector<long long> a(n);
    for (auto &x : a) cin >> x;
    while (q--) {
        int l, r;
        cin >> l >> r;
        cout << accumulate(a.begin() + l, a.begin() + r + 1, 0LL) << '\\n';
    }
    return 0;
}
```"""

_COMPLEXITY_TABLE = """| Operation | Time | Space |
|---|---|---|
| Build | O(n) | O(n) |
| Query | O(log n) | O(1) |
| Update | O(log n) | O(1) |"""


def _title(profile: PostTypeProfile, topic: str) -> str:
    t = topic[:1].upper() + topic[1:]
    suffix = {"cheatsheet": " — cheat sheet", "editorial": " — editorial"}.get(profile.id, "")
    return t + suffix


_FILLER_GENERAL = [
    "According to [S{n}], {t} developed over several years and was shaped by decisions taken at specific moments.",
    "Supporters argue that {t} produced measurable benefits, while critics point to costs and unintended effects [S{n}].",
    "The sources give dates and figures for {t}, and where they differ the difference is noted rather than hidden [S{n}].",
    "One source describes {t} as a turning point, another as a continuation of earlier trends [S{n}].",
    "Reporting on {t} agrees on the main sequence of events but not on how much each factor mattered [S{n}].",
    "Official figures on {t} are cited as published, and independent estimates are labelled as such [S{n}].",
]


def _sentence(i: int, topic: str, general: bool = False) -> str:
    pool = _FILLER_GENERAL if general else _FILLER
    return pool[i % len(pool)].format(T=topic[:1].upper() + topic[1:], t=topic, n=i % 4 + 1)


def default_draft(profile: PostTypeProfile, topic: str) -> dict[str, Any]:
    """A draft that satisfies the profile's format rules (§4.3)."""
    title = _title(profile, topic)
    if profile.id == "thread":
        return {"title": title, "markdown": _thread(profile, topic)}
    if profile.id == "linkedin" or not profile.sections:
        return {"title": title, "markdown": _free_form(profile, topic)}
    return {"title": title, "markdown": _sectioned(profile, topic, title)}


def _sectioned(profile: PostTypeProfile, topic: str, title: str) -> str:
    lo, hi = profile.words
    target = (lo + hi) // 2
    code_done = False
    fixed: list[str] = []          # per-section fixed content (code, tables)
    for sec in profile.sections:
        s = sec.lower()
        if profile.code == "required" and not code_done and ("implementation" in s or "template" in s):
            fixed.append(_CPP)
            code_done = True
        elif "complexity" in s:
            fixed.append(_COMPLEXITY_TABLE)
        else:
            fixed.append("")
    if profile.code == "required" and not code_done:  # no obvious section: put code in the last one
        fixed[-1] = (fixed[-1] + "\n\n" + _CPP).strip()

    prose: list[list[str]] = [[_sentence(i, topic, profile.general)] for i in range(len(profile.sections))]

    def render() -> str:
        parts = [f"# {title}"]
        for sec, body, extra in zip(profile.sections, prose, fixed):
            parts.append(f"## {sec}")
            parts.append(" ".join(body))
            if extra:
                parts.append(extra)
        return "\n\n".join(parts) + "\n"

    k = len(profile.sections)
    while count_words(render()) < target:
        prose[k % len(prose)].append(_sentence(k, topic, profile.general))
        k += 1
    return render()


def _free_form(profile: PostTypeProfile, topic: str) -> str:
    lo, hi = profile.words
    target = (lo + hi) // 2
    T = topic[:1].upper() + topic[1:]
    hook = f"**{T}: one thing I learned the hard way.**"
    paras: list[list[str]] = [[_sentence(i, topic, profile.general)] for i in range(3)]
    close = "What would you add? #algorithms #competitiveprogramming"

    def render() -> str:
        return "\n\n".join([hook, *(" ".join(p) for p in paras), close]) + "\n"

    k = 3
    while count_words(render()) < target:
        paras[k % 3].append(_sentence(k, topic, profile.general))
        k += 1
    return render()


def _thread(profile: PostTypeProfile, topic: str) -> str:
    lo_posts = profile.limits.get("posts_min", 5)
    hi_posts = profile.limits.get("posts_max", 10)
    max_chars = profile.limits.get("max_chars_per_post", 280)
    n = min(max(7, lo_posts), hi_posts)
    T = topic[:1].upper() + topic[1:]
    bodies = [f"{T}, explained in {n} posts. By the end you will know when to reach for it and how to code it. 🧵"]
    for i in range(1, n - 1):
        bodies.append(_sentence(i, topic, profile.general) + " " + _sentence(i + 3, topic, profile.general))
    bodies.append("That's the whole idea. Bookmark this for your next contest and try one practice problem today.")

    posts = []
    for i, body in enumerate(bodies, start=1):
        prefix = f"{i}/{n} "
        if len(prefix) + len(body) > max_chars:  # keep whole sentences that fit
            kept = ""
            for sent in body.split(". "):
                cand = (kept + ". " + sent) if kept else sent
                if len(prefix) + len(cand) + 1 > max_chars:
                    break
                kept = cand
            body = kept.rstrip(".") + "."
        posts.append(prefix + body)
    return "\n\n".join(posts) + "\n"


def default_baseline(profile: PostTypeProfile, topic: str, *, token_matched: bool = False) -> str:
    """A plain-markdown single-prompt article: same structure, but no citations and thinner prose."""
    md = default_draft(profile, topic)["markdown"]
    md = re.sub(r" ?\[S\d+(?:, ?S\d+)*\]", "", md)
    keep = md.split("\n\n")
    md = "\n\n".join(keep[: max(4, int(len(keep) * (0.8 if token_matched else 0.6)))]) + "\n"
    if token_matched:
        return ("## PLAN\n\n- cover the core idea\n\n## DRAFT\n\n(first draft)\n\n## REVIEW\n\n- tighten\n\n"
                "===FINAL===\n\n" + md)
    return md


_ARTICLE_RE = re.compile(r"<article_(\d)>\n(.*?)\n</article_\1>", re.S)


def _heuristic_score(md: str) -> int:
    score = 3 + min(3, md.count("\n## ") // 3) + (1 if "```" in md else 0) + min(2, len(re.findall(r"\[S\d", md)) // 5)
    return max(1, min(10, score + (1 if count_words(md) > 900 else 0)))


def default_judge(messages: list[Message]) -> dict[str, Any]:
    """Order-independent mock judge: scores each article from its structure, citations and code."""
    text = messages[-1]["content"] if messages else ""
    arts = {k: v for k, v in _ARTICLE_RE.findall(text)}
    s1, s2 = _heuristic_score(arts.get("1", "")), _heuristic_score(arts.get("2", ""))
    crit = ("accuracy", "depth", "clarity", "structure", "density")
    winner = "1" if s1 > s2 else "2" if s2 > s1 else "tie"
    return {"article_1": {c: s1 for c in crit}, "article_2": {c: s2 for c in crit},
            "winner": winner, "reason": "mock heuristic"}


__all__ = ["MockLLM", "MockCall", "MockScriptExhausted", "default_queries", "default_research_notes",
           "default_draft", "default_review", "default_fact_check", "default_baseline", "default_judge"]
