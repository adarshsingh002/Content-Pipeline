"""Post-type profiles (SPEC §4.1) and their loader."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, model_validator

DEFAULT_PATH = Path(__file__).resolve().parent / "post_types.yaml"

# Fields the frontend reads; `GET /api/post-types` returns exactly these (§4.1).
NEUTRAL_MIN_THRESHOLD = 0.85            # the tutorial's threshold

FRONTEND_FIELDS = ("id", "label", "blurb", "tag", "words", "code", "sections",
                   "audiences", "context", "examples")


class ContextSpec(BaseModel):
    label: str
    required: bool
    placeholder: str
    min_chars: int = 0

    @model_validator(mode="after")
    def _required_has_minimum(self) -> ContextSpec:
        if self.min_chars < 0:
            raise ValueError("context.min_chars must be >= 0")
        if self.required and self.min_chars < 1:
            raise ValueError("a required context needs min_chars >= 1")
        return self


class ResearchRequires(BaseModel):
    """What the research notes MUST contain for this post type (checked in code, fed back to the LLM)."""

    complexity_facts: bool = False
    min_examples: int = 0
    pitfalls: bool = False
    noun: str = "examples or practice problems"      # how the examples requirement is worded
    complexity_noun: str = "complexity fact"
    pitfalls_noun: str = "pitfall"

    @model_validator(mode="after")
    def _non_negative(self) -> ResearchRequires:
        if self.min_examples < 0:
            raise ValueError("research.requires.min_examples must be >= 0")
        return self

    def describe(self) -> str:
        parts = []
        if self.complexity_facts:
            parts.append(f"at least one {self.complexity_noun}")
        if self.min_examples:
            parts.append(f"at least {self.min_examples} {self.noun}")
        if self.pitfalls:
            parts.append(f"at least one {self.pitfalls_noun}")
        if not parts:
            return ""
        text = parts[0] if len(parts) == 1 else (" and ".join(parts) if len(parts) == 2
                                                  else ", ".join(parts[:-1]) + ", and " + parts[-1])
        return f"- This post type REQUIRES: {text}."


class ResearchWording(BaseModel):
    """Optional per-profile wording for the researcher prompts. Unset = the original technical wording."""

    coverage: str | None = None               # what the search queries together must cover
    examples_rule: str | None = None
    complexity_rule: str | None = None
    pitfalls_rule: str | None = None
    key_point_example: str | None = None


class ResearchSpec(BaseModel):
    n_queries: int
    max_sources: int
    requires: ResearchRequires | None = None  # None = legacy: derived from `code` (see PostTypeProfile)
    angles: list[str] = []                    # angles the planning step should consider; non-empty = plan first
    wording: ResearchWording = ResearchWording()

    @model_validator(mode="after")
    def _positive(self) -> ResearchSpec:
        if self.n_queries < 1 or self.max_sources < 1:
            raise ValueError("research.n_queries and research.max_sources must be >= 1")
        return self


class FactCheckSpec(BaseModel):
    claims: tuple[int, int]
    threshold: float

    @model_validator(mode="after")
    def _ranges(self) -> FactCheckSpec:
        lo, hi = self.claims
        if not 1 <= lo <= hi:
            raise ValueError(f"fact_check.claims must satisfy 1 <= lo <= hi, got {self.claims}")
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError(f"fact_check.threshold must be in [0, 1], got {self.threshold}")
        return self


class PostTypeProfile(BaseModel):
    id: str                                   # "tutorial", "editorial", ...
    label: str
    blurb: str
    tag: str                                  # short UI tag, e.g. "900–1500 words · C++"
    words: tuple[int, int]                    # target word range
    code: Literal["required", "optional", "none"]
    sections: list[str]                       # required section headings, in order ([] for linkedin/thread)
    audiences: list[str]                      # first is the default
    context: ContextSpec                      # label, required: bool, placeholder, min_chars
    examples: list[str]                       # example topics for the UI
    research: ResearchSpec                    # n_queries (int), max_sources (int)
    fact_check: FactCheckSpec                 # claims: tuple[int,int], threshold: float
    editor_rubric: str                        # type-specific guidance appended to editor prompt
    writer_guidance: str                      # type-specific guidance appended to writer prompt
    limits: dict[str, int] = {}               # e.g. {"max_chars_per_post": 280, "posts_min": 5, "posts_max": 10}
    # --- optional, topic-neutral extensions. Unset = the original competitive-programming behaviour,
    # --- so the six original profiles need no changes.
    emotions: bool = False                    # offers the six-emotion control (see emotions.py)
    general: bool = False                     # True = domain-neutral wording in prompts (any topic)
    code_note: str | None = None              # what code the Writer must write when code == "required"
    neutrality: bool = False                  # people/politics/contested topics: attribution + viewpoints
    kind: str | None = None                   # "posts" vs the legacy "technical posts" in system prompts
    reader: str | None = None                 # who the baseline/judge write for or grade for
    judge_what: str | None = None             # eval judge: what is being compared
    judge_criteria: str | None = None         # eval judge: the five criteria, one per line
    judge_pick: str | None = None             # eval judge: "pick the article <this>"

    @model_validator(mode="after")
    def _consistent(self) -> PostTypeProfile:
        lo, hi = self.words
        if not 0 < lo < hi:
            raise ValueError(f"{self.id}: words must satisfy 0 < lo < hi, got {self.words}")
        if not self.audiences:
            raise ValueError(f"{self.id}: at least one audience is required")
        if not self.examples:
            raise ValueError(f"{self.id}: at least one example topic is required")
        if len(set(s.lower() for s in self.sections)) != len(self.sections):
            raise ValueError(f"{self.id}: duplicate section headings")
        if not self.editor_rubric.strip() or not self.writer_guidance.strip():
            raise ValueError(f"{self.id}: editor_rubric and writer_guidance must be non-empty")
        if "posts_min" in self.limits and "posts_max" in self.limits:
            if self.limits["posts_min"] > self.limits["posts_max"]:
                raise ValueError(f"{self.id}: limits.posts_min > limits.posts_max")
        if self.neutrality and self.fact_check.threshold < NEUTRAL_MIN_THRESHOLD:
            raise ValueError(f"{self.id}: neutrality profiles need fact_check.threshold >= {NEUTRAL_MIN_THRESHOLD} "
                             "(at least the tutorial's)")
        return self

    # ---- derived behaviour (defaults reproduce the original six profiles)

    @property
    def technical(self) -> bool:
        """Original rule: profiles that require code are the technical (CP) ones."""
        return self.code == "required"

    @property
    def research_requires(self) -> ResearchRequires:
        if self.research.requires is not None:
            return self.research.requires
        return ResearchRequires(complexity_facts=True, min_examples=2, pitfalls=True) if self.technical \
            else ResearchRequires()

    @property
    def code_instruction(self) -> str:
        """Writer spec text for the code line when code == "required"."""
        if self.code_note is not None:
            return self.code_note
        return " of complete ICPC-style C++17 (```cpp)" if self.technical else ""

    @property
    def compiles_code(self) -> bool:
        """The fact-checker may compile code blocks only for profiles that ask for code."""
        return self.code != "none"

    def prompt_values(self, agent: str | None = None) -> dict[str, str]:
        """Placeholder values for the prompt templates. Defaults render the original wording exactly."""
        from pipeline.agents.base import load_prompt   # lazy: base imports this module

        sh = load_prompt("shared")
        general = self.general
        w = self.research.wording

        def pick(override: str | None, name: str) -> str:
            return override if override is not None else sh[("general_" if general else "legacy_") + name]

        angles = self.research.angles
        hints = ("Typical angles for this kind of post: " + "; ".join(angles) + ". ") if angles else ""
        planning = bool(angles)
        return dict(
            coverage=pick(w.coverage, "coverage"),
            examples_rule=pick(w.examples_rule, "examples_rule"),
            complexity_rule=pick(w.complexity_rule, "complexity_rule"),
            pitfalls_rule=pick(w.pitfalls_rule, "pitfalls_rule"),
            key_point_example=pick(w.key_point_example, "key_point_example"),
            planning=sh["planning"].replace("{angle_hints}", hints) if planning else "",
            return_shape=sh["planning_return_shape" if planning else "legacy_return_shape"],
            requirements=self.research_requires.describe(),
            neutrality=("\n\n" + sh[f"neutrality_{agent}"]) if self.neutrality and agent and f"neutrality_{agent}" in sh else "",
            kind=self.kind or sh["general_kind" if general else "legacy_kind"],
            reader=self.reader or ("an informed general reader" if general else sh["legacy_reader"]),
            judge_what=self.judge_what or (sh["legacy_judge_what"] if not general
                                           else f"{self.label.lower()} pieces for general readers"),
            judge_criteria=self.judge_criteria or sh["general_judge_criteria" if general else "legacy_judge_criteria"],
            judge_pick=self.judge_pick or sh["general_judge_pick" if general else "legacy_judge_pick"],
        )

    @property
    def default_audience(self) -> str:
        return self.audiences[0]

    def frontend_view(self) -> dict[str, Any]:
        """The subset served by `GET /api/post-types`, with the field names the UI uses."""
        view = self.model_dump(include=set(FRONTEND_FIELDS), mode="json")
        if self.emotions:                                  # additive: only the types that offer it carry the key
            from pipeline.emotions import EMOTIONS
            view["emotions"] = list(EMOTIONS)
        return view


def load_post_types(path: str | Path | None = None) -> dict[str, PostTypeProfile]:
    """Load and validate every profile. Returns {id: profile} in file order."""
    raw = yaml.safe_load(Path(path or DEFAULT_PATH).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("post_types.yaml must be a list of profiles")
    profiles: dict[str, PostTypeProfile] = {}
    for item in raw:
        profile = PostTypeProfile.model_validate(item)
        if profile.id in profiles:
            raise ValueError(f"duplicate post type id: {profile.id}")
        profiles[profile.id] = profile
    return profiles


@lru_cache(maxsize=1)
def _default_profiles() -> dict[str, PostTypeProfile]:
    return load_post_types()


def get_profile(post_type: str) -> PostTypeProfile:
    """Look up a profile from the packaged post_types.yaml. Raises KeyError if unknown."""
    profiles = _default_profiles()
    if post_type not in profiles:
        raise KeyError(f"unknown post type {post_type!r}; expected one of {list(profiles)}")
    return profiles[post_type]


def all_profiles() -> list[PostTypeProfile]:
    return list(_default_profiles().values())
