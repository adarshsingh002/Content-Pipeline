"""Post-type profiles (SPEC §4.1) and their loader."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, model_validator

DEFAULT_PATH = Path(__file__).resolve().parent / "post_types.yaml"

# Fields the frontend reads; `GET /api/post-types` returns exactly these (§4.1).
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


class ResearchSpec(BaseModel):
    n_queries: int
    max_sources: int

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
        return self

    @property
    def default_audience(self) -> str:
        return self.audiences[0]

    def frontend_view(self) -> dict[str, Any]:
        """The subset served by `GET /api/post-types`, with the field names the UI uses."""
        return self.model_dump(include=set(FRONTEND_FIELDS), mode="json")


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
