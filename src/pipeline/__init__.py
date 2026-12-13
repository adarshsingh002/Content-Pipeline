"""Multi-agent content pipeline.

The runtime config (`config.yaml`, SPEC §12) lives here because the §3 layout has no
separate config module. Per-type thresholds live in `post_types.yaml`, not here.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

__all__ = ["APIConfig", "Config", "LimitsConfig", "Price", "RagConfig", "load_config", "REPO_ROOT"]

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent.parent


class Price(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    in_: float = Field(alias="in")
    out: float


class APIConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8000
    max_concurrent_runs: int = 2
    cors_origins: list[str] = []


class LimitsConfig(BaseModel):
    """How much text flows between agents and the LLM. Smaller = fewer tokens per call."""

    snippet_chars: int = Field(300, ge=100, le=800)             # per-source snippet shown to Researcher notes, Writer
    fact_check_source_chars: int = Field(2000, ge=300, le=4000)  # per-source text sent to the Fact-Checker
    fact_check_only_cited: bool = True                          # Fact-Checker sees only sources the draft cites
    retry_echo_chars: int = Field(1500, ge=200)                 # bad reply echoed back on a parse retry


class EmotionsConfig(BaseModel):
    """Tone examples for the emotion control (docs/DESIGN.md). The control itself works without a dataset."""

    dataset_path: str | None = None                    # a GoEmotions download: folder of train/dev/test .tsv, or one .tsv
    examples: int = Field(4, ge=1, le=8)               # comments shown to the Writer


class RagConfig(BaseModel):
    """Retrieval-augmented research (docs/DESIGN.md). Off by default: existing runs are unchanged."""

    enabled: bool = False
    top_k: int = Field(4, ge=1, le=20)                 # chunks retrieved per query and per section
    chunk_size: int = Field(1200, ge=200, le=4000)     # characters
    chunk_overlap: int = Field(150, ge=0)
    max_pages: int = Field(12, ge=1, le=40)            # pages scraped and indexed per run
    embedder: Literal["auto", "provider", "bm25", "mock"] = "auto"
    timeout_s: float = Field(10.0, gt=0)               # per page fetch
    max_chunks_per_url: int = Field(1, ge=1, le=4)     # distinct pages beat repeated chunks of one page
    prefer_authoritative: bool = True                  # encyclopaedias, .gov/.edu, NGOs, wires before blogs and social posts

    def model_post_init(self, _ctx) -> None:
        if self.chunk_overlap >= self.chunk_size // 2:
            raise ValueError("rag.chunk_overlap must be less than half of rag.chunk_size")


class Config(BaseModel):
    provider: Literal["groq", "gemini", "openai", "mock"] = "gemini"
    model: str = "gemini-2.5-flash"
    judge_model: str = "gpt-4o-mini"
    fallback_model: str | None = None      # same provider; used after the main model fails every retry (503, 429, ...)
    max_revisions: int = Field(3, ge=0, le=3)
    max_steps: int | Literal["auto"] = "auto"
    token_budget: int = 80_000
    approve_threshold: float = 8.0
    min_criterion_score: int = 6
    temperature: dict[str, float] = {
        "researcher": 0.3, "writer": 0.7, "editor": 0.2, "fact_checker": 0.0,
    }
    token_estimates: dict[str, int] = {
        "researcher": 4000, "writer": 6000, "editor": 5000, "fact_checker": 6000,
    }
    prices_per_million: dict[str, Price] = {
        "llama-3.3-70b-versatile": Price(in_=0.59, out=0.79),
    }
    api: APIConfig = APIConfig()
    rag: RagConfig = RagConfig()
    limits: LimitsConfig = LimitsConfig()
    emotions: EmotionsConfig = EmotionsConfig()

    def step_cap(self, max_revisions: int | None = None) -> int:
        """Agent-step cap for a run (§6.5). `auto` = 2 * max_revisions + 6."""
        if self.max_steps != "auto":
            return self.max_steps
        r = self.max_revisions if max_revisions is None else max_revisions
        return 2 * r + 6


def _config_path(path: str | os.PathLike | None) -> Path | None:
    candidates = [
        Path(path) if path else None,
        Path(os.environ["PIPELINE_CONFIG"]) if os.environ.get("PIPELINE_CONFIG") else None,
        Path.cwd() / "config.yaml",
        REPO_ROOT / "config.yaml",
    ]
    for p in candidates:
        if p is not None and p.is_file():
            return p
    return None


def load_config(path: str | os.PathLike | None = None) -> Config:
    """Load config.yaml: explicit path > $PIPELINE_CONFIG > ./config.yaml > repo root.

    Falls back to the built-in defaults (which equal SPEC §12) if no file is found.
    """
    p = _config_path(path)
    if p is None:
        return Config()
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return Config.model_validate(data)
