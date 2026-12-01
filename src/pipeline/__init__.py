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

__all__ = ["APIConfig", "Config", "Price", "load_config", "REPO_ROOT"]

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


class Config(BaseModel):
    provider: Literal["groq", "gemini", "openai", "mock"] = "gemini"
    model: str = "gemini-2.5-flash"
    judge_model: str = "gpt-4o-mini"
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
