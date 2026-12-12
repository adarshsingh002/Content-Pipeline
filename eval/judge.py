"""Pairwise, blind LLM-as-judge (SPEC §11).

Each comparison runs twice with the articles swapped ("Article 1/2" carry no identity).
A side wins only if both orders pick it; otherwise it is a tie. An article's score is the
mean of its five criteria, averaged over both orders.

The judge must come from a different model family than the generator. `pick_judge` tries
config `judge_model` (Gemini), then OpenAI, then Groq, among providers with keys, taking
the first whose family differs. If none qualifies, the generator model judges and
`same_family=True` (the report is flagged at the top).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from statistics import fmean
from typing import Literal

from pydantic import BaseModel

from pipeline import Config
from pipeline.agents.base import AgentDeps, BaseAgent
from pipeline.agents.editor import CRITERIA, Scores
from pipeline.llm.client import DEFAULT_MODELS, LLM, enabled_providers, get_llm
from pipeline.post_types import get_profile
from pipeline.state import PipelineState
from pipeline.telemetry import Telemetry

FAMILY_PATTERNS = [
    (r"llama|meta-", "meta"), (r"gemini|gemma", "google"), (r"^gpt|^o\d|chatgpt", "openai"),
    (r"mixtral|mistral", "mistral"), (r"qwen", "alibaba"), (r"deepseek", "deepseek"), (r"claude", "anthropic"),
    (r"^mock", "mock"),
]


def family(model: str) -> str:
    m = model.lower().split("/")[-1]
    for pat, fam in FAMILY_PATTERNS:
        if re.search(pat, m):
            return fam
    return m


class JudgeOut(BaseModel):
    article_1: Scores
    article_2: Scores
    winner: Literal["1", "2", "tie"]
    reason: str = ""


class _Judge(BaseAgent):
    name = "judge"

    def run(self, state, tel):  # pragma: no cover - not used as a graph node
        raise NotImplementedError


@dataclass
class JudgeSetup:
    llm: LLM
    model: str
    same_family: bool
    note: str


@dataclass
class PairResult:
    a: str                          # system names
    b: str
    a_score: float
    b_score: float
    winner: str                     # a | b | tie   (a/b replaced by system names in rows)
    consistent: bool                # both orders agreed
    order_winners: tuple[str, str]
    reasons: tuple[str, str]


def pick_judge(generator: LLM, config: Config, *, mock: bool = False) -> JudgeSetup:
    gen_family = family(generator.model)
    if mock:
        return JudgeSetup(generator, generator.model, True, "mock run: the mock judges the mock")
    by_family = {"google": "gemini", "openai": "openai", "meta": "groq", "alibaba": "groq"}
    candidates = [(by_family.get(family(config.judge_model), ""), config.judge_model),
                  ("gemini", DEFAULT_MODELS["gemini"]), ("openai", DEFAULT_MODELS["openai"]),
                  ("groq", DEFAULT_MODELS["groq"])]
    enabled = enabled_providers()
    for provider, model in candidates:
        if provider in enabled and family(model) != gen_family:
            return JudgeSetup(get_llm(provider, config=config, model=model), model, False,
                              f"{provider}:{model} ({family(model)}) judges {generator.model} ({gen_family})")
    return JudgeSetup(generator, generator.model, True,
                      f"no other-family provider has a key; {generator.model} judges its own family")


class PairJudge:
    def __init__(self, setup: JudgeSetup, config: Config, *, run_id: str = "judge", metrics_path=None,
                 post_type: str = "tutorial") -> None:
        cfg = config.model_copy(update={"temperature": {**config.temperature, "judge": 0.0}})
        self.setup = setup
        self.agent = _Judge(AgentDeps(llm=setup.llm, config=cfg))
        self.profile_values = get_profile(post_type).prompt_values("judge")
        self.state = PipelineState(run_id=run_id, post_type=post_type, topic="-", audience="-")
        self.tel = Telemetry(self.state, config=cfg, metrics_path=metrics_path)

    def _ask(self, topic: str, first: str, second: str) -> JudgeOut:
        msgs = self.agent.prompt("user", topic=topic, article_1=first.strip(), article_2=second.strip(),
                                 **self.profile_values)
        return self.agent.ask(self.tel, msgs, JudgeOut)

    def compare(self, topic: str, a_name: str, a_md: str, b_name: str, b_md: str) -> PairResult:
        o1 = self._ask(topic, a_md, b_md)                    # a is Article 1
        o2 = self._ask(topic, b_md, a_md)                    # b is Article 1
        mean = lambda s: fmean(getattr(s, c) for c in CRITERIA)  # noqa: E731
        a_score = fmean([mean(o1.article_1), mean(o2.article_2)])
        b_score = fmean([mean(o1.article_2), mean(o2.article_1)])
        w1 = {"1": "a", "2": "b", "tie": "tie"}[o1.winner]
        w2 = {"1": "b", "2": "a", "tie": "tie"}[o2.winner]
        winner = w1 if w1 == w2 else "tie"
        return PairResult(a=a_name, b=b_name, a_score=a_score, b_score=b_score, winner=winner,
                          consistent=w1 == w2, order_winners=(w1, w2), reasons=(o1.reason, o2.reason))

    @property
    def tokens(self) -> int:
        return sum(c.prompt_tokens + c.completion_tokens for c in self.state.calls)


__all__ = ["family", "pick_judge", "PairJudge", "PairResult", "JudgeSetup", "JudgeOut"]
