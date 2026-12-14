"""Fact-Checker (SPEC §8, node duties §6.2).

Checks the fact-fix draft if one exists, else `best_draft(state)` (the latest draft if no
draft has been reviewed). Sees (§7): that draft, `research.sources` including
`Source.content`, and profile.fact_check. Never sees reviews or the user context.

In code: the claim count is held to profile.fact_check.claims (too few → retry, too many →
truncated); source ids are filtered to known sources, and a "supported" claim with no valid
source id becomes "unsupported"; C++ blocks are compiled with
`g++ -std=c++17 -fsyntax-only` when a compiler is available (a failure adds a
contradicted "code compiles" claim); support_rate = supported / total;
passed = support_rate >= threshold and nothing contradicted. On failure with the fact fix
unused, sets fact_fix_used = True and writer_mode = "fact_fix".
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from pipeline.agents.base import AgentError, BaseAgent, OutputCheckError
from pipeline.events import FactCheckEvent
from pipeline.state import ClaimCheck, Draft, FactCheckReport, PipelineState, best_draft
from pipeline.telemetry import Telemetry

CITE = re.compile(r"\[(S\d+(?:\s*,\s*S\d+)*)\]")
CPP_BLOCK = re.compile(r"^[ \t]*```[ \t]*(?:cpp|c\+\+|cc|cxx)[^\n]*\n(.*?)^[ \t]*```", re.S | re.M | re.I)
COMPILE_TIMEOUT_S = 60

# libc++ (macOS clang, which `g++` is on a Mac) has no <bits/stdc++.h>; ICPC code relies on it.
STDCXX_SHIM = "\n".join(f"#include <{h}>" for h in [
    "algorithm", "array", "bitset", "cassert", "cctype", "chrono", "climits", "cmath", "complex", "cstdint",
    "cstdio", "cstdlib", "cstring", "deque", "functional", "iomanip", "iostream", "iterator", "limits",
    "list", "map", "memory", "numeric", "optional", "queue", "random", "set", "sstream", "stack", "string",
    "string_view", "tuple", "unordered_map", "unordered_set", "utility", "variant", "vector",
]) + "\n"


class ClaimOut(BaseModel):
    claim: str
    status: Literal["supported", "unsupported", "contradicted"]
    source_ids: list[str] = []
    note: str | None = None
    evidence: str | None = None


class FactOut(BaseModel):
    checks: list[ClaimOut]
    # any LLM-supplied support_rate / passed is ignored


@dataclass
class CompileResult:
    ok: bool | None               # None = nothing compiled (no code, no compiler, timeout)
    error: str | None = None


def extract_cpp(markdown: str) -> list[str]:
    return [m.group(1) for m in CPP_BLOCK.finditer(markdown)]


def compile_cpp(blocks: list[str], cxx: str | None) -> CompileResult:
    """`cxx -std=c++17 -fsyntax-only` on each block; ok only if all compile."""
    if not blocks or not cxx:
        return CompileResult(None)
    with tempfile.TemporaryDirectory(prefix="factcheck-") as tmp:
        shim = Path(tmp) / "shim"
        (shim / "bits").mkdir(parents=True)
        (shim / "bits" / "stdc++.h").write_text(STDCXX_SHIM)
        for i, code in enumerate(blocks, start=1):
            src = Path(tmp) / f"block{i}.cpp"
            src.write_text(code)
            try:
                proc = subprocess.run([cxx, "-std=c++17", "-fsyntax-only", "-I", str(shim), str(src)],
                                      capture_output=True, text=True, timeout=COMPILE_TIMEOUT_S)
            except (OSError, subprocess.TimeoutExpired):
                return CompileResult(None)
            if proc.returncode != 0:
                first = next((l for l in proc.stderr.splitlines() if "error" in l), proc.stderr.strip()[:200])
                msg = first.replace(str(src), f"block {i}").replace(str(Path(tmp)) + "/", "")
                return CompileResult(False, msg[:300])
    return CompileResult(True)


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "…"


def target_draft(state: PipelineState) -> Draft | None:
    fixes = [d for d in state.drafts if d.mode == "fact_fix"]
    if fixes:
        return fixes[-1]
    return best_draft(state) or (state.drafts[-1] if state.drafts else None)


class FactChecker(BaseAgent):
    name = "fact_checker"

    def start_fields(self, state: PipelineState) -> dict[str, Any]:
        return {"round": len(state.fact_checks) + 1}

    def compiler(self) -> str | None:
        return shutil.which("g++") if self.deps.cxx == "auto" else self.deps.cxx

    def sources_to_show(self, draft: Draft, sources: list) -> list:
        """Only the sources the draft cites (a claim can only be supported by a source it cites). If it cites
        none, show them all so uncited claims are still judged against the evidence."""
        if not self.config.limits.fact_check_only_cited:
            return sources
        cited = {i.strip() for m in CITE.findall(draft.markdown) for i in m.split(",")}
        picked = [s for s in sources if s.id in cited]
        return picked or sources

    def run(self, state: PipelineState, tel: Telemetry) -> tuple[dict[str, Any], str]:
        draft = target_draft(state)
        if draft is None:
            raise AgentError(self.name, "no draft to fact-check")
        profile = self.profile(state)
        spec = profile.fact_check
        lo, hi = spec.claims
        sources = state.research.sources if state.research else []
        by_id = {s.id: s.content for s in sources}
        known = set(by_id)
        shown = self.sources_to_show(draft, sources)
        limit = self.config.limits.fact_check_source_chars
        source_text = "\n\n".join(f"[{s.id}] {s.title}{f' — {s.url}' if s.url else ''}\n{_cut(s.content, limit)}"
                                  for s in shown) or "(no sources: every claim is unsupported)"

        def check(o: FactOut) -> None:
            if len(o.checks) < lo:
                raise OutputCheckError(f"only {len(o.checks)} claims; extract at least {lo}")

        out = self.ask(tel, self.prompt("user", claims_min=lo, claims_max=hi, sources=source_text,
                                        version=draft.version, draft=draft.markdown,
                                        **profile.prompt_values(self.name)),
                       FactOut, round=len(state.fact_checks) + 1, check=check)

        checks: list[ClaimCheck] = []
        for c in out.checks[:hi]:
            ids = [i for i in dict.fromkeys(c.source_ids) if i in known]
            status, note = c.status, c.note
            evidence = c.evidence.strip() if c.evidence and c.evidence.strip() else None
            if status == "supported" and not ids:
                status, note = "unsupported", "no valid source id cited" + (f"; {note}" if note else "")
                evidence = None
            elif status == "supported" and evidence is not None:
                norm_ev = " ".join(evidence.split()).lower()
                if not any(norm_ev in " ".join(by_id[i].split()).lower() for i in ids):
                    status = "unsupported"
                    evidence = None
                    note = "cited evidence not found in source" + (f"; {note}" if note else "")
            checks.append(ClaimCheck(claim=c.claim, status=status, source_ids=ids, note=note, evidence=evidence))

        blocks = extract_cpp(draft.markdown) if profile.compiles_code else []   # only profiles that ask for code
        comp = compile_cpp(blocks, self.compiler())
        if comp.ok is False:
            checks.append(ClaimCheck(claim="code compiles", status="contradicted", source_ids=[],
                                     note=f"g++ -std=c++17 -fsyntax-only: {comp.error}"))

        supported = sum(c.status == "supported" for c in checks)
        support_rate = supported / len(checks) if checks else 0.0
        passed = support_rate >= spec.threshold and not any(c.status == "contradicted" for c in checks)
        report = FactCheckReport(draft_version=draft.version, checks=checks, support_rate=support_rate,
                                 compile=comp.ok, passed=passed)
        self.emit("fact_check", FactCheckEvent.model_validate(report.model_dump()))

        updates: dict[str, Any] = {"fact_checks": [*state.fact_checks, report]}
        if not passed and not state.fact_fix_used:
            updates.update(fact_fix_used=True, writer_mode="fact_fix")
        return updates, f"{support_rate:.0%} supported → {'pass' if passed else 'fail'}"
