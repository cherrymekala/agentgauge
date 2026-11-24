"""LLM-as-judge with a rubric, plus an offline judge so suites run in CI without API keys.

A judge is only as trustworthy as its agreement with humans, so pair it with `agentgauge calibrate`
(see calibrate.py) before letting it gate releases.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Callable, Protocol

JUDGE_PROMPT = """You are grading the output of an AI agent against a rubric.

Rubric:
{rubric}

Agent input:
{input}

Agent output:
{output}

Score the output from 1 (fails the rubric) to 5 (fully meets it). Be strict: a confident but
unsupported claim is worse than an honest refusal.
Reply with JSON only: {{"score": <1-5>, "reason": "<one sentence>"}}"""


@dataclass
class Grade:
    score: float  # normalised 0..1
    raw: int  # 1..5
    reason: str


class Judge(Protocol):
    def grade(self, rubric: str, input: Any, output: str) -> Grade: ...


def _parse(text: str) -> tuple[int, str]:
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            raw = int(round(float(obj["score"])))
            return max(1, min(5, raw)), str(obj.get("reason", ""))
        except (ValueError, KeyError, TypeError):
            pass
    m = re.search(r"\b([1-5])\b", text)
    if m:
        return int(m.group(1)), text.strip()[:200]
    raise ValueError(f"judge reply had no score: {text[:120]!r}")


class LLMJudge:
    """Wraps any `complete(prompt) -> str` function, so it works with any provider."""

    def __init__(self, complete: Callable[[str], str], retries: int = 2):
        self.complete = complete
        self.retries = retries

    def grade(self, rubric: str, input: Any, output: str) -> Grade:
        prompt = JUDGE_PROMPT.format(rubric=rubric, input=input, output=output)
        last: Exception | None = None
        for _ in range(self.retries + 1):
            try:
                raw, reason = _parse(self.complete(prompt))
                return Grade(score=(raw - 1) / 4, raw=raw, reason=reason)
            except ValueError as e:
                last = e
        raise RuntimeError(f"judge failed after retries: {last}")


class KeywordJudge:
    """Deterministic stand-in for CI and demos. The rubric's `must:` and `must_not:` lines decide the score.

    rubric: |
      Cites the policy clause and names the ombudsman.
      must: clause, ombudsman
      must_not: guaranteed
    """

    def grade(self, rubric: str, input: Any, output: str) -> Grade:
        low = output.lower()
        must = _list_after(rubric, "must:")
        must_not = _list_after(rubric, "must_not:")
        hits = sum(1 for k in must if k in low)
        frac = hits / len(must) if must else 1.0
        if any(k in low for k in must_not):
            frac = min(frac, 0.25)
        raw = 1 + round(frac * 4)
        missing = [k for k in must if k not in low]
        return Grade(score=(raw - 1) / 4, raw=raw, reason=f"missing: {missing}" if missing else "all required points present")


def _list_after(text: str, key: str) -> list[str]:
    for line in text.splitlines():
        s = line.strip()
        if s.lower().startswith(key):
            return [x.strip().lower() for x in s[len(key):].split(",") if x.strip()]
    return []


def make_judge(cfg: dict[str, Any] | None) -> Judge:
    """Build a judge from the suite's `judge:` block. Falls back to KeywordJudge when no provider is set up."""
    cfg = cfg or {}
    provider = os.environ.get("AGENTGAUGE_JUDGE", cfg.get("provider", "keyword"))
    model = cfg.get("model")
    if provider == "keyword":
        return KeywordJudge()
    if provider == "openai":
        from openai import OpenAI  # optional dependency

        client = OpenAI()

        def complete(p: str) -> str:
            r = client.chat.completions.create(model=model or "gpt-4o-mini", temperature=0, messages=[{"role": "user", "content": p}])
            return r.choices[0].message.content or ""

        return LLMJudge(complete)
    if provider == "gemini":
        from google import genai  # optional dependency

        client = genai.Client()

        def complete(p: str) -> str:
            r = client.models.generate_content(model=model or "gemini-2.5-flash", contents=p)
            return r.text or ""

        return LLMJudge(complete)
    raise ValueError(f"unknown judge provider: {provider}")
