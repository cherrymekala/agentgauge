"""Run an agent over a suite, N repeats per case, in parallel, and summarise."""
from __future__ import annotations

import contextvars
import importlib
import json
import statistics
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from . import tracing
from .assertions import evaluate
from .judge import Judge, make_judge
from .suite import Suite
from .types import Case, CaseResult, Trace

Agent = Callable[[Any], str]


def load_agent(ref: str) -> Agent:
    """'package.module:function' -> callable. The current directory is importable."""
    if ":" not in ref:
        raise ValueError("agent must look like module:function")
    mod, fn = ref.split(":", 1)
    if "" not in sys.path:
        sys.path.insert(0, "")
    return getattr(importlib.import_module(mod), fn)


def _run_one(agent: Agent, case: Case, repeat: int, judge: Judge | None, threshold: float) -> CaseResult:
    tr = Trace()
    t0 = time.perf_counter()
    with tracing.scope(tr):
        try:
            out = agent(case.input) if not case.context else agent(case.input, **case.context)
            tr.output = out if isinstance(out, str) else json.dumps(out)
        except Exception as e:  # the agent failing is a result, not a crash
            tr.error = f"{type(e).__name__}: {e}"
    tr.latency_s = time.perf_counter() - t0
    results = [evaluate(spec, tr, case, judge) for spec in case.assertions]
    weights = [float(s.get("weight", 1.0)) for s in case.assertions]
    score = sum(r.score * w for r, w in zip(results, weights)) / max(sum(weights), 1e-9)
    critical_ok = all(r.passed for r, s in zip(results, case.assertions) if s.get("critical"))
    passed = critical_ok and score >= threshold and tr.error is None
    return CaseResult(case.id, repeat, passed, round(score, 4), results, tr, case.tags)


def run_suite(suite: Suite, agent: Agent, workers: int = 4, judge: Judge | None = None, repeats: int | None = None) -> dict[str, Any]:
    judge = judge or make_judge(suite.judge)
    n = repeats or suite.repeats
    jobs = [(c, r) for c in suite.cases for r in range(n)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(contextvars.copy_context().run, _run_one, agent, c, r, judge, suite.pass_threshold) for c, r in jobs]
        results = [f.result() for f in futs]
    return {
        "suite": suite.name,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "repeats": n,
        "summary": summarise(results),
        "results": [r.to_dict() for r in results],
    }


def _pct(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    k = (len(xs) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summarise(results: list[CaseResult]) -> dict[str, Any]:
    by_case: dict[str, list[CaseResult]] = defaultdict(list)
    for r in results:
        by_case[r.case_id].append(r)
    cases = {}
    for cid, rs in by_case.items():
        passes = sum(r.passed for r in rs)
        cases[cid] = {
            "pass_rate": passes / len(rs),
            "pass_at_k": passes > 0,  # passed at least once in k tries
            "pass_all_k": passes == len(rs),  # passed every time: what users actually feel
            "mean_score": round(statistics.mean(r.score for r in rs), 4),
            "tags": rs[0].tags,
        }
    tags: dict[str, list[bool]] = defaultdict(list)
    for r in results:
        for t in r.tags:
            tags[t].append(r.passed)
    fails: dict[str, int] = defaultdict(int)
    for r in results:
        for a in r.assertions:
            if not a.passed:
                fails[a.kind] += 1
    lat = [r.trace.latency_s for r in results]
    cost = [r.trace.cost_usd for r in results]
    return {
        "runs": len(results),
        "pass_rate": round(sum(r.passed for r in results) / len(results), 4),
        "pass_all_k_rate": round(sum(c["pass_all_k"] for c in cases.values()) / len(cases), 4),
        "flaky_cases": sorted(c for c, v in cases.items() if v["pass_at_k"] and not v["pass_all_k"]),
        "mean_score": round(statistics.mean(r.score for r in results), 4),
        "errors": sum(1 for r in results if r.trace.error),
        "latency_p50_s": round(_pct(lat, 0.5), 4),
        "latency_p95_s": round(_pct(lat, 0.95), 4),
        "cost_total_usd": round(sum(cost), 6),
        "cost_mean_usd": round(statistics.mean(cost), 6),
        "tokens_total": sum(r.trace.input_tokens + r.trace.output_tokens for r in results),
        "by_tag": {t: round(sum(v) / len(v), 4) for t, v in sorted(tags.items())},
        "failures_by_assertion": dict(sorted(fails.items(), key=lambda kv: -kv[1])),
        "cases": cases,
    }


def save_run(run: dict[str, Any], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(run, indent=2, default=str))
    return p
