"""Is the judge trustworthy? Measure its agreement with human labels before it gates anything.

Human labels: JSONL, one object per line: {"input": ..., "output": ..., "rubric": ..., "human": 1-5}
Reports exact agreement, within-one agreement, Cohen's quadratic-weighted kappa, pass/fail
agreement at a threshold, and the cases where judge and human disagree most.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .judge import Judge


def weighted_kappa(a: list[int], b: list[int], k: int = 5) -> float:
    """Quadratic-weighted Cohen's kappa for ordinal labels 1..k."""
    n = len(a)
    if n == 0:
        return 0.0
    obs = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b):
        obs[x - 1][y - 1] += 1
    ra = [sum(row) for row in obs]
    rb = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = ((i - j) ** 2) / ((k - 1) ** 2)
            num += w * obs[i][j]
            den += w * ra[i] * rb[j] / n
    return 1.0 if den == 0 else 1 - num / den


def calibrate(judge: Judge, labels_path: str | Path, pass_at: int = 4, default_rubric: str = "") -> dict[str, Any]:
    rows = [json.loads(l) for l in Path(labels_path).read_text().splitlines() if l.strip()]
    if not rows:
        raise ValueError("no labels")
    human, model, gaps = [], [], []
    for i, r in enumerate(rows):
        g = judge.grade(r.get("rubric", default_rubric), r.get("input", ""), r["output"])
        h = int(r["human"])
        human.append(h)
        model.append(g.raw)
        gaps.append({"index": i, "human": h, "judge": g.raw, "gap": abs(h - g.raw), "reason": g.reason, "output": r["output"][:160]})
    n = len(rows)
    exact = sum(h == m for h, m in zip(human, model)) / n
    within1 = sum(abs(h - m) <= 1 for h, m in zip(human, model)) / n
    pf = sum((h >= pass_at) == (m >= pass_at) for h, m in zip(human, model)) / n
    kappa = weighted_kappa(human, model)
    verdict = "trustworthy" if kappa >= 0.6 and pf >= 0.85 else "needs work" if kappa >= 0.4 else "do not gate on this judge"
    return {
        "n": n,
        "exact_agreement": round(exact, 4),
        "within_one": round(within1, 4),
        "pass_fail_agreement": round(pf, 4),
        "weighted_kappa": round(kappa, 4),
        "verdict": verdict,
        "worst_disagreements": sorted(gaps, key=lambda x: -x["gap"])[:5],
    }
