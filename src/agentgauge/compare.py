"""Regression gate: compare a run against a baseline and decide whether CI should fail."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Gate:
    max_pass_rate_drop: float = 0.05  # absolute, e.g. 0.05 = five points
    max_cost_increase: float = 0.20  # relative, 0.20 = +20%
    max_p95_latency_increase: float = 0.30  # relative
    min_pass_rate: float | None = None  # absolute floor, independent of the baseline


@dataclass
class Verdict:
    ok: bool
    reasons: list[str] = field(default_factory=list)
    regressed_cases: list[str] = field(default_factory=list)
    fixed_cases: list[str] = field(default_factory=list)
    deltas: dict[str, Any] = field(default_factory=dict)


def _rel(new: float, old: float) -> float:
    if old == 0:
        return 0.0 if new == 0 else float("inf")
    return (new - old) / old


def compare(baseline: dict[str, Any], current: dict[str, Any], gate: Gate | None = None) -> Verdict:
    g = gate or Gate()
    b, c = baseline["summary"], current["summary"]
    v = Verdict(ok=True)
    if b.get("errors", 0) >= b.get("runs", 1):
        v.ok = False
        v.reasons.append("baseline is invalid: every run in it errored, so there is nothing to compare against")
        return v
    d_pass = c["pass_rate"] - b["pass_rate"]
    d_cost = _rel(c["cost_mean_usd"], b["cost_mean_usd"])
    d_lat = _rel(c["latency_p95_s"], b["latency_p95_s"])
    v.deltas = {"pass_rate": round(d_pass, 4), "cost_mean_rel": round(d_cost, 4) if d_cost != float("inf") else "inf", "latency_p95_rel": round(d_lat, 4) if d_lat != float("inf") else "inf"}
    if d_pass < -g.max_pass_rate_drop:
        v.ok = False
        v.reasons.append(f"pass rate fell {b['pass_rate']:.0%} -> {c['pass_rate']:.0%} (allowed drop {g.max_pass_rate_drop:.0%})")
    if d_cost > g.max_cost_increase:
        v.ok = False
        v.reasons.append(f"mean cost per run up {d_cost:+.0%} (allowed {g.max_cost_increase:+.0%})")
    if d_lat > g.max_p95_latency_increase:
        v.ok = False
        v.reasons.append(f"p95 latency up {d_lat:+.0%} (allowed {g.max_p95_latency_increase:+.0%})")
    if g.min_pass_rate is not None and c["pass_rate"] < g.min_pass_rate:
        v.ok = False
        v.reasons.append(f"pass rate {c['pass_rate']:.0%} below floor {g.min_pass_rate:.0%}")
    bc, cc = b.get("cases", {}), c.get("cases", {})
    for cid in sorted(set(bc) & set(cc)):
        if bc[cid]["pass_all_k"] and not cc[cid]["pass_all_k"]:
            v.regressed_cases.append(cid)
        elif not bc[cid]["pass_all_k"] and cc[cid]["pass_all_k"]:
            v.fixed_cases.append(cid)
    return v
