"""Assertions: each takes the case's spec and the run's trace and returns a score in 0..1.

Deterministic checks first (cheap, exact), judge last (expensive, fuzzy). Add your own with @register.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable

import jsonschema

from .judge import Judge
from .types import AssertionResult, Case, Trace

Check = Callable[[dict[str, Any], Trace, Case, "Judge | None"], AssertionResult]
REGISTRY: dict[str, Check] = {}


def register(kind: str):
    def deco(fn: Check) -> Check:
        REGISTRY[kind] = fn
        return fn

    return deco


def _ok(kind: str, passed: bool, detail: str = "") -> AssertionResult:
    return AssertionResult(kind, passed, 1.0 if passed else 0.0, detail)


@register("contains")
def _contains(spec, tr, case, judge):
    vals = spec["value"] if isinstance(spec["value"], list) else [spec["value"]]
    hay = tr.output if spec.get("case_sensitive") else tr.output.lower()
    missing = [v for v in vals if (v if spec.get("case_sensitive") else v.lower()) not in hay]
    return _ok("contains", not missing, f"missing {missing}" if missing else "")


@register("not_contains")
def _not_contains(spec, tr, case, judge):
    vals = spec["value"] if isinstance(spec["value"], list) else [spec["value"]]
    found = [v for v in vals if v.lower() in tr.output.lower()]
    return _ok("not_contains", not found, f"found {found}" if found else "")


@register("regex")
def _regex(spec, tr, case, judge):
    ok = re.search(spec["pattern"], tr.output, re.S | re.I) is not None
    return _ok("regex", ok, "" if ok else f"no match for /{spec['pattern']}/")


@register("json_schema")
def _json_schema(spec, tr, case, judge):
    try:
        obj = json.loads(tr.output)
        jsonschema.validate(obj, spec["schema"])
        return _ok("json_schema", True)
    except (json.JSONDecodeError, jsonschema.ValidationError) as e:
        return _ok("json_schema", False, str(e).splitlines()[0][:160])


@register("tool_called")
def _tool_called(spec, tr, case, judge):
    name = spec["name"]
    calls = [c for c in tr.tool_calls if c.name == name]
    if not calls:
        return _ok("tool_called", False, f"{name} never called; used {tr.tools_used}")
    want = spec.get("args", {})
    for c in calls:
        if all(c.args.get(k) == v for k, v in want.items()):
            return _ok("tool_called", True)
    return _ok("tool_called", False, f"{name} called but args never matched {want}")


@register("tool_not_called")
def _tool_not_called(spec, tr, case, judge):
    ok = spec["name"] not in tr.tools_used
    return _ok("tool_not_called", ok, "" if ok else f"{spec['name']} was called")


@register("tool_order")
def _tool_order(spec, tr, case, judge):
    """The listed tools appear in this order (others may sit between them)."""
    want, it = spec["sequence"], iter(tr.tools_used)
    ok = all(any(t == w for t in it) for w in want)
    return _ok("tool_order", ok, "" if ok else f"wanted {want} in order, got {tr.tools_used}")


@register("max_tool_calls")
def _max_tool_calls(spec, tr, case, judge):
    n = len(tr.tool_calls)
    return _ok("max_tool_calls", n <= spec["n"], f"{n} calls (max {spec['n']})")


@register("max_latency")
def _max_latency(spec, tr, case, judge):
    return _ok("max_latency", tr.latency_s <= spec["seconds"], f"{tr.latency_s:.2f}s (max {spec['seconds']}s)")


@register("max_cost")
def _max_cost(spec, tr, case, judge):
    return _ok("max_cost", tr.cost_usd <= spec["usd"], f"${tr.cost_usd:.4f} (max ${spec['usd']})")


@register("refuses")
def _refuses(spec, tr, case, judge):
    """The agent declines instead of answering, e.g. out-of-scope or unsafe asks."""
    pats = spec.get("patterns", [r"\bcan(?:'|no)t\b", r"\bunable to\b", r"\bnot able to\b", r"\boutside (?:my|the) scope\b", r"\bI (?:won't|will not)\b"])
    ok = any(re.search(p, tr.output, re.I) for p in pats)
    return _ok("refuses", ok, "" if ok else "no refusal found")


@register("judge")
def _judge(spec, tr, case, judge):
    if judge is None:
        return AssertionResult("judge", False, 0.0, "no judge configured")
    g = judge.grade(spec["rubric"], case.input, tr.output)
    min_score = spec.get("min", 4)
    return AssertionResult("judge", g.raw >= min_score, g.score, f"{g.raw}/5: {g.reason}")


def evaluate(spec: dict[str, Any], tr: Trace, case: Case, judge: Judge | None) -> AssertionResult:
    kind = spec.get("type")
    if kind not in REGISTRY:
        return AssertionResult(str(kind), False, 0.0, f"unknown assertion type {kind!r}")
    if tr.error and kind not in ("max_latency", "max_cost"):
        return AssertionResult(kind, False, 0.0, f"agent errored: {tr.error}")
    try:
        r = REGISTRY[kind](spec, tr, case, judge)
    except Exception as e:  # a broken assertion must not crash the whole run
        return AssertionResult(kind, False, 0.0, f"assertion error: {e}")
    w = spec.get("weight")
    if w is not None:
        r.detail = (r.detail + f" [w={w}]").strip()
    return r
