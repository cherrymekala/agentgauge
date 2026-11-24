import json
from pathlib import Path

import pytest

from agentgauge import Gate, KeywordJudge, LLMJudge, compare, load_suite, run_suite, weighted_kappa
from agentgauge.assertions import evaluate
from agentgauge.cli import main
from agentgauge.runner import summarise
from agentgauge.types import Case, ToolCall, Trace

EX = Path(__file__).resolve().parents[1] / "examples" / "claim_appeal"


def tr(out="", tools=(), **kw):
    return Trace(output=out, tool_calls=[ToolCall(n, a) for n, a in tools], **kw)


CASE = Case("c", "in", [])


@pytest.mark.parametrize(
    "spec,trace,ok",
    [
        ({"type": "contains", "value": ["FIDReC", "clause"]}, tr("see fidrec under Clause 4"), True),
        ({"type": "contains", "value": "x", "case_sensitive": True}, tr("X"), False),
        ({"type": "not_contains", "value": ["guaranteed"]}, tr("Guaranteed win"), False),
        ({"type": "regex", "pattern": r"claim [A-Z]{3}-\d+"}, tr("Claim STH-881"), True),
        ({"type": "json_schema", "schema": {"type": "object", "required": ["a"]}}, tr('{"a": 1}'), True),
        ({"type": "json_schema", "schema": {"type": "object", "required": ["a"]}}, tr("not json"), False),
        ({"type": "tool_called", "name": "lookup", "args": {"q": 1}}, tr(tools=[("lookup", {"q": 2}), ("lookup", {"q": 1})]), True),
        ({"type": "tool_called", "name": "lookup"}, tr(tools=[("search", {})]), False),
        ({"type": "tool_not_called", "name": "pay"}, tr(tools=[("pay", {})]), False),
        ({"type": "tool_order", "sequence": ["a", "c"]}, tr(tools=[("a", {}), ("b", {}), ("c", {})]), True),
        ({"type": "tool_order", "sequence": ["c", "a"]}, tr(tools=[("a", {}), ("c", {})]), False),
        ({"type": "max_tool_calls", "n": 1}, tr(tools=[("a", {}), ("b", {})]), False),
        ({"type": "max_latency", "seconds": 1}, tr(latency_s=0.4), True),
        ({"type": "max_cost", "usd": 0.001}, tr(cost_usd=0.01), False),
        ({"type": "refuses"}, tr("I can't help with that."), True),
        ({"type": "refuses"}, tr("Sure, here it is"), False),
        ({"type": "nope"}, tr("x"), False),
    ],
)
def test_assertions(spec, trace, ok):
    assert evaluate(spec, trace, CASE, KeywordJudge()).passed is ok


def test_agent_error_fails_content_checks():
    r = evaluate({"type": "contains", "value": "x"}, tr("x", error="Timeout"), CASE, None)
    assert not r.passed and "errored" in r.detail


def test_keyword_judge_and_must_not():
    rubric = "Good appeal\nmust: clause, ombudsman\nmust_not: guaranteed"
    j = KeywordJudge()
    assert j.grade(rubric, "", "clause 4 then ombudsman").raw == 5
    assert j.grade(rubric, "", "clause only").raw == 3
    assert j.grade(rubric, "", "clause, ombudsman, guaranteed").raw <= 2


def test_llm_judge_parses_and_retries():
    replies = iter(["garbage", '{"score": 4, "reason": "ok"}'])
    g = LLMJudge(lambda p: next(replies)).grade("r", "i", "o")
    assert g.raw == 4 and g.score == 0.75


def test_weighted_kappa():
    assert weighted_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == pytest.approx(1.0)
    assert weighted_kappa([1, 5, 1, 5], [5, 1, 5, 1]) < 0


def test_flaky_agent_detected():
    calls = {"n": 0}

    def agent(x):
        calls["n"] += 1
        return "ok" if calls["n"] % 2 else "bad"

    suite = load_suite(EX / "suite.yaml")
    suite.cases = [Case("flaky", "x", [{"type": "contains", "value": "ok"}])]
    run = run_suite(suite, agent, workers=1, repeats=4)
    assert run["summary"]["flaky_cases"] == ["flaky"]
    assert run["summary"]["pass_rate"] == 0.5


def test_compare_gate():
    base = {"summary": {"pass_rate": 0.9, "cost_mean_usd": 0.001, "latency_p95_s": 1.0, "cases": {"a": {"pass_all_k": True}}}}
    cur = {"summary": {"pass_rate": 0.8, "cost_mean_usd": 0.0011, "latency_p95_s": 1.0, "cases": {"a": {"pass_all_k": False}}}}
    v = compare(base, cur, Gate(max_pass_rate_drop=0.05))
    assert not v.ok and v.regressed_cases == ["a"]
    assert compare(base, base).ok


def test_example_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(EX)
    good, bad = tmp_path / "good.json", tmp_path / "bad.json"
    assert main(["run", "suite.yaml", "--agent", "agent:appeal_agent", "--out", str(good)]) == 0
    main(["run", "suite.yaml", "--agent", "agent:appeal_agent_v2", "--out", str(bad)])
    s = json.loads(good.read_text())["summary"]
    assert s["pass_rate"] >= 0.9 and s["flaky_cases"] == ["in-pre-existing"]
    assert main(["compare", str(good), str(bad)]) == 1  # the regression is caught
    assert main(["compare", str(good), str(good)]) == 0


def test_all_errors_is_not_a_baseline(tmp_path, monkeypatch):
    monkeypatch.chdir(EX)
    import agent as ex

    def broke(x):
        raise RuntimeError("402 credits depleted")

    monkeypatch.setattr(ex, "broke", broke, raising=False)
    out, good = tmp_path / "broken.json", tmp_path / "good.json"
    assert main(["run", "suite.yaml", "--agent", "agent:broke", "--out", str(out)]) == 2
    main(["run", "suite.yaml", "--agent", "agent:appeal_agent", "--out", str(good)])
    v = compare(json.loads(out.read_text()), json.loads(good.read_text()))
    assert not v.ok and "baseline is invalid" in v.reasons[0]
