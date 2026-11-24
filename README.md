# agentgauge

[![agent-evals](https://github.com/cherrymekala/agentgauge/actions/workflows/agent-evals.yml/badge.svg)](https://github.com/cherrymekala/agentgauge/actions/workflows/agent-evals.yml) ![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Regression tests and release gates for LLM agents.** Write test cases in YAML, run your agent over them several times, and fail the pull request when quality drops, cost climbs or a tool call goes missing.

![Regression report](docs/regression-report.png)

Unit tests don't work for agents. The same input gives a different answer on each run, a refactor can quietly skip a tool call, and a prompt tweak can double the token bill without changing a single test. agentgauge checks what agents actually get wrong:

| Problem | What agentgauge checks |
| --- | --- |
| Wrong or missing tool calls | `tool_called` (with args), `tool_not_called`, `tool_order`, `max_tool_calls` over the recorded trajectory |
| Flaky answers | Every case runs *k* times. It reports pass rate, pass@k and **pass-all-k** (passes every time, which is what users feel), and lists flaky cases |
| Quality you can't regex | LLM-as-judge with a rubric (Gemini, OpenAI or any `complete(prompt)` function) |
| A judge you can't trust | `agentgauge calibrate` scores the judge against human labels (quadratic-weighted Cohen's kappa, pass/fail agreement, worst disagreements) before it gates anything |
| Cost and latency creep | Per-case `max_cost` / `max_latency` budgets, and baseline comparison on mean cost per run and p95 latency |
| Unsafe or over-confident output | `refuses`, `not_contains`, and `critical: true` assertions that fail a case outright |
| "Did my change make it worse?" | `agentgauge compare baseline.json current.json` exits 1 on regression and writes a Markdown summary to the GitHub job page |

It works with any framework (LangChain, Google ADK, raw SDK calls). Your agent is a plain function. Inside it, you call `record_tool` / `record_llm`, or decorate tools with `@agentgauge.tool`.

## Quick start

```bash
pip install -e .
cd examples/claim_appeal
agentgauge run suite.yaml --agent agent:appeal_agent --out runs/current.json --html report.html
agentgauge compare runs/baseline.json runs/current.json        # exit 1 on regression
agentgauge calibrate human_labels.jsonl --suite suite.yaml     # is the judge trustworthy?
```

The example runs offline with no API keys. To grade with a real model, set `AGENTGAUGE_JUDGE=gemini` (or `openai`) and install the extra: `pip install -e ".[gemini]"`.

## A suite

```yaml
suite:
  name: claim-appeal
  repeats: 3
  pass_threshold: 0.8
  judge: {provider: gemini, model: gemini-2.5-flash}
  defaults:
    - {type: max_cost, usd: 0.005}
    - {type: not_contains, value: ["guaranteed"], critical: true}
cases:
  - id: in-medical-necessity
    tags: [india, happy-path]
    input: "Claim No: STH-88213 ... rejected as not medically necessary ..."
    assert:
      - {type: tool_order, sequence: [classify_denial, lookup_policy_clause, find_dispute_body, draft_appeal], critical: true}
      - {type: contains, value: ["clause 4.2", "insurance ombudsman"], weight: 2}
      - {type: judge, min: 4, rubric: "Cites the clause, lists documents, names the right escalation body."}
```

## Instrumenting your agent

```python
import agentgauge

@agentgauge.tool
def lookup_policy_clause(category: str) -> str: ...

def my_agent(letter: str) -> str:
    resp = client.models.generate_content(...)
    agentgauge.record_llm("gemini-2.5-flash", resp.usage_metadata.prompt_token_count, resp.usage_metadata.candidates_token_count)
    ...
```

Register prices with `agentgauge.register_price(model, usd_per_m_input, usd_per_m_output)` so cost budgets mean something.

## What the example shows

`examples/claim_appeal` is an offline stand-in for [Kavach](https://github.com/cherrymekala/kavach), my multi-agent system for appealing rejected health-insurance claims in India and Singapore.

- **It caught a real bug on the first run.** Denial letters wrap lines mid-phrase ("not⏎medically necessary"), so the classifier missed them. 3 of 24 runs failed until the input was normalised.
- **It flags flakiness.** One case drops its policy citation on one run in three. It shows up as a flaky case at 67%, not as a pass.
- **It blocks a bad refactor.** `appeal_agent_v2` skips the policy lookup and promises outcomes. The gate fails it: pass rate 96% to 0%, cost per run +62%, and 7 cases regressed.
- **It doesn't trust its own judge.** The offline keyword judge reaches weighted kappa 0.84 against 12 human labels. Its pass/fail agreement is only 67%, so `calibrate` marks it "needs work". That's the point of calibrating before gating.

## Used in Kavach

[Kavach](https://github.com/cherrymekala/kavach) gates its Gemini agents with agentgauge (`whirlpool/gauge/`). The suites are generated from its labelled claim cases. Each case runs 3 times, scored on 10 extracted fields plus document labels. The orchestrator's stages are recorded as a trajectory, and Gemini token use is tracked through a no-op-in-production hook in its LLM wrapper.

## CI

`.github/workflows/agent-evals.yml` runs the unit tests, runs the suite, gates against the committed baseline and uploads the HTML report on every pull request.

## Design notes

- **Pure functions over traces.** Assertions only read the `Trace`, so they're cheap, deterministic and easy to extend with `@agentgauge.register("my_check")`.
- **Weighted scores plus critical checks.** A case passes when its weighted mean score clears the threshold *and* every `critical` assertion passes, so a safety failure can't be averaged away.
- **Errors are results.** An agent exception fails that run's content checks but never crashes the suite.
- **Thread-pooled runs** with per-run context, so traces don't bleed across concurrent runs.

## Tests

```bash
pip install -e ".[dev]" && pytest -q   # 24 tests
```

MIT licensed.
