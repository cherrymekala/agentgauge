"""agentgauge CLI.

  agentgauge run SUITE --agent mod:fn [--repeats N] [--out runs/latest.json] [--html report.html]
  agentgauge compare BASELINE CURRENT [--max-drop 0.05] [--max-cost 0.2] [--max-latency 0.3] [--min-pass 0.8]
  agentgauge calibrate LABELS.jsonl [--suite SUITE] [--pass-at 4]

`compare` exits 1 on regression, so it can gate a pull request.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .calibrate import calibrate
from .compare import Gate, compare
from .judge import make_judge
from .report import html_report, markdown
from .runner import load_agent, run_suite, save_run
from .suite import load_suite


def _summary_out(md: str) -> None:
    print(md)
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a") as f:
            f.write(md + "\n")


def cmd_run(a) -> int:
    suite = load_suite(a.suite)
    run = run_suite(suite, load_agent(a.agent), workers=a.workers, repeats=a.repeats)
    save_run(run, a.out)
    if a.html:
        Path(a.html).write_text(html_report(run))
    _summary_out(markdown(run))
    print(f"\nsaved {a.out}" + (f" and {a.html}" if a.html else ""), file=sys.stderr)
    s = run["summary"]
    if s["errors"] >= s["runs"]:
        first = next(r["trace"]["error"] for r in run["results"] if r["trace"]["error"])
        print(f"\nevery run errored, so this run can't be a baseline. First error: {first[:300]}", file=sys.stderr)
        return 2
    if a.max_errors is not None and s["errors"] > a.max_errors:
        print(f"\n{s['errors']} runs errored (max {a.max_errors})", file=sys.stderr)
        return 2
    if a.min_pass is not None and s["pass_rate"] < a.min_pass:
        return 1
    return 0


def cmd_compare(a) -> int:
    base, cur = json.loads(Path(a.baseline).read_text()), json.loads(Path(a.current).read_text())
    v = compare(base, cur, Gate(a.max_drop, a.max_cost, a.max_latency, a.min_pass))
    if a.html:
        Path(a.html).write_text(html_report(cur, v))
    _summary_out(markdown(cur, v))
    return 0 if v.ok else 1


def cmd_calibrate(a) -> int:
    cfg = load_suite(a.suite).judge if a.suite else {}
    res = calibrate(make_judge(cfg), a.labels, pass_at=a.pass_at)
    print(json.dumps(res, indent=2))
    return 0 if res["verdict"] == "trustworthy" else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="agentgauge", description="Regression tests and release gates for LLM agents.")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run an agent over a suite")
    r.add_argument("suite")
    r.add_argument("--agent", required=True, help="module:function")
    r.add_argument("--repeats", type=int)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--out", default="runs/latest.json")
    r.add_argument("--html")
    r.add_argument("--min-pass", type=float)
    r.add_argument("--max-errors", type=int, help="exit 2 if more runs than this raise (all erroring always exits 2)")
    r.set_defaults(fn=cmd_run)

    c = sub.add_parser("compare", help="gate a run against a baseline")
    c.add_argument("baseline")
    c.add_argument("current")
    c.add_argument("--max-drop", type=float, default=0.05)
    c.add_argument("--max-cost", type=float, default=0.20)
    c.add_argument("--max-latency", type=float, default=0.30)
    c.add_argument("--min-pass", type=float)
    c.add_argument("--html")
    c.set_defaults(fn=cmd_compare)

    k = sub.add_parser("calibrate", help="measure judge agreement with human labels")
    k.add_argument("labels")
    k.add_argument("--suite")
    k.add_argument("--pass-at", type=int, default=4)
    k.set_defaults(fn=cmd_calibrate)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
