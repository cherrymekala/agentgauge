"""Reports: Markdown for PR comments and CI job summaries, a self-contained HTML page for humans."""
from __future__ import annotations

import html
from typing import Any

from .compare import Verdict


def markdown(run: dict[str, Any], verdict: Verdict | None = None) -> str:
    s = run["summary"]
    out = [f"## agentgauge · {run['suite']}", ""]
    if verdict is not None:
        out += [("**PASS** - no regression against baseline" if verdict.ok else "**FAIL** - regression against baseline"), ""]
        out += [f"- {r}" for r in verdict.reasons]
        if verdict.regressed_cases:
            out.append(f"- regressed cases: {', '.join(verdict.regressed_cases)}")
        if verdict.fixed_cases:
            out.append(f"- newly fixed: {', '.join(verdict.fixed_cases)}")
        out.append("")
    out += [
        "| Metric | Value |",
        "| --- | --- |",
        f"| Pass rate ({s['runs']} runs, {run['repeats']}x each) | {s['pass_rate']:.0%} |",
        f"| Cases passing every repeat | {s['pass_all_k_rate']:.0%} |",
        f"| Flaky cases | {len(s['flaky_cases'])} |",
        f"| Mean score | {s['mean_score']:.2f} |",
        f"| Latency p50 / p95 | {s['latency_p50_s']:.2f}s / {s['latency_p95_s']:.2f}s |",
        f"| Cost total / per run | ${s['cost_total_usd']:.4f} / ${s['cost_mean_usd']:.5f} |",
        f"| Agent errors | {s['errors']} |",
        "",
    ]
    if s["by_tag"]:
        out += ["| Tag | Pass rate |", "| --- | --- |"] + [f"| {t} | {v:.0%} |" for t, v in s["by_tag"].items()] + [""]
    if s["failures_by_assertion"]:
        out += ["**Failing checks:** " + ", ".join(f"{k} x{v}" for k, v in s["failures_by_assertion"].items()), ""]
    bad = [r for r in run["results"] if not r["passed"]]
    if bad:
        out += ["<details><summary>Failures</summary>", ""]
        for r in bad[:20]:
            reasons = "; ".join(f"{a['kind']}: {a['detail']}" for a in r["assertions"] if not a["passed"])
            out.append(f"- `{r['case_id']}` (repeat {r['repeat']}): {reasons}")
        out += ["", "</details>"]
    return "\n".join(out)


def html_report(run: dict[str, Any], verdict: Verdict | None = None) -> str:
    s = run["summary"]
    e = html.escape
    rows = []
    for cid, c in s["cases"].items():
        cls = "ok" if c["pass_all_k"] else ("flaky" if c["pass_at_k"] else "bad")
        rows.append(f"<tr class='{cls}'><td>{e(cid)}</td><td>{c['pass_rate']:.0%}</td><td>{c['mean_score']:.2f}</td><td>{e(', '.join(c['tags']))}</td></tr>")
    fails = []
    for r in run["results"]:
        if r["passed"]:
            continue
        det = "".join(f"<li><b>{e(a['kind'])}</b> {e(a['detail'])}</li>" for a in r["assertions"] if not a["passed"])
        out = e((r["trace"]["output"] or r["trace"].get("error") or "")[:600])
        fails.append(f"<details><summary>{e(r['case_id'])} · repeat {r['repeat']}</summary><ul>{det}</ul><pre>{out}</pre><p class='muted'>tools: {e(' → '.join(c['name'] for c in r['trace']['tool_calls']) or 'none')}</p></details>")
    banner = ""
    if verdict is not None:
        banner = f"<div class='banner {'ok' if verdict.ok else 'bad'}'>{'No regression against baseline' if verdict.ok else 'Regression: ' + e('; '.join(verdict.reasons))}</div>"
    tiles = [("Pass rate", f"{s['pass_rate']:.0%}"), ("Passing every repeat", f"{s['pass_all_k_rate']:.0%}"), ("Flaky cases", str(len(s["flaky_cases"]))),
             ("p95 latency", f"{s['latency_p95_s']:.2f}s"), ("Cost / run", f"${s['cost_mean_usd']:.5f}"), ("Errors", str(s["errors"]))]
    tile_html = "".join(f"<div class='tile'><div class='k'>{e(k)}</div><div class='v'>{e(v)}</div></div>" for k, v in tiles)
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>agentgauge · {e(run['suite'])}</title><style>
body{{font:15px/1.5 system-ui,sans-serif;margin:0;background:#f7f7f5;color:#1d1d1b}} main{{max-width:980px;margin:0 auto;padding:32px 20px}}
h1{{font-size:22px;margin:0 0 4px}} .muted{{color:#6b6b66;font-size:13px}} .tiles{{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:12px;margin:20px 0}}
.tile{{background:#fff;border:1px solid #e4e4df;border-radius:10px;padding:12px 14px}} .k{{font-size:12px;color:#6b6b66}} .v{{font-size:24px;font-weight:600}}
table{{width:100%;border-collapse:collapse;background:#fff;border:1px solid #e4e4df;border-radius:10px;overflow:hidden}} td,th{{padding:8px 12px;border-bottom:1px solid #eee;text-align:left}}
tr.ok td:first-child{{border-left:4px solid #3a8f5c}} tr.flaky td:first-child{{border-left:4px solid #d9a03a}} tr.bad td:first-child{{border-left:4px solid #c2503f}}
details{{background:#fff;border:1px solid #e4e4df;border-radius:8px;padding:8px 12px;margin:8px 0}} pre{{white-space:pre-wrap;background:#f2f2ee;padding:10px;border-radius:6px;font-size:13px}}
.banner{{padding:12px 16px;border-radius:8px;margin:16px 0;font-weight:600}} .banner.ok{{background:#e3f2e8}} .banner.bad{{background:#f8e1dc}}
</style></head><body><main><h1>agentgauge · {e(run['suite'])}</h1><div class="muted">{e(run['created_at'])} · {s['runs']} runs · {run['repeats']} repeats per case</div>
{banner}<div class="tiles">{tile_html}</div><h2>Cases</h2><table><tr><th>Case</th><th>Pass rate</th><th>Mean score</th><th>Tags</th></tr>{''.join(rows)}</table>
<h2>Failures</h2>{''.join(fails) or '<p class="muted">None.</p>'}</main></body></html>"""
