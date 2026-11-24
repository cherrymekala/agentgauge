"""Load a test suite from YAML.

suite:
  name: claim-appeal
  repeats: 3            # run each case N times; flaky agents show up as partial pass rates
  pass_threshold: 0.8   # a case passes if its mean assertion score >= this
  defaults:             # assertions added to every case
    - {type: max_latency, seconds: 10}
cases:
  - id: denial-medical-necessity
    input: "..."
    tags: [india]
    assert:
      - {type: contains, value: "IRDAI"}
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .types import Case


@dataclass
class Suite:
    name: str
    cases: list[Case]
    repeats: int = 1
    pass_threshold: float = 1.0
    judge: dict[str, Any] = field(default_factory=dict)


def load_suite(path: str | Path) -> Suite:
    data = yaml.safe_load(Path(path).read_text())
    meta = data.get("suite", {})
    defaults = meta.get("defaults", [])
    seen: set[str] = set()
    cases = []
    for raw in data.get("cases", []):
        cid = str(raw["id"])
        if cid in seen:
            raise ValueError(f"duplicate case id: {cid}")
        seen.add(cid)
        cases.append(
            Case(
                id=cid,
                input=raw["input"],
                assertions=list(defaults) + list(raw.get("assert", [])),
                tags=list(raw.get("tags", [])),
                context=dict(raw.get("context", {})),
            )
        )
    if not cases:
        raise ValueError("suite has no cases")
    return Suite(
        name=meta.get("name", Path(path).stem),
        cases=cases,
        repeats=int(meta.get("repeats", 1)),
        pass_threshold=float(meta.get("pass_threshold", 1.0)),
        judge=dict(meta.get("judge", {})),
    )
