"""Core data types: what a test case is, what an agent run leaves behind, and what a verdict looks like."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any] = field(default_factory=dict)
    result: Any = None


@dataclass
class Trace:
    """Everything one agent run produced. The runner fills timing; the agent (via Tracer) fills the rest."""

    output: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def tools_used(self) -> list[str]:
        return [c.name for c in self.tool_calls]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Case:
    id: str
    input: Any
    assertions: list[dict[str, Any]]
    tags: list[str] = field(default_factory=list)
    context: dict[str, Any] = field(default_factory=dict)


@dataclass
class AssertionResult:
    kind: str
    passed: bool
    score: float  # 0..1
    detail: str = ""


@dataclass
class CaseResult:
    case_id: str
    repeat: int
    passed: bool
    score: float
    assertions: list[AssertionResult]
    trace: Trace
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "repeat": self.repeat,
            "passed": self.passed,
            "score": self.score,
            "tags": self.tags,
            "assertions": [asdict(a) for a in self.assertions],
            "trace": self.trace.to_dict(),
        }
