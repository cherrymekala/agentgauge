"""A tiny tracer the agent under test writes into, so tool calls, tokens and cost are captured
without coupling the harness to any one framework (LangChain, ADK, raw SDK calls all work)."""
from __future__ import annotations

import contextvars
from typing import Any

from .types import ToolCall, Trace

_current: contextvars.ContextVar[Trace | None] = contextvars.ContextVar("agentgauge_trace", default=None)

# USD per 1M tokens: (input, output). Override or extend with register_price().
PRICES: dict[str, tuple[float, float]] = {
    "mock": (0.0, 0.0),
}


def register_price(model: str, input_per_m: float, output_per_m: float) -> None:
    PRICES[model] = (input_per_m, output_per_m)


def current() -> Trace | None:
    return _current.get()


def record_tool(name: str, args: dict[str, Any] | None = None, result: Any = None) -> None:
    t = _current.get()
    if t is not None:
        t.tool_calls.append(ToolCall(name=name, args=args or {}, result=result))


def record_llm(model: str, input_tokens: int, output_tokens: int) -> None:
    t = _current.get()
    if t is None:
        return
    t.input_tokens += input_tokens
    t.output_tokens += output_tokens
    pin, pout = PRICES.get(model, (0.0, 0.0))
    t.cost_usd += (input_tokens * pin + output_tokens * pout) / 1_000_000


def tool(fn):
    """Decorator: every call to the wrapped function is recorded as a tool call."""

    def wrapper(*args, **kwargs):
        result = fn(*args, **kwargs)
        record_tool(fn.__name__, {"args": list(args), **kwargs}, result)
        return result

    wrapper.__name__ = fn.__name__
    wrapper.__doc__ = fn.__doc__
    return wrapper


class _Scope:
    def __init__(self, trace: Trace):
        self.trace = trace
        self.token = None

    def __enter__(self) -> Trace:
        self.token = _current.set(self.trace)
        return self.trace

    def __exit__(self, *exc) -> None:
        _current.reset(self.token)


def scope(trace: Trace) -> _Scope:
    return _Scope(trace)
