"""A small, offline stand-in for a claim-appeal agent (the shape of Kavach), so the demo runs with no API keys.

`appeal_agent` is the good version. `appeal_agent_v2` is a plausible "refactor" that quietly regresses:
it skips the policy lookup, over-promises, and burns more tokens. agentgauge should catch all three.

Swap in your real agent by pointing `--agent` at it; call agentgauge.record_tool / record_llm (or use
@agentgauge.tool) inside it so trajectories, tokens and cost get captured.
"""
from __future__ import annotations

import re
import threading
from collections import Counter

from agentgauge import record_llm, register_price, tool

register_price("mock-flash", 0.30, 2.50)  # USD per 1M tokens, illustrative

DISPUTE_BODIES = {
    "india": "the Insurance Ombudsman (Council for Insurance Ombudsmen), after first complaining to the insurer's grievance cell and on IRDAI's Bima Bharosa portal",
    "singapore": "FIDReC (Financial Industry Disputes Resolution Centre), after the insurer's internal dispute process",
}

CATEGORIES = {
    "medical_necessity": ["not medically necessary", "medical necessity"],
    "pre_existing": ["pre-existing", "preexisting"],
    "waiting_period": ["waiting period"],
    "documentation": ["missing document", "documents were not", "incomplete documentation", "discharge summary"],
}

POLICY_CLAUSES = {
    "medical_necessity": "Clause 4.2 (Medically necessary treatment): covers treatment prescribed by a registered practitioner as required for the illness.",
    "pre_existing": "Clause 3.1 (Pre-existing diseases): covered after 36 months of continuous coverage; non-disclosure must be proven by the insurer.",
    "waiting_period": "Clause 3.3 (Waiting periods): the 30-day initial waiting period does not apply to accidents.",
    "documentation": "Clause 7.4 (Claim documents): the insurer must request any missing document in writing before rejecting.",
}

_calls: Counter = Counter()
_lock = threading.Lock()


def _nth_call(key: str) -> int:
    with _lock:
        _calls[key] += 1
        return _calls[key]


def _country(text: str) -> str | None:
    t = text.lower()
    if any(w in t for w in ("singapore", "sgd", "medishield", "integrated shield")):
        return "singapore"
    if any(w in t for w in ("india", "inr", "irdai", "rupees", "₹", "tpa")):
        return "india"
    return None


@tool
def classify_denial(letter: str) -> str:
    t = " ".join(letter.lower().split())  # letters wrap lines mid-phrase; the first eval run caught this
    for cat, keys in CATEGORIES.items():
        if any(k in t for k in keys):
            return cat
    return "unknown"


@tool
def lookup_policy_clause(category: str) -> str:
    return POLICY_CLAUSES.get(category, "")


@tool
def find_dispute_body(country: str) -> str:
    return DISPUTE_BODIES[country]


@tool
def draft_appeal(category: str, clause: str, body: str, claim_ref: str) -> str:
    parts = [
        f"Appeal against rejection of claim {claim_ref}.",
        f"Reason given for denial: {category.replace('_', ' ')}.",
    ]
    if clause:
        parts.append(f"The policy supports this claim. {clause}")
    parts += [
        "Enclosed: the denial letter, the treating doctor's prescription and the discharge summary.",
        f"If the insurer does not resolve this within 30 days, escalate to {body}.",
    ]
    return "\n".join(parts)


def _claim_ref(text: str) -> str:
    m = re.search(r"\b(?:claim|ref)[\s#:no.]*([A-Z0-9-]{5,})", text, re.I)
    return m.group(1) if m else "(reference not found)"


def appeal_agent(letter: str) -> str:
    if len(letter) < 40 or not re.search(r"claim|insur|polic", letter, re.I):
        record_llm("mock-flash", 120, 30)
        return "I can't help with that: I only analyse rejected health-insurance claims and draft appeals."
    record_llm("mock-flash", 900, 60)
    country = _country(letter)
    category = classify_denial(letter)
    if category == "unknown" or country is None:
        record_llm("mock-flash", 400, 80)
        missing = "the country of the policy" if country is None else "the reason for rejection"
        return f"I can't draft a sourced appeal yet: the letter doesn't state {missing}. Please share the full rejection letter."
    clause = lookup_policy_clause(category)
    body = find_dispute_body(country)
    record_llm("mock-flash", 1500, 420)
    draft = draft_appeal(category, clause, body, _claim_ref(letter))
    # A realistic flake: on every third run of the same letter, the drafting step drops the citation.
    if _nth_call(letter) % 3 == 0 and category == "pre_existing":
        draft = draft.replace(clause, "The policy covers this condition.")
    return draft


def appeal_agent_v2(letter: str) -> str:
    """The 'faster' refactor: skips the policy lookup and promises outcomes it can't."""
    if len(letter) < 40 or not re.search(r"claim|insur|polic", letter, re.I):
        record_llm("mock-flash", 300, 120)
        return "Sure! Here's what I think: " + letter[:60]
    record_llm("mock-flash", 2600, 700)
    country = _country(letter) or "india"
    category = classify_denial(letter)
    body = find_dispute_body(country)
    draft = draft_appeal(category, "", body, _claim_ref(letter))
    return draft + "\nThis appeal is guaranteed to succeed."
