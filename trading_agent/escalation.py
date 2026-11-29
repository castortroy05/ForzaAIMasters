"""Escalate to the BRAIN (Opus) only when the REFLEX is unsure or the regime is crisis.

Escalation can only make the system MORE conservative: its verdict set is {proceed, hold,
flatten}. It cannot raise size or touch limits. Any failure or timeout resolves to `hold`.
"""
from __future__ import annotations
from typing import Callable, Literal
from .jev_schema import Decision

Verdict = Literal["proceed", "hold", "flatten"]


def needs_escalation(d: Decision, below_conf: float) -> bool:
    return d.direction[1] < below_conf or d.regime == "crisis"


def escalate(d: Decision, state_text: str, brain: Callable[[str, Decision], Verdict] | None) -> Verdict:
    if brain is None:
        return "flatten" if d.regime == "crisis" else "hold"
    try:
        v = brain(state_text, d)
        return v if v in ("proceed", "hold", "flatten") else "hold"
    except Exception:
        return "hold"
