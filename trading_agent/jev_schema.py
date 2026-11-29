"""Jev decision schema + client adapter.

Jev (TypeSafe AI, "System One") takes unstructured state plus typed questions and returns
per-option probabilities. The exact wire format was NOT verified from a primary source when
this was written (see docs/RESEARCH.md). HttpJevClient therefore isolates all wire assumptions
in two small methods (_build_payload / _parse); confirm them against console.typesafe.ai docs
before use. Everything downstream consumes the neutral `Decision` type.
"""
from __future__ import annotations
import json
import os
import urllib.request
from dataclasses import dataclass
from typing import Protocol

QUESTIONS: dict[str, list[str]] = {
    "regime": ["trending", "mean_reverting", "high_vol", "crisis"],
    "direction": ["long", "short", "neutral"],
    "toxic_flow": ["true", "false"],
    "setup_quality": ["0", "1", "2", "3"],
    "risk_state": ["safe", "near_limit", "reduce"],
}


@dataclass(frozen=True)
class Decision:
    probs: dict[str, dict[str, float]]   # question -> option -> probability

    def top(self, q: str) -> tuple[str, float]:
        o = max(self.probs[q], key=self.probs[q].get)
        return o, self.probs[q][o]

    @property
    def regime(self) -> str: return self.top("regime")[0]
    @property
    def direction(self) -> tuple[str, float]: return self.top("direction")
    @property
    def toxic(self) -> bool: return self.top("toxic_flow")[0] == "true"
    @property
    def setup_quality(self) -> int: return int(self.top("setup_quality")[0])
    @property
    def risk_state(self) -> str: return self.top("risk_state")[0]


def validate(probs: dict) -> Decision:
    """Reject malformed model output instead of guessing."""
    out = {}
    for q, opts in QUESTIONS.items():
        if q not in probs:
            raise ValueError(f"missing question {q}")
        p = {o: float(probs[q][o]) for o in opts}
        s = sum(p.values())
        if any(v < 0 for v in p.values()) or abs(s - 1.0) > 0.02:
            raise ValueError(f"{q}: probabilities invalid (sum={s})")
        out[q] = {o: v / s for o, v in p.items()}
    return Decision(out)


class JevClient(Protocol):
    def decide(self, state_text: str) -> Decision: ...


class HttpJevClient:
    def __init__(self, url: str | None = None, model: str = "jev-latest",
                 key_env: str = "TYPESAFE_API_KEY", timeout_s: float = 2.0):
        self.url = url or os.environ.get("JEV_URL", "https://api.typesafe.ai/v1/systemone")  # UNVERIFIED
        self.model, self.key_env, self.timeout = model, key_env, timeout_s

    def _build_payload(self, state_text: str) -> dict:  # UNVERIFIED shape: adjust to official docs
        return {"model": self.model, "state": state_text,
                "questions": [{"id": q, "options": o} for q, o in QUESTIONS.items()]}

    def _parse(self, body: dict) -> dict:  # UNVERIFIED shape
        return body["answers"]

    def decide(self, state_text: str) -> Decision:
        req = urllib.request.Request(
            self.url, data=json.dumps(self._build_payload(state_text)).encode(),
            headers={"Authorization": f"Bearer {os.environ[self.key_env]}",
                     "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return validate(self._parse(json.load(r)))
