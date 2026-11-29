"""Nightly review: read the decision log, measure calibration (Brier), emit a CANDIDATE report.

This never edits the live schema. Promotion of any new schema goes through the AgenKit
gates + shadow run + operator approval (see docs/AGENKIT_PLAN.md).
Label: for each directional decision with p = P(chosen direction), outcome = 1 if the mid
moved in that direction by more than round-trip costs within `horizon` records, else 0.
"""
from __future__ import annotations
import json
import sys
from .config import GateConfig


def load(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def brier(pairs: list[tuple[float, int]]) -> float:
    return sum((p - y) ** 2 for p, y in pairs) / len(pairs) if pairs else float("nan")


def build_pairs(recs: list[dict], horizon: int, cost_bps: float) -> list[tuple[float, int]]:
    out = []
    for i, r in enumerate(recs):
        d = r.get("jev")
        if not d or i + horizon >= len(recs):
            continue
        side = max(d["direction"], key=d["direction"].get)
        if side == "neutral":
            continue
        ret = (recs[i + horizon]["mid"] / r["mid"] - 1) * 1e4 * (1 if side == "long" else -1)
        out.append((d["direction"][side], int(ret > cost_bps)))
    return out


def report(path: str, horizon: int = 20) -> dict:
    cfg = GateConfig()
    recs = load(path)
    pairs = build_pairs(recs, horizon, 2 * (cfg.fee_bps + cfg.slippage_bps))
    bins = {}
    for p, y in pairs:
        b = min(int(p * 10), 9)
        n, s = bins.get(b, (0, 0)); bins[b] = (n + 1, s + y)
    trades = [r for r in recs if r["action"] == "trade"]
    return {"records": len(recs), "scored": len(pairs), "brier": brier(pairs),
            "brier_baseline_0.25": 0.25, "trades": len(trades),
            "reliability": {f"{b/10:.1f}-{(b+1)/10:.1f}": {"n": n, "hit": s / n} for b, (n, s) in sorted(bins.items())},
            "note": "Candidate only. Promote nothing without shadow run + operator approval."}


if __name__ == "__main__":
    print(json.dumps(report(sys.argv[1]), indent=2))
