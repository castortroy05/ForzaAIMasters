# AgenKit six-phase build plan (phase names are the spec's; confirm against the real tool)
Gate at each phase = operator approval. Paths relative to repo root.

| Phase | Deliverable | Files | Status |
|---|---|---|---|
| 1 Spec | Requirements, hard limits, success metrics | `trading_agent/docs/SPEC.md` (to write), `config.py` | limits coded |
| 2 Architecture | BRAIN/REFLEX split, data flow | `trading_agent/docs/RESEARCH.md`, this file | drafted |
| 3 Plan | Task breakdown, data sources, venue choice | `trading_agent/docs/PLAN.md` (to write) | todo |
| 4 Test-first build | State engine, schema, policy, risk, broker, loop | `state_engine.py` `jev_schema.py` `policy.py` `risk.py` `escalation.py` `broker.py` `agent.py`; `tests/test_core.py` | built, 12 tests pass |
| 5 Review | Backtest on recorded books with costs; adversarial review of risk layer | `backtest.py` (todo), `tests/` | todo |
| 6 Ship | Paper run 2+ weeks, then tiny live size | exchange adapter (todo, not written) | blocked on 5 |

## Overnight loop
1. `python -m trading_agent.review decisions.jsonl` writes calibration (Brier vs 0.25 coin-flip baseline, reliability bins).
2. A candidate schema/threshold change is proposed as a file, never applied in place.
3. Candidate runs in shadow (logged, not traded) against the live schema; promote only if Brier improves out-of-sample AND an operator approves via the AgenKit ship gate. Auto-deploying self-edited schemas into a live money loop is deliberately not implemented.
