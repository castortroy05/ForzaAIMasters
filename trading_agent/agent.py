"""Live loop: snapshot -> state -> Jev -> (escalate?) -> gate -> size -> risk -> broker -> log."""
from __future__ import annotations
import json
import time
from typing import Callable
from .broker import PaperBroker
from .config import GateConfig, RiskLimits
from .escalation import escalate, needs_escalation
from .jev_schema import JevClient
from .policy import gate
from .risk import RiskManager
from .state_engine import BookSnapshot, StateEngine


class Agent:
    def __init__(self, jev: JevClient, broker: PaperBroker, gate_cfg: GateConfig, limits: RiskLimits,
                 brain: Callable | None = None, log_path: str | None = "decisions.jsonl", day: str = "d0"):
        self.jev, self.broker, self.cfg = jev, broker, gate_cfg
        self.engine = StateEngine()
        self.risk = RiskManager(limits, broker.cash, day)
        self.brain, self.log_path, self.day = brain, log_path, day
        self.entry_px, self.bars_held = 0.0, 0

    def _log(self, rec: dict) -> None:
        if self.log_path is None:
            return
        with open(self.log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def on_snapshot(self, snap: BookSnapshot, day: str | None = None) -> dict:
        day = day or self.day
        st = self.engine.update(snap)  # raises on causality violations -> caller must skip
        eq = self.broker.equity(st.mid)
        self.engine.update_account(self.broker.qty, eq)
        self.risk.mark(eq, day)
        rec = {"ts": st.ts_ms, "mid": st.mid, "equity": eq, "action": "none", "reason": ""}
        pos = self.broker.position_notional(st.mid)
        if pos != 0:  # deterministic exits: hard stop and time stop, never model-driven
            self.bars_held += 1
            adverse = (-1 if pos > 0 else 1) * (st.mid / self.entry_px - 1) * 1e4
            if adverse >= self.cfg.stop_bps or self.bars_held >= self.cfg.max_hold_bars:
                self.broker.flatten(st.mid)
                rec.update(action="exit", reason="stop" if adverse >= self.cfg.stop_bps else "time")
                self._log(rec); return rec

        if self.risk.killed or self.risk.check(0, pos, eq).reason.startswith("killed"):
            if pos != 0:
                v = self.risk.check(-pos, pos, eq)
                if v.allowed:
                    self.broker.flatten(st.mid)
                    rec.update(action="flatten", reason="kill switch")
            self._log(rec); return rec

        try:
            d = self.jev.decide(st.to_prompt())
        except Exception as e:  # model unavailable => fail safe: no new risk
            rec.update(reason=f"jev error: {type(e).__name__}"); self._log(rec); return rec
        rec["jev"] = d.probs

        if needs_escalation(d, self.cfg.escalate_below_conf):
            v = escalate(d, st.to_prompt(), self.brain)
            rec["escalation"] = v
            if v == "flatten" and pos != 0:
                r = self.risk.check(-pos, pos, eq)
                if r.allowed:
                    self.broker.flatten(st.mid); rec["action"] = "flatten"
            if v != "proceed" or d.regime == "crisis":
                self._log(rec); return rec

        intent = gate(d, self.cfg)
        if intent is None:
            rec["reason"] = "gate closed"; self._log(rec); return rec
        if pos != 0:
            rec["reason"] = "holding"; self._log(rec); return rec
        target = intent.side * intent.frac_equity * eq
        r = self.risk.check(target - pos, pos, eq)
        rec["risk"] = r.reason
        if r.allowed and r.notional != 0:
            self.broker.trade(r.notional, st.mid)
            self.entry_px, self.bars_held = st.mid, 0
            rec.update(action="trade", side=intent.side, p=intent.p, notional=r.notional)
        self._log(rec)
        return rec
