"""Hard deterministic risk layer. Nothing here reads model output except the order request.

check() is called before EVERY order. Reduce-only orders are always allowed so a halted
system can still flatten. The kill switch latches: only an operator calling reset() clears it.
"""
from __future__ import annotations
import os
from dataclasses import dataclass
from .config import RiskLimits


@dataclass(frozen=True)
class Verdict:
    allowed: bool
    notional: float   # signed notional approved (may be clamped smaller than requested)
    reason: str


class RiskManager:
    def __init__(self, limits: RiskLimits, equity: float, day: str):
        self.l = limits
        self.peak = equity
        self.day, self.day_start_equity = day, equity
        self.killed = False
        self.kill_reason = ""

    def arm_kill(self, reason: str) -> None:
        self.killed, self.kill_reason = True, reason

    def reset(self) -> None:  # operator only
        self.killed, self.kill_reason = False, ""

    def mark(self, equity: float, day: str) -> None:
        if day != self.day:
            self.day, self.day_start_equity = day, equity
        self.peak = max(self.peak, equity)
        if self.peak > 0 and (self.peak - equity) / self.peak >= self.l.max_drawdown:
            self.arm_kill(f"max drawdown {self.l.max_drawdown:.0%} hit")
        if self.day_start_equity > 0 and (self.day_start_equity - equity) / self.day_start_equity >= self.l.max_daily_loss:
            self.arm_kill("max daily loss hit")

    def check(self, order_notional: float, position_notional: float, equity: float) -> Verdict:
        if os.path.exists(self.l.kill_file):
            self.arm_kill("kill file present")
        reduces = abs(position_notional + order_notional) < abs(position_notional)
        if self.killed:
            return Verdict(reduces, order_notional if reduces else 0.0,
                           "killed: reduce-only" if reduces else f"killed: {self.kill_reason}")
        if reduces:
            return Verdict(True, order_notional, "reduce")
        cap_order = self.l.max_order_notional * equity
        cap_pos = self.l.max_position_notional * equity
        sign = 1 if order_notional >= 0 else -1
        room = max(0.0, cap_pos - sign * position_notional) if sign * position_notional >= 0 \
            else cap_pos + abs(position_notional)
        n = sign * min(abs(order_notional), cap_order, room)
        if n == 0:
            return Verdict(False, 0.0, "no room under position cap")
        return Verdict(True, n, "ok" if n == order_notional else "clamped")
