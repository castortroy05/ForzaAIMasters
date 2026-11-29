"""Paper broker with fee and slippage. No live execution exists in this package."""
from __future__ import annotations
from dataclasses import dataclass
from .config import GateConfig


@dataclass
class PaperBroker:
    cfg: GateConfig
    cash: float
    qty: float = 0.0
    last_mid: float = 0.0

    def equity(self, mid: float) -> float:
        return self.cash + self.qty * mid

    def position_notional(self, mid: float) -> float:
        return self.qty * mid

    def trade(self, notional: float, mid: float) -> float:
        """Fill a signed notional at mid +/- slippage, charging fee. Returns filled qty."""
        if notional == 0:
            return 0.0
        slip = self.cfg.slippage_bps / 1e4
        px = mid * (1 + slip) if notional > 0 else mid * (1 - slip)
        q = notional / px
        self.cash -= q * px + abs(q * px) * self.cfg.fee_bps / 1e4
        self.qty += q
        self.last_mid = mid
        return q

    def flatten(self, mid: float) -> float:
        """Close the whole position exactly (quantity-based, so slippage cannot overshoot)."""
        if self.qty == 0:
            return 0.0
        slip = self.cfg.slippage_bps / 1e4
        px = mid * (1 - slip) if self.qty > 0 else mid * (1 + slip)
        self.cash += self.qty * px - abs(self.qty * px) * self.cfg.fee_bps / 1e4
        q, self.qty, self.last_mid = self.qty, 0.0, mid
        return -q
