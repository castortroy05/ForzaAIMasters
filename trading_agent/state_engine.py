"""Deterministic state engine: order book -> compact numeric snapshot (<400 tokens).

Causality: a snapshot may only use data with exchange timestamp <= the snapshot's own
timestamp, timestamps must strictly increase, and a book stamped later than the local
receive time (beyond clock skew tolerance) is rejected as impossible.
Mid, spread, imbalance, realized vol, inventory and drawdown are computed here, never by a model.
"""
from __future__ import annotations
import math
from collections import deque
from dataclasses import dataclass, field

Level = tuple[float, float]  # (price, size)


class CausalityError(ValueError):
    pass


@dataclass(frozen=True)
class BookSnapshot:
    ts_ms: int                 # exchange timestamp
    recv_ms: int               # local receive timestamp
    bids: tuple[Level, ...]    # best first
    asks: tuple[Level, ...]


@dataclass(frozen=True)
class State:
    ts_ms: int
    mid: float
    spread_bps: float
    imbalance: float           # (bidvol - askvol)/(bidvol + askvol) over top N levels, in [-1, 1]
    rv_bps: float              # stdev of log mid returns over window, bps per snapshot
    inventory: float           # signed position in base units
    inventory_notional_frac: float
    drawdown: float            # fraction below peak equity
    age_ms: int                # recv - exchange; staleness

    def to_prompt(self) -> str:
        return (f"t={self.ts_ms} mid={self.mid:.4f} spr_bps={self.spread_bps:.2f} "
                f"imb={self.imbalance:+.3f} rv_bps={self.rv_bps:.2f} "
                f"inv={self.inventory:+.4f} inv_frac={self.inventory_notional_frac:+.3f} "
                f"dd={self.drawdown:.4f} age_ms={self.age_ms}")


@dataclass
class StateEngine:
    depth: int = 5
    vol_window: int = 50
    skew_tolerance_ms: int = 250
    _last_ts: int | None = None
    _mids: deque = field(default_factory=deque)
    _inventory: float = 0.0
    _equity: float = 0.0
    _peak: float = 0.0

    def update_account(self, inventory: float, equity: float) -> None:
        self._inventory = inventory
        self._equity = equity
        self._peak = max(self._peak, equity)

    def update(self, snap: BookSnapshot) -> State:
        if snap.recv_ms + self.skew_tolerance_ms < snap.ts_ms:
            raise CausalityError("book timestamp is in the future of its receive time")
        if self._last_ts is not None and snap.ts_ms <= self._last_ts:
            raise CausalityError("non-increasing timestamp")
        bids, asks = snap.bids[: self.depth], snap.asks[: self.depth]
        if not bids or not asks:
            raise ValueError("empty book side")
        bb, ba = bids[0][0], asks[0][0]
        if bb >= ba:
            raise ValueError("crossed book")
        self._last_ts = snap.ts_ms
        mid = (bb + ba) / 2
        self._mids.append(mid)
        while len(self._mids) > self.vol_window + 1:
            self._mids.popleft()
        bv, av = sum(s for _, s in bids), sum(s for _, s in asks)
        imb = (bv - av) / (bv + av) if bv + av > 0 else 0.0
        dd = 0.0 if self._peak <= 0 else max(0.0, (self._peak - self._equity) / self._peak)
        inv_frac = (self._inventory * mid / self._equity) if self._equity > 0 else 0.0
        return State(snap.ts_ms, mid, (ba - bb) / mid * 1e4, imb, self._rv_bps(),
                     self._inventory, inv_frac, dd, snap.recv_ms - snap.ts_ms)

    def _rv_bps(self) -> float:
        m = list(self._mids)
        if len(m) < 3:
            return 0.0
        r = [math.log(b / a) for a, b in zip(m, m[1:])]
        mu = sum(r) / len(r)
        return math.sqrt(sum((x - mu) ** 2 for x in r) / (len(r) - 1)) * 1e4
