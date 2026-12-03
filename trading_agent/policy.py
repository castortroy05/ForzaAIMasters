"""Gate + sizing. Pure functions; thresholds from GateConfig."""
from __future__ import annotations
from dataclasses import dataclass
from .config import GateConfig
from .jev_schema import Decision


@dataclass(frozen=True)
class Intent:
    side: int           # +1 long, -1 short
    frac_equity: float  # target notional as fraction of equity (before risk clamp)
    p: float


def kelly_fraction(p: float, b: float) -> float:
    """Full-Kelly fraction for win prob p and payoff ratio b. Negative edge -> 0."""
    return max(0.0, (p * b - (1 - p)) / b)


def cost_adjusted_b(cfg: GateConfig, stop_bps: float) -> float:
    """Shrink payoff ratio by round-trip costs expressed in units of the stop distance."""
    cost = 2 * (cfg.fee_bps + cfg.slippage_bps)
    return max(0.0, (cfg.reward_risk * stop_bps - cost) / (stop_bps + cost))


def gate(d: Decision, cfg: GateConfig, stop_bps: float | None = None) -> Intent | None:
    stop_bps = cfg.stop_bps if stop_bps is None else stop_bps
    side_name, p = d.direction
    if side_name == "neutral" or d.toxic or d.regime == "crisis":
        return None
    if d.setup_quality < cfg.min_setup_quality or p <= cfg.min_direction_conf:
        return None
    if d.risk_state != "safe":
        return None
    b = cost_adjusted_b(cfg, stop_bps)
    f = kelly_fraction(p, b) * cfg.kelly_fraction
    if f <= 0:
        return None
    # stop_bps converts a risk fraction to notional: risking f of equity at stop_bps distance
    notional = f / (stop_bps / 1e4)
    return Intent(1 if side_name == "long" else -1, notional, p)
