from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class RiskLimits:
    """Hard limits. Enforced in risk.py. No model output can change these at runtime."""
    max_drawdown: float = 0.15          # fraction of peak equity -> latches kill switch
    max_position_notional: float = 0.25  # fraction of equity, absolute |position|
    max_daily_loss: float = 0.03        # fraction of day-start equity -> latches for the day
    max_order_notional: float = 0.10    # fraction of equity per single order
    kill_file: str = "KILL"             # if this path exists, trading halts


@dataclass(frozen=True)
class GateConfig:
    """Entry gate and sizing. Values come from the operator spec."""
    min_setup_quality: int = 2
    min_direction_conf: float = 0.80    # strictly greater than
    escalate_below_conf: float = 0.60
    kelly_fraction: float = 0.25        # quarter Kelly = hard cap on the multiplier
    reward_risk: float = 1.5            # b in Kelly; ASSUMPTION, must be calibrated from backtest
    fee_bps: float = 5.0                # ASSUMPTION per side
    slippage_bps: float = 3.0           # ASSUMPTION per side
    stop_bps: float = 50.0              # hard stop distance from entry (code-enforced)
    max_hold_bars: int = 12             # time exit; bars of whatever cadence feeds the agent
