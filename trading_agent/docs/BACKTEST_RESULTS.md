# Backtest results (2026-12-03) — VERDICT: NOT a success; do not fund

## What was tested
- **Data (real, public):** Binance spot 5-minute klines via the public market-data mirror data-api.binance.vision, BTCUSDT/ETHUSDT/SOLUSDT, 2026-06-06 to 2026-12-03 (51,840 bars each, no gaps). Fetch: `python -m trading_agent.data 180 5m` (data is git-ignored).
- **Walk-forward:** model fit on first 90 days only; results are on the unseen last 90 days. All three assets fell hard in that window (buy-and-hold: BTC -26.6%, ETH -33.8%, SOL -31.6%). One bear regime; no bull or chop sample.
- **Code under test:** the real `Agent` loop (state engine, gate, cost-adjusted quarter Kelly, risk layer, stop/time exits, paper broker; 8 bps per side fee+slippage).
- **NOT tested — Jev.** There is no key or confirmed API format, so a logistic stand-in (features: order-flow imbalance, 3/12-bar momentum, volatility) emits the same typed decision. This checks plumbing, costs and risk. It says nothing about Jev's skill.
- **Synthetic book (ASSUMPTION):** no historical order book exists in this data. Book = close +/- assumed spread, imbalance from real taker-buy share. Fills at mid +/- slippage.

## Results (test window, 90 days, $10k paper equity)
| | BTC | ETH | SOL |
|---|---|---|---|
| Spec gate (conf > 0.80): trades | 0 | 1 | 0 |
| Effective gate (conf >= 0.60): return | -1.08% | -6.42% | -4.01% |
| trades / win rate | 59 / 46% | 285 / 41% | 164 / 37% |
| max drawdown | 1.4% | 6.7% | 4.2% |
| Sharpe (ann.) | -3.2 | -10.4 | -6.6 |
| Brier, all bars, cost-adjusted label (0.25 = coin flip) | 0.259 | 0.263 | 0.257 |
| Random-signal control (20 seeds), mean return | -4.4% | -4.4% | -4.5% |

Risk layer: never tripped; max drawdown stayed well under 15%. Stop and time exits worked as coded.

## Reading it honestly
1. **The spec gate (>0.80) almost never fires** (0-1 trades in 90 days). Stand-in confidence reached >0.60 on only ~3.6% of bars. Gate sweeps below 0.60 returned identical results because the escalation rule (conf < 0.60 goes to Opus, default hold) already blocks them. That is the system working as designed, not a result.
2. **No edge.** Brier is at or above the 0.25 coin-flip baseline on all three, i.e. no calibration advantage. Net per trade is negative; the bootstrap says so with confidence for ETH and SOL.
3. **Costs dominate.** Random trading lost ~4.4%. The stand-in lost less than random on BTC/SOL only by trading less. At zero cost the stand-in is still slightly negative, so the signal has no gross edge to protect.
4. The model beat the random control on BTC (0% of nulls did better) but lost to it on ETH (95% of nulls did better). With one regime and 3 assets that is noise, not evidence.

## Extrapolation (linear, with uncertainty; NOT a forecast)
Bootstrapped mean net return per trade (% of equity, 90% CI), scaled by trades per year:
- BTC: -0.010% [-0.024, +0.004] -> about -2.5%/yr [-5.7, +0.8]
- ETH: -0.015% [-0.022, -0.008] -> about -17%/yr [-25, -9]
- SOL: -0.017% [-0.029, -0.004] -> about -11%/yr [-19, -3]

Extrapolating assumes the next year resembles these 90 bear-market days, that costs stay at 8 bps/side, and that trades are independent. None of that holds reliably. The only defensible conclusion: **this configuration has no demonstrated positive expectancy, so there is nothing profitable to extrapolate.**

## Gate to move to small real funds (proposed; you decide)
Do not fund yet. Required first:
1. Run the actual Jev (key + verified wire format) on recorded L2 order books (not candles), including a bull/chop period; target Brier clearly below 0.25 out-of-sample, positive net expectancy with a CI excluding zero after realistic costs, at least ~200 trades.
2. 2+ weeks live paper trading against a real feed with real fills compared to the paper model.
3. Then only an amount you can lose entirely, hard limits unchanged, kill switch tested end-to-end on the venue.
