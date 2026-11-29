# Research layer (status: PARTIAL, by design)

## Regime snapshot, as of 2026-11-28/29
Sourced from secondary newsletters/aggregators found by web search, NOT primary exchange/DefiLlama/CoinGlass pulls. Treat as approximate and re-pull from primary APIs before use.
- BTC ~ $59.5k-59.9k, ETH ~ $1.66k (Nov 28 price table; eurasiabusinessnews.com, 2026-11-28).
- Total crypto futures OI ~ $102.1B, -2.5% on Nov 27; ETH futures OI -7.1% to ~$20.0B. BTC/ETH funding near neutral (~+0.001% to +0.005%). Nov 27 liquidations ~$242M-$429M depending on source/window, mostly shorts.
- Stablecoin supply ~ $280-283B, down over 7d/90d (sources disagree).
- U.S. spot BTC ETFs: ~$1.8B outflows over three days (Goodman Macro, 2026-11-25).
- Reading (ESTIMATE): leveraged risk-off / deleveraging regime with shrinking stablecoin liquidity. Not a regime where "buy dips" has an obvious edge. Dominance and macro were not checked.

## Finalists: NOT PRODUCED
I did not generate the 5-10 asymmetric setups. Doing it honestly needs per-token primary data (unlock schedules, protocol revenue/fees/TVL, holder concentration, catalyst dates), and I only have secondary search snippets. Listing tickers with theses from memory would be invention, and my knowledge predates this market. Use `finalist_template.md` and fill it from primary sources (DefiLlama, Token Terminal, Tokenomist, project governance forums, on-chain explorers), with dates.

## Verification gaps found
- **agenkit.xyz**: a search found no page for it. Unrelated projects named AgenKit/AgentKit exist (e.g. PyPI `agenkit`, a different toolkit). I did not install anything. Inspect the site/repo yourself and confirm it is what you intend before running its installer in this repo.
- **Jev**: real per TypeSafe AI ("System One" decision model; launch reported 2026-09-15; Vercel AI Gateway id `typesafe-ai/jev`). Vendor speed/cost claims (e.g. ~81 ms) are unverified. The HTTP wire format in `jev_schema.py` is an assumption flagged `UNVERIFIED`; confirm against console.typesafe.ai docs.
