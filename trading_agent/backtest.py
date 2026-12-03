"""Walk-forward backtest of the REAL agent loop (state engine, gate, Kelly, risk, broker) on real
public candles. Two big caveats, repeated in docs/BACKTEST_RESULTS.md:

1. Jev is NOT tested. No API key/wire format, so a transparent logistic STAND-IN produces the same
   typed Decision. Results validate plumbing, costs and risk behaviour, not Jev's skill.
2. No historical order book. A synthetic one-level book is built from each candle: mid=close,
   assumed spread, imbalance from REAL taker-buy/total volume. Fills use mid +/- assumed slippage.
"""
from __future__ import annotations
import json
import math
import os
import sys
import numpy as np
import pandas as pd
from .agent import Agent
from .broker import PaperBroker
from .config import GateConfig, RiskLimits
from .jev_schema import QUESTIONS, Decision, validate
from .review import brier, build_pairs
from .state_engine import BookSnapshot, StateEngine

DATA = os.path.join(os.path.dirname(__file__), "data")
BAR_MS = 300_000
SPREAD_BPS = {"BTCUSDT": 1.0, "ETHUSDT": 1.5, "SOLUSDT": 3.0}  # ASSUMPTIONS


def load(sym: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(DATA, f"{sym}_5m.csv"))


def to_snaps(df: pd.DataFrame, sym: str) -> list[BookSnapshot]:
    hs = SPREAD_BPS[sym] / 2e4
    tr = (df.taker_buy_v / df.v.replace(0, np.nan)).fillna(0.5).clip(0, 1)
    imb = (2 * tr - 1).to_numpy()
    out = []
    for ts, c, im in zip(df.open_ms.to_numpy() + BAR_MS, df.c.to_numpy(), imb):
        out.append(BookSnapshot(int(ts), int(ts) + 5, ((c * (1 - hs), 1 + im),), ((c * (1 + hs), 1 - im),)))
    return out


class Feat:
    """Features parsed ONLY from the state prompt (what Jev would see) + own history."""
    def __init__(self):
        self.mids, self.imbs = [], []

    def __call__(self, prompt: str) -> np.ndarray | None:
        kv = dict(t.split("=") for t in prompt.split())
        mid, imb, rv = float(kv["mid"]), float(kv["imb"]), float(kv["rv_bps"])
        self.mids.append(mid); self.imbs.append(imb)
        if len(self.mids) < 14:
            return None
        m = self.mids
        mom3 = (m[-1] / m[-4] - 1) * 1e4
        mom12 = (m[-1] / m[-13] - 1) * 1e4
        ema = sum(self.imbs[-12:]) / 12
        return np.array([imb, ema, mom3, mom12, rv, mom12 / (rv + 1e-9)])


class StandIn:
    """Logistic P(up over next H bars). NOT Jev. Fitted on the training window only."""
    def __init__(self, H: int):
        self.H, self.w, self.mu, self.sd, self.feat = H, None, None, None, Feat()
        self.rv_crisis = math.inf

    def fit(self, snaps: list[BookSnapshot]):
        eng, f = StateEngine(), Feat()
        eng.update_account(0, 1.0)
        X, mids, idx = [], [], []
        for i, s in enumerate(snaps):
            st = eng.update(s); mids.append(st.mid)
            x = f(st.to_prompt())
            if x is not None and i + self.H < len(snaps):
                X.append(x); idx.append(i)
        X = np.array(X); m = np.array(mids)
        y = np.array([m[i + self.H] > m[i] for i in idx], float)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = np.c_[np.ones(len(X)), (X - self.mu) / self.sd]
        w = np.zeros(Z.shape[1])
        for _ in range(400):
            p = 1 / (1 + np.exp(-Z @ w))
            w -= 0.5 * (Z.T @ (p - y) / len(y) + 1e-2 * np.r_[0, w[1:]])
        self.w = w
        self.rv_crisis = float(np.quantile(X[:, 4], 0.99))
        self.train_acc = float(((1 / (1 + np.exp(-Z @ w)) > 0.5) == y).mean())
        return self

    def decide(self, prompt: str) -> Decision:
        x = self.feat(prompt)
        p = 0.5 if x is None else float(1 / (1 + np.exp(-(self.w[0] + self.w[1:] @ ((x - self.mu) / self.sd)))))
        rv = float(dict(t.split("=") for t in prompt.split())["rv_bps"])
        conf = max(p, 1 - p)
        q = 3 if conf >= 0.58 else 2 if conf >= 0.55 else 1 if conf >= 0.52 else 0
        d = lambda opts, top: {o: (1.0 if o == top else 0.0) for o in opts}
        return validate({
            "regime": d(QUESTIONS["regime"], "crisis" if rv > self.rv_crisis else "trending"),
            "direction": {"long": p, "short": 1 - p, "neutral": 0.0},
            "toxic_flow": d(QUESTIONS["toxic_flow"], "false"),
            "setup_quality": d(QUESTIONS["setup_quality"], str(q)),
            "risk_state": d(QUESTIONS["risk_state"], "safe")})


class RandomModel(StandIn):
    """Null control: same plumbing, random P(up) with a similar spread of confidence."""
    def __init__(self, base: StandIn, seed: int):
        self.__dict__.update(base.__dict__); self.rng = np.random.default_rng(seed); self.feat = Feat()

    def decide(self, prompt: str) -> Decision:
        self.feat(prompt)
        p = float(np.clip(self.rng.normal(0.5, 0.04), 0.01, 0.99))
        conf = max(p, 1 - p)
        q = 3 if conf >= 0.58 else 2 if conf >= 0.55 else 1 if conf >= 0.52 else 0
        d = lambda opts, top: {o: (1.0 if o == top else 0.0) for o in opts}
        return validate({"regime": d(QUESTIONS["regime"], "trending"),
                         "direction": {"long": p, "short": 1 - p, "neutral": 0.0},
                         "toxic_flow": d(QUESTIONS["toxic_flow"], "false"),
                         "setup_quality": d(QUESTIONS["setup_quality"], str(q)),
                         "risk_state": d(QUESTIONS["risk_state"], "safe")})


def run(model, snaps, cfg: GateConfig, equity0=10_000.0):
    limits = RiskLimits(kill_file="/nonexistent/KILL")
    ag = Agent(model, PaperBroker(cfg, equity0), cfg, limits, log_path=None)
    recs, eq_curve, trades, entry_eq, day_last = [], [], [], None, None
    for s in snaps:
        day = str(s.ts_ms // 86_400_000)
        r = ag.on_snapshot(s, day)
        recs.append(r)
        eq = ag.broker.equity(r["mid"])
        if r["action"] == "trade":
            entry_eq = eq
        elif r["action"] in ("exit", "flatten") and entry_eq is not None:
            trades.append((eq - entry_eq) / equity0); entry_eq = None
        eq_curve.append(eq)
    eq = np.array(eq_curve)
    daily = pd.Series(eq).groupby(np.arange(len(eq)) // 288).last()
    dr = daily.pct_change().dropna()
    dd = float(((np.maximum.accumulate(eq) - eq) / np.maximum.accumulate(eq)).max())
    return {"ret": eq[-1] / equity0 - 1, "max_dd": dd, "n_trades": len(trades),
            "win_rate": float(np.mean([t > 0 for t in trades])) if trades else float("nan"),
            "avg_trade_pct": float(np.mean(trades)) if trades else 0.0,
            "sharpe": float(dr.mean() / dr.std() * math.sqrt(365)) if dr.std() > 0 else 0.0,
            "killed": ag.risk.killed, "_trades": trades, "_recs": recs}


def strip(d):
    return {k: v for k, v in d.items() if not k.startswith("_")}


def main(H=12):
    out = {}
    for sym in ("BTCUSDT", "ETHUSDT", "SOLUSDT"):
        df = load(sym); snaps = to_snaps(df, sym); cut = len(snaps) // 2
        model = StandIn(H).fit(snaps[:cut]); test = snaps[cut:]
        bh = float(df.c.iloc[-1] / df.c.iloc[cut] - 1)
        res = {"test_days": round(len(test) / 288, 1), "buy_hold": bh, "train_acc": model.train_acc, "by_conf_gate": {}}
        for thr in (0.80, 0.60, 0.55, 0.53):
            cfg = GateConfig(min_direction_conf=thr, min_setup_quality=0 if thr < 0.55 else 2, max_hold_bars=H)
            model.feat = Feat()
            r = run(model, test, cfg)
            res["by_conf_gate"][str(thr)] = strip(r)
            if thr == 0.55:
                pairs = build_pairs(r["_recs"], H, 2 * (cfg.fee_bps + cfg.slippage_bps))
                res["brier_all_bars_cost_adjusted"] = brier(pairs)
                res["brier_n"] = len(pairs)
                res["_trades_055"] = r["_trades"]
                nulls = []
                for sd in range(20):
                    nulls.append(run(RandomModel(model, sd), test, cfg)["ret"])
                res["null_ret_mean"], res["null_ret_sd"] = float(np.mean(nulls)), float(np.std(nulls))
                res["null_pct_beating_model"] = float(np.mean([n >= r["ret"] for n in nulls]))
        # cost sensitivity at 0.55
        res["cost_sens_ret"] = {}
        for fee, slip in ((0, 0), (2.5, 1.5), (5, 3), (10, 6)):
            cfg = GateConfig(min_direction_conf=0.55, max_hold_bars=H, fee_bps=fee, slippage_bps=slip)
            model.feat = Feat(); res["cost_sens_ret"][f"{fee}+{slip}bps/side"] = run(model, test, cfg)["ret"]
        out[sym] = res
    return out


if __name__ == "__main__":
    o = main()
    for v in o.values():
        v.pop("_trades_055", None)
    print(json.dumps(o, indent=1, default=float))
