"""Fetch public spot klines (no API key) and cache as CSV.

Source: data-api.binance.vision (Binance's public market-data mirror), BTCUSDT/ETHUSDT/SOLUSDT.
Columns kept: open_ms, o, h, l, c, volume, taker_buy_volume (real aggressor-flow data).
There is NO historical order book here; backtest.py builds a synthetic book from candles.
"""
from __future__ import annotations
import csv
import json
import os
import subprocess
import sys

HOST = "https://data-api.binance.vision/api/v3/klines"
OUT = os.path.join(os.path.dirname(__file__), "data")


def fetch(symbol: str, interval: str, start_ms: int, end_ms: int) -> list[list]:
    rows, cur = [], start_ms
    while cur < end_ms:
        url = f"{HOST}?symbol={symbol}&interval={interval}&startTime={cur}&endTime={end_ms}&limit=1000"
        out = subprocess.run(["curl", "-s", "-m", "30", url], capture_output=True, text=True, check=True).stdout
        page = json.loads(out)
        if not page:
            break
        rows += page
        cur = page[-1][0] + 1
    return rows


def save(symbol: str, interval: str, rows: list[list]) -> str:
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"{symbol}_{interval}.csv")
    with open(p, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["open_ms", "o", "h", "l", "c", "v", "taker_buy_v"])
        for r in rows:
            w.writerow([r[0], r[1], r[2], r[3], r[4], r[5], r[9]])
    return p


if __name__ == "__main__":
    import time
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 180
    interval = sys.argv[2] if len(sys.argv) > 2 else "5m"
    end = int(time.time() * 1000); start = end - days * 86_400_000
    for sym in ("BTCUSDT", "ETHUSDT", "SOLUSDT"):
        rows = fetch(sym, interval, start, end)
        print(sym, len(rows), save(sym, interval, rows))
