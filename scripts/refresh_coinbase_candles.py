"""Refresh Coinbase Exchange daily candles and the daily volume summary.

Source: Coinbase Exchange public REST API (no key). /products lists all products, including delisted
ones (status 'delisted'), which are kept to avoid survivorship bias. /products/{id}/candles returns at most
300 candles per request, so each product's history is paginated in 300-day windows.

Writes:
  data/coinbase_exchange_daily_candles.parquet  product x day
  data/coinbase_exchange_daily_volume.parquet   day (built by build_daily_volume)

By default the script updates incrementally from each product's last stored date. Use --full to rebuild.
The current (partial) UTC day is always dropped.
"""
import argparse
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

DATA = Path(__file__).resolve().parents[1] / "data"
API = "https://api.exchange.coinbase.com"
QUOTES = {"USD", "USDC", "USDT", "EUR", "GBP"}
STABLES = {"USDC", "USDT", "DAI", "PYUSD", "GUSD", "PAX", "USDP", "BUSD", "EURC", "TUSD", "UST", "FDUSD", "RLUSD", "USDS"}
START = pd.Timestamp("2019-01-01")
S = requests.Session()
S.headers.update({"User-Agent": "coinbase-bayesian-revenue-nowcast research-script"})


def get(path, params=None, tries=5):
    for i in range(tries):
        r = S.get(API + path, params=params, timeout=60)
        if r.status_code == 429:
            time.sleep(1 + 2 * i)
            continue
        r.raise_for_status()
        time.sleep(0.12)  # stay under the public rate limit
        return r.json()
    r.raise_for_status()


def candles(product_id, start, end):
    """Daily candles for [start, end), paginated 300 days per request."""
    out = []
    t = start
    while t < end:
        t2 = min(t + timedelta(days=300), end)
        rows = get(f"/products/{product_id}/candles",
                   {"granularity": 86400, "start": t.isoformat(), "end": t2.isoformat()})
        out += rows
        t = t2
    if not out:
        return pd.DataFrame()
    df = pd.DataFrame(out, columns=["time", "low", "high", "open", "close", "volume_base"])
    df["date"] = pd.to_datetime(df["time"], unit="s")
    return df.drop(columns="time").drop_duplicates("date")


def usd_per_quote(dates, quote, fx):
    if quote in ("USD", "USDC", "USDT"):
        return pd.Series(1.0, index=dates.index)
    col = {"EUR": "usd_per_eur", "GBP": "usd_per_gbp"}[quote]
    return dates.map(fx[col]).astype(float)


def build_daily_volume(c):
    c = c[~c["is_stable_base"]]
    day = c.groupby("date").agg(volume_usd=("volume_usd", "sum"), products_traded=("has_volume", "sum"))
    for b in ["BTC", "ETH", "SOL", "XRP"]:
        day[f"volume_usd_{b.lower()}"] = c[c["base"] == b].groupby("date")["volume_usd"].sum()
    for b in ["BTC", "ETH", "SOL"]:
        day[f"close_{b.lower()}"] = c[c["product_id"] == f"{b}-USD"].set_index("date")["close"]
    r = np.log(day["close_btc"]).diff()
    day["btc_realized_vol_30d"] = r.rolling(30).std() * np.sqrt(365)
    day = day.reset_index()
    day["date"] = day["date"].dt.date
    return day


def main(full=False):
    end = pd.Timestamp(datetime.now(timezone.utc).date())  # exclusive: drops today's partial day
    fx = pd.read_parquet(DATA / "rates_fx_daily.parquet")
    fx["date"] = pd.to_datetime(fx["date"])
    fx = fx.set_index("date").reindex(pd.date_range(START, end)).ffill()

    products = pd.DataFrame(get("/products"))
    products = products[products["quote_currency"].isin(QUOTES)]
    path = DATA / "coinbase_exchange_daily_candles.parquet"
    old = None if full or not path.exists() else pd.read_parquet(path)
    last = {} if old is None else old.groupby("product_id")["date"].max().to_dict()

    frames = [] if old is None else [old]
    for _, p in products.iterrows():
        pid = p["id"]
        start = START if pid not in last else pd.Timestamp(last[pid]) + timedelta(days=1)
        if start >= end:
            continue
        df = candles(pid, start.to_pydatetime(), end.to_pydatetime())
        if df.empty:
            continue
        df = df[df["date"] < end]
        df["product_id"], df["base"], df["quote"], df["status"] = pid, p["base_currency"], p["quote_currency"], p["status"]
        df["usd_per_quote"] = usd_per_quote(df["date"], p["quote_currency"], fx).values
        df["close_usd"] = df["close"] * df["usd_per_quote"]
        df["volume_usd"] = df["volume_base"] * df["close_usd"]
        df["has_volume"] = df["volume_base"] > 0
        df["is_stable_base"] = p["base_currency"] in STABLES
        frames.append(df)
        print(pid, len(df))

    c = pd.concat(frames, ignore_index=True)
    c["date"] = c["date"].astype("datetime64[ms]")
    c = c.drop_duplicates(["product_id", "date"], keep="last").sort_values(["product_id", "date"])
    cols = ["product_id", "base", "quote", "status", "low", "high", "open", "close", "volume_base", "date",
            "usd_per_quote", "close_usd", "volume_usd", "has_volume", "is_stable_base"]
    c[cols].to_parquet(path, index=False)
    build_daily_volume(c).to_parquet(DATA / "coinbase_exchange_daily_volume.parquet", index=False)
    print("last date", c["date"].max())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="rebuild all history instead of updating")
    main(ap.parse_args().full)
