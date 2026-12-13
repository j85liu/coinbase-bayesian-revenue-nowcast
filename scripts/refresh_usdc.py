"""Refresh data/usdc_circulating_daily.parquet from DefiLlama (stablecoin id 2 = USDC), all chains."""
from pathlib import Path

import pandas as pd
import requests

OUT = Path(__file__).resolve().parents[1] / "data" / "usdc_circulating_daily.parquet"
URL = "https://stablecoins.llama.fi/stablecoin/2"


def main():
    d = requests.get(URL, timeout=120).json()
    rows = [
        {"date": pd.to_datetime(int(t["date"]), unit="s").date(),
         "usdc_circulating_usd": float(t["circulating"]["peggedUSD"])}
        for t in d["tokens"]
    ]
    df = pd.DataFrame(rows).drop_duplicates("date", keep="last").sort_values("date")
    df.to_parquet(OUT, index=False)
    print(f"wrote {len(df)} rows to {OUT.name}; last date {df['date'].max()}")


if __name__ == "__main__":
    main()
