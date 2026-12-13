"""Refresh data/rates_fx_daily.parquet from FRED (fredgraph.csv; no API key needed).

Series: DFF (effective fed funds), DTB3 (3m T-bill), SOFR, DEXUSEU (USD per EUR), DEXUSUK (USD per GBP).
Business days only; forward-fill downstream as needed.
"""
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

OUT = Path(__file__).resolve().parents[1] / "data" / "rates_fx_daily.parquet"
SERIES = {"DFF": "fed_funds_effective", "DTB3": "tbill_3m", "SOFR": "sofr", "DEXUSEU": "usd_per_eur", "DEXUSUK": "usd_per_gbp"}
START = "2018-01-01"


def fetch(series_id):
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={START}"
    df = pd.read_csv(StringIO(requests.get(url, timeout=60).text), na_values=".")
    df.columns = ["date", SERIES[series_id]]
    return df.set_index("date")


def main():
    df = pd.concat([fetch(s) for s in SERIES], axis=1).sort_index().reset_index()
    df = df.dropna(how="all", subset=list(SERIES.values()))
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df.to_parquet(OUT, index=False)
    print(f"wrote {len(df)} rows to {OUT.name}; last date {df['date'].max()}")


if __name__ == "__main__":
    main()
