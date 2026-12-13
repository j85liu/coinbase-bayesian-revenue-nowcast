"""Aggregate the daily public data to quarters and join reported KPIs -> data/quarterly_mapping.csv.

Columns
  exch_volume_usd        sum of daily Coinbase Exchange USD volume (ex stablecoin-base pairs)
  exch_vol_{btc,eth,sol,xrp}, exch_vol_other
  days_observed          days with data in the quarter (the open quarter is partial)
  btc_close_avg, btc_close_end, btc_rv30_avg
  usdc_avg               average USDC circulating supply (all chains)
  fed_funds_avg, tbill_3m_avg (percent)
  usdc_x_ff_qtr          usdc_avg * fed_funds_avg/100 * days/365: gross reserve income on ALL USDC
  ratios                 take rates, volume ratios, revenue per $ exchange volume, implied stablecoin share (add_ratios)
"""
from pathlib import Path

import pandas as pd

D = Path(__file__).resolve().parents[1] / "data"


def load():
    v = pd.read_parquet(D / "coinbase_exchange_daily_volume.parquet")
    u = pd.read_parquet(D / "usdc_circulating_daily.parquet")
    r = pd.read_parquet(D / "rates_fx_daily.parquet")
    for x in (v, u, r):
        x["date"] = pd.to_datetime(x["date"])
    days = pd.DataFrame({"date": pd.date_range("2019-01-01", v["date"].max())})
    df = days.merge(v, on="date", how="left").merge(u, on="date", how="left")
    df = df.merge(r[["date", "fed_funds_effective", "tbill_3m"]], on="date", how="left")
    df[["fed_funds_effective", "tbill_3m"]] = df[["fed_funds_effective", "tbill_3m"]].ffill()
    df["quarter"] = df["date"].dt.to_period("Q").astype(str)
    return df


def quarterly(df):
    g = df.groupby("quarter")
    q = pd.DataFrame({
        "days_observed": g["volume_usd"].count(),
        "days_in_quarter": g["date"].apply(lambda s: s.iloc[0].to_period("Q").end_time.day_of_year - s.iloc[0].to_period("Q").start_time.day_of_year + 1),
        "exch_volume_usd": g["volume_usd"].sum(),
        "exch_vol_btc": g["volume_usd_btc"].sum(),
        "exch_vol_eth": g["volume_usd_eth"].sum(),
        "exch_vol_sol": g["volume_usd_sol"].sum(),
        "exch_vol_xrp": g["volume_usd_xrp"].sum(),
        "products_traded_avg": g["products_traded"].mean(),
        "btc_close_avg": g["close_btc"].mean(),
        "btc_close_end": g["close_btc"].last(),
        "btc_rv30_avg": g["btc_realized_vol_30d"].mean(),
        "usdc_avg": g["usdc_circulating_usd"].mean(),
        "usdc_end": g["usdc_circulating_usd"].last(),
        "fed_funds_avg": g["fed_funds_effective"].mean(),
        "tbill_3m_avg": g["tbill_3m"].mean(),
    })
    q["exch_vol_other"] = q["exch_volume_usd"] - q[["exch_vol_btc", "exch_vol_eth", "exch_vol_sol", "exch_vol_xrp"]].sum(axis=1)
    q["usdc_x_ff_qtr"] = q["usdc_avg"] * q["fed_funds_avg"] / 100 * q["days_in_quarter"] / 365
    return q.reset_index()


def add_ratios(q):
    """Mappings between public data and reported KPIs (see module docstring)."""
    # consumer volume on one basis: legacy metric through Q1'26, then spot volume scaled by the overlap ratio
    ov = q[q["consumer_trading_volume"].notna() & q["consumer_spot_volume"].notna()]
    k = (ov["consumer_trading_volume"] / ov["consumer_spot_volume"]).mean()
    q["consumer_volume_spliced"] = q["consumer_trading_volume"].fillna(q["consumer_spot_volume"] * k)
    q["consumer_volume_is_spliced"] = q["consumer_trading_volume"].isna() & q["consumer_spot_volume"].notna()
    q["institutional_volume_spliced"] = q["institutional_trading_volume"].fillna(
        q["institutional_spot_volume"] * (ov["institutional_trading_volume"] / ov["institutional_spot_volume"]).mean())

    q["consumer_take_rate_bps"] = q["txn_consumer"] / q["consumer_volume_spliced"] * 1e4
    q["consumer_take_rate_spot_bps"] = q["txn_consumer"] / q["consumer_spot_volume"] * 1e4
    q["institutional_take_rate_bps"] = q["txn_institutional"] / q["institutional_volume_spliced"] * 1e4
    q["consumer_over_exch_volume"] = q["consumer_volume_spliced"] / q["exch_volume_usd"]
    q["institutional_over_exch_volume"] = q["institutional_volume_spliced"] / q["exch_volume_usd"]
    q["txn_rev_per_exch_vol_bps"] = q["transaction_revenue"] / q["exch_volume_usd"] * 1e4
    q["consumer_rev_per_exch_vol_bps"] = q["txn_consumer"] / q["exch_volume_usd"] * 1e4
    q["rev_per_exch_vol_bps"] = q["total_revenue"] / q["exch_volume_usd"] * 1e4
    q["stablecoin_share_of_usdc_x_ff"] = q["stablecoin_revenue"] / q["usdc_x_ff_qtr"]
    q["stablecoin_yield_on_usdc_in_products"] = (q["stablecoin_revenue"] / q["avg_usdc_in_products"]
                                                 * 365 / q["days_in_quarter"])
    return q, k


def main():
    q = quarterly(load())
    k = pd.read_csv(D / "reported_kpis.csv")
    q = q.merge(k, on="quarter", how="left")
    q, splice = add_ratios(q)
    q.to_csv(D / "quarterly_mapping.csv", index=False)
    print(f"legacy/spot consumer volume splice factor: {splice:.3f}")
    return q


if __name__ == "__main__":
    q = main()
    show = q[q["quarter"].between("2021Q1", "2026Q3")][[
        "quarter", "exch_volume_usd", "consumer_volume_spliced", "txn_consumer", "consumer_take_rate_bps",
        "consumer_over_exch_volume", "txn_rev_per_exch_vol_bps", "stablecoin_revenue", "usdc_x_ff_qtr",
        "stablecoin_share_of_usdc_x_ff"]].copy()
    for c in ["exch_volume_usd", "consumer_volume_spliced"]:
        show[c] = show[c] / 1e9
    for c in ["txn_consumer", "stablecoin_revenue", "usdc_x_ff_qtr"]:
        show[c] = show[c] / 1e6
    pd.set_option("display.width", 200)
    print(show.round(2).to_string(index=False))
