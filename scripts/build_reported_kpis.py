"""Build data/reported_kpis.csv: one row per quarter, Q1'21 to Q3'26, every value with its source URL.

Inputs
  data/kpis_from_filings.csv  long table from scripts/extract_filings.py (10-Q/10-K tables, earnings decks)
  SEC XBRL company facts      us-gaap:Revenues, as a cross-check on total revenue

Conventions
  - Revenue lines use the 'latest' vintage (the company's most recent presentation of each quarter), so
    definitions are consistent over time. The *_first columns keep values as first reported, for
    point-in-time backtests.
  - Q4'25: the 2026 10-Qs moved part of 2025 stablecoin revenue into "corporate interest and other income"
    (Q1-Q3'25 restated by $23.5M, $23.6M, $30.1M). Q4'25 is not yet restated in a 10-K; the Q1'26 earnings
    deck's Financial Recap restates Q4'25 S&S to $694.5M and other income to $104.0M. Restated Q4'25
    stablecoin revenue is derived as first-reported less the S&S change ($32.9M), as for Q1-Q3'25.
  - Trading volume: *_trading_volume is the legacy metric (spot + stablecoin trading; $1B rounding; last
    reported for Q1'26). *_spot_volume is the newer Crypto Spot Trading Volume (Q3'25 onward, decks).
  - other_ss_revenue = S&S less stablecoin, blockchain rewards, and interest and finance fee income.
"""
import os
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CIK = 1679788
UA = os.environ.get("SEC_USER_AGENT", "coinbase-bayesian-revenue-nowcast research-script")
FACTS_URL = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{CIK:010d}.json"

REVENUE = ["total_revenue", "net_revenue", "transaction_revenue", "txn_consumer", "txn_institutional", "txn_other",
           "subscription_services_revenue", "stablecoin_revenue", "blockchain_rewards_revenue",
           "interest_and_finance_fee_revenue", "other_revenue"]
FIRST = ["total_revenue", "transaction_revenue", "subscription_services_revenue", "stablecoin_revenue",
         "interest_and_finance_fee_revenue"]
VOLUME = ["consumer_trading_volume", "institutional_trading_volume", "total_trading_volume"]
DECK = ["consumer_spot_volume", "institutional_spot_volume", "spot_trading_volume", "crypto_derivatives_volume",
        "other_derivatives_volume", "stablecoin_trading_volume", "coinbase_total_trading_volume", "avg_usdc_in_products"]

FLAGS = [  # (first quarter, last quarter, flag)
    ("2021Q1", "2022Q4", "consumer transaction revenue labelled 'Retail' in original filings"),
    ("2021Q1", "2022Q2", "USDC economics inside interest income; no quarterly stablecoin revenue line"),
    ("2022Q3", "2023Q1", "first-reported interest income includes USDC; stablecoin revenue from restated comparatives"),
    ("2023Q1", "2026Q3", "'Other transaction revenue' line exists (not reported before 2023)"),
    ("2024Q4", "2025Q1", "legacy trading volume restated upward in later filings (see *_first vs latest)"),
    ("2025Q1", "2025Q4", "2026 reclassification moved part of stablecoin revenue to corporate interest and other income"),
    ("2025Q3", "2026Q3", "Deribit consolidated from 2025-08-14 (derivatives)"),
    ("2025Q4", "2026Q3", "prediction markets (launched Dec 2025) inside consumer transaction revenue"),
    ("2026Q2", "2026Q3", "legacy Trading Volume discontinued as a key metric; use *_spot_volume from decks"),
]
Q425_DECK_URL = None  # filled from the long table (Q1'26 deck)


def xbrl_total_revenue():
    facts = requests.get(FACTS_URL, headers={"User-Agent": UA}, timeout=60).json()
    x = pd.DataFrame(facts["facts"]["us-gaap"]["Revenues"]["units"]["USD"])
    for c in ["start", "end", "filed"]:
        x[c] = pd.to_datetime(x[c])
    x["days"] = (x["end"] - x["start"]).dt.days
    x = x.sort_values("filed").drop_duplicates(["start", "end"], keep="first")
    qx = x[x["days"].between(85, 95)]
    q = pd.Series(qx["val"].values, index=qx["end"].dt.to_period("Q").astype(str))
    fy = x[x["days"].between(360, 370)]
    for _, r in fy.iterrows():
        ytd = x[(x["start"] == r["start"]) & x["days"].between(268, 276)]
        if len(ytd):
            q[f"{r['end'].year}Q4"] = r["val"] - ytd["val"].iloc[0]
    return q.sort_index()


def main():
    k = pd.read_csv(DATA / "kpis_from_filings.csv")
    idx = pd.read_csv(DATA / "raw" / "edgar" / "index.csv")
    latest = k[k["vintage"] == "latest"]
    wide = latest.pivot_table(index="quarter", columns="metric", values="value", aggfunc="first")
    first = k[(k["vintage"] == "first") & k["metric"].isin(FIRST)].pivot_table(
        index="quarter", columns="metric", values="value", aggfunc="first").add_suffix("_first")
    out = wide.join(first)

    # Q4'25 restatement from the Q1'26 deck (see module docstring)
    deck_url = idx[(idx["kind"] == "letter") & (idx["filingDate"] == "2026-05-07")]["url"].iloc[0]
    d_ss = out.loc["2025Q4", "subscription_services_revenue"] - 694.5e6
    out.loc["2025Q4", "subscription_services_revenue"] = 694.5e6
    out.loc["2025Q4", "other_revenue"] = 104.0e6
    out.loc["2025Q4", "stablecoin_revenue"] -= d_ss
    out.loc["2025Q4", "net_revenue"] = out.loc["2025Q4", "transaction_revenue"] + 694.5e6

    out["other_ss_revenue"] = out["subscription_services_revenue"] - out[
        ["stablecoin_revenue", "blockchain_rewards_revenue", "interest_and_finance_fee_revenue"]].fillna(0).sum(axis=1)
    out["period_end"] = pd.PeriodIndex(out.index, freq="Q").end_time.date

    # sources: one URL list per group of metrics
    def src(metrics):
        s = latest[latest["metric"].isin(metrics)].groupby("quarter")["source_url"].apply(
            lambda u: " | ".join(sorted(set(u))))
        return s
    out["source_revenue"] = src(REVENUE)
    out.loc["2025Q4", "source_revenue"] += f" | {deck_url} (Q1'26 deck Financial Recap: Q4'25 S&S and other income restated)"
    out["source_volume"] = src(VOLUME + DECK[:-1])
    out["source_usdc_aop"] = src(["avg_usdc_in_products", "assets_on_platform"])
    out["definition_flags"] = [
        "; ".join(f for a, b, f in FLAGS if a <= q <= b) for q in out.index]

    # cross-check total revenue against XBRL
    try:
        xb = xbrl_total_revenue()
        diff = (out["total_revenue_first"] - xb.reindex(out.index)).abs()
        bad = diff[diff > 1e3]
        print("XBRL total revenue check:", "all match" if bad.empty else f"MISMATCH {bad.to_dict()}")
    except requests.RequestException as e:
        print("XBRL check skipped:", e)

    cols = (["period_end"] + REVENUE + ["other_ss_revenue"] + [c + "_first" for c in FIRST] + VOLUME + DECK
            + ["assets_on_platform", "definition_flags", "source_revenue", "source_volume", "source_usdc_aop"])
    out = out.loc["2021Q1":"2026Q3", cols]
    out.index.name = "quarter"
    out.to_csv(DATA / "reported_kpis.csv")
    show = out[["total_revenue", "transaction_revenue", "txn_consumer", "subscription_services_revenue",
                "stablecoin_revenue", "consumer_trading_volume", "consumer_spot_volume", "avg_usdc_in_products",
                "assets_on_platform"]] / 1e6
    pd.set_option("display.width", 220)
    print(show.round(0).to_string())


if __name__ == "__main__":
    main()
