"""Step 2 EDA: public daily data vs reported KPIs, by quarter. Writes reports/figures/*.png.

Figures
  fig1_volume_revenue.png   exchange volume, total revenue, revenue per $ of exchange volume (bps)
  fig2_stablecoin_inputs.png USDC supply, fed funds, and USDC x fed funds (gross reserve income on all USDC)
  fig3_q4_qtd_cumulative.png cumulative exchange volume by day of quarter: Q4'26 vs the prior eight quarters
  fig4_volume_mix.png        share of exchange volume by asset
  fig6_take_rate_ratios.png  consumer take rate, consumer/exchange volume, transaction revenue per $ exchange volume
Also writes data/partial_quarter_check.csv: the revenue/volume mapping inside each partial-quarter disclosure window.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GRAY = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#9c9c9c"
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": "#ececec", "grid.linewidth": 0.8, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "figure.dpi": 150,
})
NOTE = "Sources: Coinbase Exchange public API; SEC EDGAR (XBRL); DefiLlama; FRED. Not investment advice."


def bars(ax, q, col, scale, color, title, fmt="{:.0f}"):
    x = np.arange(len(q))
    vals = q[col] / scale
    partial = (q["days_observed"] < q["days_in_quarter"]) & vals.notna()
    ax.bar(x[~partial], vals[~partial], color=color, width=0.75, edgecolor="white", linewidth=1)
    if partial.any():
        ax.bar(x[partial], vals[partial], color="white", edgecolor=color, hatch="////", width=0.75, linewidth=1)
        i = np.where(partial)[0][-1]
        title += f"  [hatched: to date, {int(q['days_observed'].iloc[i])}/{int(q['days_in_quarter'].iloc[i])} days]"
    ax.set_title(title)
    ax.set_xticks(x[::2], q["quarter"].str.replace("20", "'", n=1).iloc[::2], rotation=0, fontsize=7.5)


def fig1(q):
    has_txn = q["transaction_revenue"].notna().any()
    fig, axs = plt.subplots(3, 1, figsize=(9, 8.2), sharex=True)
    bars(axs[0], q, "exch_volume_usd", 1e9, BLUE, "Coinbase Exchange USD volume ($B per quarter)")
    col = "transaction_revenue" if has_txn else "total_revenue"
    bars(axs[1], q, col, 1e9, ORANGE, f"Reported {col.replace('_', ' ')} ($B)", "{:.1f}")
    r = q[q[col].notna()]
    x = np.arange(len(q))[q[col].notna().values]
    ratio = r[col] / r["exch_volume_usd"] * 1e4
    axs[2].plot(x, ratio, color=AQUA, lw=2, marker="o", ms=4)
    for i in [0, int(np.argmax(ratio.values)), len(ratio) - 1]:
        axs[2].annotate(f"{ratio.iloc[i]:.0f}", (x[i], ratio.iloc[i]), xytext=(0, 6), textcoords="offset points",
                        ha="center", fontsize=7.5, color=INK)
    axs[2].set_title(f"{col.replace('_', ' ').capitalize()} per $ of exchange volume (bps)")
    axs[2].set_ylim(0, ratio.max() * 1.2)
    fig.text(0.01, 0.005, NOTE, fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(FIG / "fig1_volume_revenue.png")


def fig2(q):
    q = q[q["quarter"] >= "2021Q1"].reset_index(drop=True)
    x = np.arange(len(q))
    fig, axs = plt.subplots(4, 1, figsize=(9, 9.6), sharex=True)
    bars(axs[0], q, "usdc_avg", 1e9, BLUE, "USDC supply, quarterly average ($B, all chains)")
    axs[0].plot(x, q["avg_usdc_in_products"] / 1e9, color=INK, lw=2, marker="o", ms=4)
    i = int(q["avg_usdc_in_products"].first_valid_index())
    axs[0].annotate("line: of which held in Coinbase products (reported)", (i, q["avg_usdc_in_products"].iloc[i] / 1e9),
                    xytext=(-8, 0), textcoords="offset points", ha="right", va="center", fontsize=7.5, color=INK,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1))
    axs[1].plot(x, q["fed_funds_avg"], color=ORANGE, lw=2)
    axs[1].set_title("Effective fed funds rate, quarterly average (%)")
    axs[1].set_ylim(0, 6)
    bars(axs[2], q, "usdc_x_ff_qtr", 1e9, AQUA, "USDC x fed funds ($B/qtr) and Coinbase stablecoin revenue (line)")
    axs[2].plot(x, q["stablecoin_revenue"] / 1e9, color=INK, lw=2, marker="o", ms=4)
    sh = q["stablecoin_share_of_usdc_x_ff"] * 100
    axs[3].plot(x, sh, color=AQUA, lw=2, marker="o", ms=4)
    for j in [int(sh.first_valid_index()), int(sh.idxmax()), int(sh.last_valid_index())]:
        axs[3].annotate(f"{sh.iloc[j]:.0f}%", (j, sh.iloc[j]), xytext=(0, 6), textcoords="offset points",
                        ha="center", fontsize=7.5, color=INK)
    axs[3].set_ylim(0, 70)
    axs[3].set_title("Implied Coinbase share: stablecoin revenue / (USDC supply x fed funds), %")
    fig.text(0.01, 0.005, NOTE + "  Stablecoin revenue: restated basis (see data/README.md).", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(FIG / "fig2_stablecoin_inputs.png")


def fig6(q):
    """Consumer take rate and the consumer / exchange volume ratio."""
    q = q[q["quarter"].between("2021Q1", "2026Q3")].reset_index(drop=True)
    x = np.arange(len(q))
    sp = q["consumer_volume_is_spliced"].astype(bool).values
    fig, axs = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    for ax, col, color, title, scale in [
        (axs[0], "consumer_take_rate_bps", ORANGE, "Consumer take rate: consumer transaction revenue / consumer volume (bps)", 1),
        (axs[1], "consumer_over_exch_volume", BLUE, "Consumer volume / Coinbase Exchange volume (%)", 100),
        (axs[2], "txn_rev_per_exch_vol_bps", AQUA, "Total transaction revenue / Coinbase Exchange volume (bps)", 1),
    ]:
        y = q[col] * scale
        ax.plot(x, y, color=color, lw=2)
        ax.scatter(x[~sp], y[~sp], color=color, s=18, zorder=3)
        ax.scatter(x[sp], y[sp], facecolor="white", edgecolor=color, s=30, zorder=3, lw=1.5)
        ax.set_ylim(0, y.max() * 1.25)
        ax.set_title(title)
        for j in [0, int(np.nanargmax(y.values)), len(y) - 1]:
            ax.annotate(f"{y.iloc[j]:.0f}", (j, y.iloc[j]), xytext=(0, 6), textcoords="offset points", ha="center",
                        fontsize=7.5, color=INK)
    pm = list(q["quarter"]).index("2025Q4")
    for ax in axs:
        ax.axvline(pm - 0.5, color=INK2, lw=0.8, ls=":")
    axs[0].annotate("prediction markets and derivatives\nin consumer revenue from Q4'25", (pm - 0.4, 15), fontsize=7, color=INK2)
    axs[2].set_xticks(x[::2], q["quarter"].str.replace("20", "'", n=1).iloc[::2], fontsize=7.5)
    fig.text(0.01, 0.005, NOTE + "\nOpen markers: Q2-Q3'26 consumer volume = reported spot volume x 1.064 (legacy/spot ratio, Q3'25-Q1'26 overlap). "
             "Legacy volumes are rounded to $1B.", fontsize=6.5, color=INK2)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(FIG / "fig6_take_rate_ratios.png")


def partial_quarter_check():
    """Transaction revenue per $ exchange volume inside each partial-quarter disclosure window vs the full quarter."""
    v = pd.read_parquet(ROOT / "data" / "coinbase_exchange_daily_volume.parquet")
    v["date"] = pd.to_datetime(v["date"])
    v = v.set_index("date")["volume_usd"]
    dis = pd.read_csv(ROOT / "data" / "disclosures.csv")
    dis = dis[dis["type"] == "partial_quarter_actual"]
    q = pd.read_csv(ROOT / "data" / "quarterly_mapping.csv").set_index("quarter")
    rows = []
    for _, r in dis.iterrows():
        a, b = pd.Timestamp(r["period_start"]), pd.Timestamp(r["period_end"])
        qq = r["quarter_referenced"]
        days = (b - a).days + 1
        win_vol = v[a:b].sum()
        win_bps = r["value_low_usd"] / win_vol * 1e4
        full = q.loc[qq] if qq in q.index else None
        full_txn = full["transaction_revenue"] if full is not None else np.nan
        rows.append(dict(quarter=qq, window=f"{a:%b %d}-{b:%b %d}", days=days, disclosed_txn_musd=r["value_low_usd"] / 1e6,
                         window_exch_vol_busd=win_vol / 1e9, window_bps=win_bps,
                         full_q_bps=full["txn_rev_per_exch_vol_bps"] if full is not None else np.nan,
                         window_share_of_q_txn=r["value_low_usd"] / full_txn,
                         window_share_of_q_exch_vol=win_vol / full["exch_volume_usd"] if full is not None else np.nan))
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "data" / "partial_quarter_check.csv", index=False)
    return out


def fig3():
    v = pd.read_parquet(ROOT / "data" / "coinbase_exchange_daily_volume.parquet")
    v["date"] = pd.to_datetime(v["date"])
    v["q"] = v["date"].dt.to_period("Q")
    v["doq"] = (v["date"] - v["q"].dt.start_time).dt.days + 1
    v["cum"] = v.groupby("q")["volume_usd"].cumsum() / 1e9
    cur = v["q"].max()
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for p in sorted(v["q"].unique())[-9:-1]:
        s = v[v["q"] == p]
        ax.plot(s["doq"], s["cum"], color=GRAY, lw=1.2, alpha=0.8)
        ax.annotate(str(p).replace("20", "'", 1), (s["doq"].iloc[-1], s["cum"].iloc[-1]), xytext=(3, 0),
                    textcoords="offset points", fontsize=7, color=INK2, va="center")
    s = v[v["q"] == cur]
    ax.plot(s["doq"], s["cum"], color=BLUE, lw=2.4)
    ax.annotate(f"{str(cur).replace('20', chr(39), 1)} QTD\n${s['cum'].iloc[-1]:.0f}B by {s['date'].iloc[-1]:%b %d}",
                (s["doq"].iloc[-1], s["cum"].iloc[-1]), xytext=(-6, 10), textcoords="offset points", ha="right",
                fontsize=8, color=INK, fontweight="bold")
    ax.set_xlim(1, 100)
    ax.set_xlabel("Day of quarter")
    ax.set_title("Cumulative Coinbase Exchange volume by day of quarter ($B): current quarter vs prior eight")
    fig.text(0.01, 0.005, NOTE, fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / "fig3_q4_qtd_cumulative.png")


def fig4(q):
    q = q[q["quarter"] >= "2021Q1"].reset_index(drop=True)
    cols = [("exch_vol_btc", "BTC", BLUE), ("exch_vol_eth", "ETH", ORANGE), ("exch_vol_sol", "SOL", AQUA),
            ("exch_vol_xrp", "XRP", YELLOW), ("exch_vol_other", "Other", GRAY)]
    sh = q[[c for c, _, _ in cols]].div(q["exch_volume_usd"], axis=0).fillna(0) * 100
    x = np.arange(len(q))
    fig, ax = plt.subplots(figsize=(9, 4.2))
    bottom = np.zeros(len(q))
    for c, lab, colr in cols:
        ax.bar(x, sh[c], bottom=bottom, color=colr, width=0.8, edgecolor="white", linewidth=1, label=lab)
        bottom += sh[c].values
    ax.set_xticks(x[::2], q["quarter"].str.replace("20", "'", n=1).iloc[::2], fontsize=7.5)
    ax.set_ylim(0, 100)
    ax.set_title("Share of Coinbase Exchange USD volume by asset (%)")
    ax.legend(ncol=5, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.08))
    fig.text(0.01, 0.005, NOTE, fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / "fig4_volume_mix.png")


def fits(q):
    """How tightly do public drivers map to reported lines? Log-log OLS on closed quarters."""
    def ols(y, X):
        X = np.column_stack([np.ones(len(y))] + X)
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ b
        return dict(coef=np.round(b, 3), r2=round(1 - res.var() / y.var(), 3),
                    resid_sd_pct=round(100 * res.std(ddof=X.shape[1]), 1), last4_resid_pct=np.round(100 * res[-4:], 1))
    r = q[q["transaction_revenue"].notna()]
    out = {"log txn revenue ~ log exch volume (2021Q1+)": ols(np.log(r["transaction_revenue"].values), [np.log(r["exch_volume_usd"].values)])}
    r2 = r[r["quarter"] >= "2023Q2"]
    out["log txn revenue ~ log exch volume (2023Q2+)"] = ols(np.log(r2["transaction_revenue"].values), [np.log(r2["exch_volume_usd"].values)])
    s = q[q["stablecoin_revenue"].notna()]
    out["log stablecoin rev ~ log(USDC x FF)"] = ols(np.log(s["stablecoin_revenue"].values), [np.log(s["usdc_x_ff_qtr"].values)])
    return out


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    q = pd.read_csv(ROOT / "data" / "quarterly_mapping.csv")
    q = q[q["quarter"] >= "2021Q1"].reset_index(drop=True)
    fig1(q), fig2(q), fig3(), fig4(q), fig6(q)
    for k, v in fits(q).items():
        print(k, v)
    pd.set_option("display.width", 200)
    print(partial_quarter_check().round(2).to_string(index=False))


if __name__ == "__main__":
    main()
