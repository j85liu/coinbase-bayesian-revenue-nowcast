"""Step 5 (simple check): Q4'26 subscription & services revenue vs the company's $550-630M outlook.

  stablecoin revenue = USDC supply x fed funds x days/365 x share
      USDC and fed funds observed through the last data date; the rest of the quarter is held at the last value
      (the Dec 10 FOMC move is the last of 2026, so fed funds stays at the new level).
      share: Coinbase's share of USDC x fed funds (Step 2), a local level (random walk) in logs fitted on 2023Q1+.
  other S&S lines (blockchain rewards, interest and finance fees, other): each a random walk in logs from last quarter,
      with the step s.d. from the last eight quarter-on-quarter log changes.
Lines are drawn independently and summed. Also tabulates past S&S outlook ranges against the actual as first reported
(the outlook is on the basis in force when it was given).

Writes data/ss_check_q4_2026.csv and reports/figures/fig10_ss_check.png.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eda_step2 import AQUA, BLUE, FIG, GRAY, INK, INK2, NOTE, ORANGE
from kalman_rate import kfilter

ROOT = Path(__file__).resolve().parents[1]
Q_START, Q_END = pd.Timestamp("2026-10-01"), pd.Timestamp("2026-12-31")
OUTLOOK = (550e6, 630e6)
OTHER = ["blockchain_rewards_revenue", "interest_and_finance_fee_revenue", "other_ss_revenue"]
LABEL = {"blockchain_rewards_revenue": "Blockchain rewards", "interest_and_finance_fee_revenue": "Interest and finance fees",
         "other_ss_revenue": "Other S&S"}
N = 20000


def usdc_x_ff_q4():
    u = pd.read_parquet(ROOT / "data" / "usdc_circulating_daily.parquet")
    u["date"] = pd.to_datetime(u["date"])
    r = pd.read_parquet(ROOT / "data" / "rates_fx_daily.parquet")
    r["date"] = pd.to_datetime(r["date"])
    days = pd.DataFrame({"date": pd.date_range(Q_START, Q_END)})
    d = days.merge(u, on="date", how="left").merge(r[["date", "fed_funds_effective"]], on="date", how="left")
    last_u, last_r = u["date"].max(), r.dropna(subset=["fed_funds_effective"])["date"].max()
    d = d.set_index("date")
    # carry the last observed fed funds into the gap before Q4 if needed, then forward-fill to Dec 31
    d["fed_funds_effective"] = d["fed_funds_effective"].fillna(
        r.set_index("date")["fed_funds_effective"].ffill().reindex(d.index)).ffill()
    d["usdc_circulating_usd"] = d["usdc_circulating_usd"].ffill()
    val = (d["usdc_circulating_usd"] * d["fed_funds_effective"] / 100 / 365).sum()
    return val, d["usdc_circulating_usd"].mean(), d["fed_funds_effective"].mean(), last_u.date(), last_r.date()


def share_draws(q, rng):
    """Random-walk-in-logs posterior predictive for the 2026Q4 share, step variance by maximum likelihood."""
    s = q[q["quarter"] >= "2023Q1"].reset_index(drop=True)
    y = np.log(s["stablecoin_share_of_usdc_x_ff"].values)
    y = np.append(y, np.nan)  # 2026Q4
    w = np.full_like(y, np.nan)
    grid = np.exp(np.linspace(np.log(1e-4), np.log(0.1), 400))
    ll = [kfilter(y, w, g, 0.0, 1.0, 0.0)[1] for g in grid]
    qhat = grid[int(np.argmax(ll))]
    st, _ = kfilter(y, w, qhat, 0.0, 1.0, 0.0)
    mu, var = st.iloc[-1]["prior_mean"], st.iloc[-1]["prior_var"]
    return np.exp(rng.normal(mu, np.sqrt(var), N)), np.sqrt(qhat)


def rw_draws(series, rng):
    x = np.log(series.dropna().values)
    sd = np.std(np.diff(x[-9:]), ddof=1)
    return np.exp(rng.normal(x[-1], sd, N)), sd


def past_outlooks(q):
    dis = pd.read_csv(ROOT / "data" / "disclosures.csv")
    o = dis[(dis["type"] == "outlook_range") & (dis["metric"] == "subscription_services_revenue")]
    o = o.sort_values("disclosure_date").drop_duplicates("quarter_referenced", keep="first")
    o = o.merge(q[["quarter", "subscription_services_revenue_first"]], left_on="quarter_referenced", right_on="quarter").sort_values("quarter")
    o["value_high_usd"] = o["value_high_usd"].fillna(o["value_low_usd"])
    o["position"] = np.where(o["subscription_services_revenue_first"] < o["value_low_usd"], "below",
                             np.where(o["subscription_services_revenue_first"] > o["value_high_usd"], "above", "within"))
    return o[["quarter", "disclosure_date", "value_low_usd", "value_high_usd", "subscription_services_revenue_first", "position"]]


def figure(po, total, comps):
    fig, axs = plt.subplots(2, 1, figsize=(9, 7.4), gridspec_kw={"height_ratios": [1.5, 1]})
    ax = axs[0]
    po = po[po["quarter"] != "2026Q4"].reset_index(drop=True)
    x = np.arange(len(po))
    for i, r in po.iterrows():
        lo, hi = r["value_low_usd"] / 1e6, r["value_high_usd"] / 1e6
        ax.bar(i, max(hi - lo, 4), bottom=lo if hi > lo else lo - 2, width=0.55, color=GRAY, alpha=0.45, lw=0)
    ax.plot(x, po["subscription_services_revenue_first"] / 1e6, "o", color=INK, ms=5)
    t = len(po)
    ax.bar(t, (OUTLOOK[1] - OUTLOOK[0]) / 1e6, bottom=OUTLOOK[0] / 1e6, width=0.55, color=GRAY, alpha=0.45, lw=0)
    p10, p50, p90 = np.percentile(total, [10, 50, 90]) / 1e6
    ax.errorbar([t], [p50], yerr=[[p50 - p10], [p90 - p50]], fmt="o", color=BLUE, ms=6, capsize=3, lw=1.6)
    ax.annotate(f"Q4'26 model: P50 ${p50:.0f}M\nP10-P90 ${p10:.0f}-{p90:.0f}M\noutlook ${OUTLOOK[0] / 1e6:.0f}-{OUTLOOK[1] / 1e6:.0f}M",
                (t, p90), xytext=(-8, 6), textcoords="offset points", ha="right", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(list(x) + [t], list(po["quarter"].str.replace("20", "'", n=1)) + ["'26Q4"], fontsize=7.5)
    ax.plot([], [], "s", color=GRAY, alpha=0.45, ms=9, label="company outlook range (single value: a point or floor)")
    ax.plot([], [], "o", color=INK, ms=5, label="actual, as first reported")
    ax.legend(loc="upper left", fontsize=7.5, frameon=False)
    ax.set_ylim(200, 900)
    ax.set_title("Subscription & services revenue: company outlook vs actual ($M)")

    ax = axs[1]
    names = list(comps.keys())
    y = np.arange(len(names))[::-1]
    for yi, n in zip(y, names):
        d = comps[n] / 1e6
        lo, mid, hi = np.percentile(d, [10, 50, 90])
        ax.plot([lo, hi], [yi, yi], color=AQUA if n.startswith("Stablecoin") else BLUE, lw=2.5, solid_capstyle="round")
        ax.plot([mid], [yi], "o", color=AQUA if n.startswith("Stablecoin") else BLUE, ms=7, mec="white", mew=1.2)
        ax.annotate(f"{n}: ${mid:.0f}M (P10-P90 {lo:.0f}-{hi:.0f})", (lo, yi), xytext=(0, 7), textcoords="offset points",
                    fontsize=8, color=INK, va="bottom")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color="#ececec")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(np.percentile(c, 90) for c in comps.values()) / 1e6 * 1.15)
    ax.set_ylim(-0.6, len(names) - 0.2)
    ax.set_title("Q4'26 S&S components ($M): median and P10-P90")
    fig.text(0.01, 0.005, NOTE + "\nOutlook ranges and actuals from Coinbase shareholder letters/decks on SEC EDGAR.",
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(FIG / "fig10_ss_check.png")


def main():
    pd.set_option("display.width", 200)
    rng = np.random.default_rng(3)
    q = pd.read_csv(ROOT / "data" / "quarterly_mapping.csv")
    uxf, u_avg, ff_avg, last_u, last_r = usdc_x_ff_q4()
    share, share_step = share_draws(q, rng)
    comps = {"Stablecoin revenue": uxf * share}
    sds = {}
    for c in OTHER:
        comps[LABEL[c]], sds[c] = rw_draws(q[c], rng)
    total = sum(comps.values())
    po = past_outlooks(q)

    print(f"USDC x fed funds, Q4'26 (USDC to {last_u}, fed funds to {last_r}, then held): ${uxf / 1e6:.0f}M; "
          f"avg USDC ${u_avg / 1e9:.1f}B, avg fed funds {ff_avg:.2f}%")
    print(f"share: P10/50/90 {np.percentile(share, [10, 50, 90]).round(3)}, step s.d. {share_step:.3f} (log)")
    print("other-line step s.d. (log):", {k: round(v, 3) for k, v in sds.items()})
    rows = []
    for k, d in list(comps.items()) + [("S&S total", total)]:
        p = np.percentile(d, [10, 50, 90]) / 1e6
        rows.append(dict(line=k, p10_musd=p[0], p50_musd=p[1], p90_musd=p[2]))
    out = pd.DataFrame(rows)
    out["q3_26_musd"] = [q.loc[q["quarter"] == "2026Q3", c].iloc[0] / 1e6 for c in ["stablecoin_revenue"] + OTHER] + [
        q.loc[q["quarter"] == "2026Q3", "subscription_services_revenue"].iloc[0] / 1e6]
    print(out.round(1).to_string(index=False))
    pin = ((total >= OUTLOOK[0]) & (total <= OUTLOOK[1])).mean()
    print(f"P(S&S within ${OUTLOOK[0] / 1e6:.0f}-{OUTLOOK[1] / 1e6:.0f}M) = {pin:.2f}; below {(total < OUTLOOK[0]).mean():.2f}; "
          f"above {(total > OUTLOOK[1]).mean():.2f}")
    print("\npast S&S outlooks vs actual (first reported):")
    show = po.copy()
    for c in ["value_low_usd", "value_high_usd", "subscription_services_revenue_first"]:
        show[c] = show[c] / 1e6
    print(show[show["quarter"] != "2026Q4"].round(0).to_string(index=False))
    out.round(3).to_csv(ROOT / "data" / "ss_check_q4_2026.csv", index=False)
    figure(po, total, comps)


if __name__ == "__main__":
    main()
