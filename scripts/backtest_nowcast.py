"""Step 7: point-in-time backtest of the daily transaction-revenue nowcast on every past quarter with a partial-quarter
disclosure (12 quarters, 2023Q1-2026Q3).

For each quarter and each as-of date from the first day to the last, the engine (nowcast_engine.py) uses only what was
public on that date: volume to date; the rate posterior from results and windows published by then, with parameters
re-fitted on those data; model weights scored on outcomes known by then. The outcome is transaction revenue as first
reported.

Reports: PIT values (share of simulated revenue below the actual), coverage of the central 50% and 80% intervals overall,
before vs after the disclosure, and by days left in the quarter; the median absolute log error and interval width by days
left (the narrowing, out of sample). As-of dates within a quarter are strongly dependent, so the effective sample is
closer to 12 than to ~1,100; per-quarter results are reported too.

Writes data/backtest_nowcast.csv (one row per quarter x as-of date), data/backtest_calibration.csv,
reports/figures/fig13_backtest.png.
"""
import zlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eda_step2 import AQUA, BLUE, FIG, GRAY, INK, INK2, NOTE, ORANGE
from nowcast_engine import Engine, quarter_bounds

ROOT = Path(__file__).resolve().parents[1]
N = 4000
BUCKETS = [(-1, 0, "0 (quarter over)"), (0, 15, "1-15"), (15, 30, "16-30"), (30, 60, "31-60"), (60, 92, "61-91")]


def run(e):
    q = e.q.set_index("quarter")
    quarters = [x for x in q.index if pd.notna(q.loc[x, "window"]) and pd.notna(q.loc[x, "rho"])]
    actual = pd.read_csv(ROOT / "data" / "quarterly_mapping.csv").set_index("quarter")["transaction_revenue_first"]
    rows = []
    for Q in quarters:
        qs, qe = quarter_bounds(Q)
        for d in pd.date_range(qs, qe):
            info, dr = e.nowcast(Q, d, n=N, seed=zlib.crc32(f"{Q}{d.date()}".encode()))
            rev = dr["rev"]
            a = actual[Q]
            p = np.percentile(rev, [10, 25, 50, 75, 90])
            rows.append(dict(quarter=Q, as_of=d.date(), days_left=(qe - d).days,
                             after_disclosure=bool(d >= q.loc[Q, "window_public"]), spike=info["spike"],
                             w_A=info["w_A"], w_B=info["w_B"], w_C=info["w_C"], actual=a, p10=p[0], p25=p[1], p50=p[2],
                             p75=p[3], p90=p[4], pit=float((rev < a).mean()), log_err=np.log(a / p[2])))
        e.save_cache()
        print(f"  {Q} done", flush=True)
    return pd.DataFrame(rows)


def calibration(b):
    def stats(g):
        return pd.Series(dict(n=len(g), quarters=g["quarter"].nunique(), in_50=((g["pit"] > 0.25) & (g["pit"] < 0.75)).mean(),
                              in_80=((g["pit"] > 0.10) & (g["pit"] < 0.90)).mean(), mean_pit=g["pit"].mean(),
                              median_abs_log_err=g["log_err"].abs().median(),
                              median_p90_over_p10=np.median(g["p90"] / g["p10"])))
    rows = [("all as-of dates", stats(b)), ("before the disclosure", stats(b[~b["after_disclosure"]])),
            ("after the disclosure", stats(b[b["after_disclosure"]]))]
    for lo, hi, lab in BUCKETS:
        rows.append((f"days left {lab}", stats(b[(b["days_left"] > lo) & (b["days_left"] <= hi)])))
    rows.append(("19 days left (as now)", stats(b[b["days_left"] == 19])))
    out = pd.DataFrame([r for _, r in rows])
    out.insert(0, "subset", [k for k, _ in rows])
    return out


def figure(b, cal):
    fig, axs = plt.subplots(3, 1, figsize=(9, 10.5))
    ax = axs[0]
    bins = np.linspace(0, 1, 11)
    h, _ = np.histogram(b["pit"], bins=bins)
    ax.bar(bins[:-1] + 0.05, h / len(b) * 10, width=0.092, color=BLUE)
    h19, _ = np.histogram(b.loc[b["days_left"] == 19, "pit"], bins=bins)
    ax.plot(bins[:-1] + 0.05, h19 / max(h19.sum(), 1) * 10, "o", color=ORANGE, ms=6)
    ax.axhline(1, color=INK2, lw=1, ls="--")
    ax.annotate("dashed: uniform (calibrated)", (1.0, 1), xytext=(0, 4), textcoords="offset points", fontsize=7.5,
                color=INK2, ha="right")
    ax.annotate("dots: one as-of date per quarter, 19 days left (n=12)", (0.62, 2.3), fontsize=7.5, color=INK, ha="left")
    ax.set_ylim(0, 2.8)
    ax.set_xticks(bins, [f"{x:.1f}" for x in bins], fontsize=7.5)
    ax.set_title(f"PIT histogram: share of simulated revenue below the actual (bars: all {len(b):,} as-of dates; density)")

    ax = axs[1]
    c = cal[cal["subset"].str.startswith("days left")].iloc[::-1]
    x = np.arange(len(c))
    ax.plot(x, c["in_80"] * 100, "o-", color=BLUE, lw=2, ms=5)
    ax.plot(x, c["in_50"] * 100, "o-", color=AQUA, lw=2, ms=5)
    ax.axhline(80, color=BLUE, lw=0.8, ls="--")
    ax.axhline(50, color=AQUA, lw=0.8, ls="--")
    ax.annotate("80% interval (dashed: nominal)", (x[0], c["in_80"].iloc[0] * 100), xytext=(6, 6), textcoords="offset points",
                fontsize=7.5, color=INK)
    ax.annotate("50% interval", (x[0], c["in_50"].iloc[0] * 100), xytext=(6, -12), textcoords="offset points", fontsize=7.5, color=INK)
    ax.set_xticks(x, c["subset"].str.replace("days left ", ""), fontsize=7.5)
    ax.set_xlabel("days left in the quarter at the as-of date")
    ax.set_ylim(0, 105)
    ax.set_title("Coverage of the nowcast intervals by days left (% of as-of dates; 12 quarters)")

    ax = axs[2]
    g = b.groupby("days_left").agg(err=("log_err", lambda s: s.abs().median()), width=("p90", "size"))
    g["width"] = b.groupby("days_left").apply(lambda s: np.median(np.log(s["p90"] / s["p10"])), include_groups=False)
    ax.plot(g.index, g["width"] * 100, color=BLUE, lw=2)
    ax.plot(g.index, g["err"] * 100, color=ORANGE, lw=2)
    ax.annotate("P10-P90 width (log %, median)", (g.index[60], g["width"].iloc[60] * 100), xytext=(0, 8), textcoords="offset points",
                fontsize=7.5, color=INK)
    ax.annotate("|log error| of P50 (median)", (g.index[60], g["err"].iloc[60] * 100), xytext=(0, 12), textcoords="offset points",
                fontsize=7.5, color=INK)
    ax.invert_xaxis()
    ax.set_xlabel("days left in the quarter")
    ax.set_title("Out-of-sample narrowing: interval width and P50 error vs days left (%)")
    fig.text(0.01, 0.005, NOTE + "\nBacktest: 12 quarters with partial-quarter disclosures, 2023Q1-2026Q3, point-in-time.",
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    fig.savefig(FIG / "fig13_backtest.png")


def main():
    pd.set_option("display.width", 220)
    path = ROOT / "data" / "backtest_nowcast.csv"
    import sys
    if "--figure-only" in sys.argv:
        b = pd.read_csv(path)
    else:
        b = run(Engine())
        b.round(5).to_csv(path, index=False)
    cal = calibration(b)
    cal.round(4).to_csv(ROOT / "data" / "backtest_calibration.csv", index=False)
    figure(b, cal)
    print(cal.round(3).to_string(index=False))
    per_q = b.groupby("quarter").apply(lambda g: pd.Series(dict(
        in_80=((g["pit"] > 0.1) & (g["pit"] < 0.9)).mean(), in_50=((g["pit"] > 0.25) & (g["pit"] < 0.75)).mean(),
        pit_19d=g.loc[g["days_left"] == 19, "pit"].iloc[0], err_19d=g.loc[g["days_left"] == 19, "log_err"].iloc[0],
        pit_end=g.loc[g["days_left"] == 0, "pit"].iloc[0])), include_groups=False)
    print("\nper quarter:")
    print(per_q.round(2).to_string())


if __name__ == "__main__":
    main()
