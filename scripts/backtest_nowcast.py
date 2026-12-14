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

Variance inflation: a single factor k on the spread of simulated log rest-of-quarter volume around its median. For
each backtest quarter, k is chosen on the quarters whose results were public before that quarter began (point-in-time),
to bring 50% and 80% coverage closest to nominal over their as-of dates with volume still to come; k = 1 when there are
none. The k for the live nowcast uses all 12 quarters. Inflation is applied only if late-quarter 50% coverage is too
narrow without it; after the window-bias correction was dropped it is not (and the fitted k sits at the bottom of the
grid, i.e. the data would narrow, not widen), so the headline uses k = 1. Results are reported without inflation, with
point-in-time inflation, and for the earlier version with the window-bias correction.

Writes data/backtest_nowcast.csv (one row per quarter x as-of date), data/backtest_calibration.csv,
data/backtest_inflation.csv, reports/figures/fig13_backtest.png.
"""
import zlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eda_step2 import AQUA, BLUE, FIG, GRAY, INK, INK2, NOTE, ORANGE
from nowcast_engine import Engine, quarter_bounds
from nowcast_engine import CACHE

ROOT = Path(__file__).resolve().parents[1]
N = 4000
KEEP = 2000
BUCKETS = [(-1, 0, "0 (quarter over)"), (0, 15, "1-15"), (15, 30, "16-30"), (30, 60, "31-60"), (60, 92, "61-91")]


def run(e):
    q = e.q.set_index("quarter")
    quarters = [x for x in q.index if pd.notna(q.loc[x, "window"]) and pd.notna(q.loc[x, "rho"])]
    actual = pd.read_csv(ROOT / "data" / "quarterly_mapping.csv").set_index("quarter")["transaction_revenue_first"]
    rows, R, REST = [], [], []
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
                             p75=p[3], p90=p[4], pit=float((rev < a).mean()), log_err=np.log(a / p[2]),
                             obs=info["vol_observed"]))
            R.append(dr["rate"][:KEEP])
            REST.append(dr["rest"][:KEEP])
        e.save_cache()
        print(f"  {Q} done", flush=True)
    return pd.DataFrame(rows), np.array(R), np.array(REST)


K_GRID = np.round(np.arange(0.8, 3.01, 0.05), 2)


def apply_k(b, R, REST, k):
    """Percentiles, PIT and log error with the rest-of-quarter volume spread scaled by k."""
    lr = np.log(np.maximum(REST, 1.0))
    m = np.median(lr, axis=1, keepdims=True)
    rest = np.where(b["days_left"].values[:, None] > 0, np.exp(m + k[:, None] * (lr - m)) if np.ndim(k) else np.exp(m + k * (lr - m)), REST)
    rev = R / 1e4 * (b["obs"].values[:, None] + rest)
    p = np.percentile(rev, [10, 25, 50, 75, 90], axis=1)
    a = b["actual"].values
    out = b.copy()
    for i, c in enumerate(["p10", "p25", "p50", "p75", "p90"]):
        out[c] = p[i]
    out["pit"] = (rev < a[:, None]).mean(axis=1)
    out["log_err"] = np.log(a / p[2])
    return out


def loss(g):
    cov50 = ((g["pit"] > 0.25) & (g["pit"] < 0.75)).mean()
    cov80 = ((g["pit"] > 0.10) & (g["pit"] < 0.90)).mean()
    return (cov50 - 0.5) ** 2 + (cov80 - 0.8) ** 2


def point_in_time_k(e, b, R, REST):
    """k per backtest quarter from earlier quarters only; and k from all quarters (for the live nowcast)."""
    pub = e.q.set_index("quarter")["results_public"]
    sims = {k: apply_k(b, R, REST, k) for k in K_GRID}
    ks, rows = {}, []
    for Q in b["quarter"].unique():
        qs, _ = quarter_bounds(Q)
        prior = [x for x in b["quarter"].unique() if pub[x] < qs]
        if not prior:
            ks[Q] = 1.0
        else:
            ls = [loss(sims[k][b["quarter"].isin(prior) & (b["days_left"] > 0)]) for k in K_GRID]
            ks[Q] = float(K_GRID[int(np.argmin(ls))])
        rows.append(dict(quarter=Q, n_prior_quarters=len(prior), k=ks[Q]))
    ls_all = [loss(sims[k][b["days_left"] > 0]) for k in K_GRID]
    k_all = float(K_GRID[int(np.argmin(ls_all))])
    rows.append(dict(quarter="live (all 12 quarters)", n_prior_quarters=b["quarter"].nunique(), k=k_all))
    kvec = b["quarter"].map(ks).values
    return apply_k(b, R, REST, kvec), pd.DataFrame(rows), k_all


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


def figure(b, cal, b_before=None):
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
    c = cal[cal["subset"].str.startswith("days left") & (cal["version"] == cal["version"].iloc[0])].iloc[::-1]
    c0 = cal[cal["subset"].str.startswith("days left") & (cal["version"] == "previous: window bias, BMA weights")].iloc[::-1]
    x = np.arange(len(c))
    ax.plot(x, c["in_80"] * 100, "o-", color=BLUE, lw=2, ms=5)
    ax.plot(x, c["in_50"] * 100, "o-", color=AQUA, lw=2, ms=5)
    if len(c0):
        ax.plot(x, c0["in_80"] * 100, "o:", color=BLUE, lw=1.2, ms=3, alpha=0.6)
        ax.plot(x, c0["in_50"] * 100, "o:", color=AQUA, lw=1.2, ms=3, alpha=0.6)
        ax.annotate("dotted: previous version with the window-bias correction", (x[-1], c0["in_50"].iloc[-1] * 100), xytext=(-4, -14),
                    textcoords="offset points", ha="right", fontsize=7.5, color=INK2)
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
    e = Engine()
    b0, R, REST = run(e)
    np.savez_compressed(CACHE / "backtest_draws.npz", R=R, REST=REST)
    b1, ks, k_all = point_in_time_k(e, b0, R, REST)
    ks.to_csv(ROOT / "data" / "backtest_inflation.csv", index=False)
    b = b0.assign(pit_inflated=b1["pit"].values, p50_inflated=b1["p50"].values, k_point_in_time=b1["quarter"].map(
        ks.set_index("quarter")["k"]).values)
    b.drop(columns=["obs"]).round(5).to_csv(path, index=False)
    versions = [("headline: no window bias, no inflation", b0), ("no window bias, point-in-time inflation k", b1)]
    old = ROOT / "data" / "derived" / "backtest_nowcast_with_bias.csv"
    if old.exists():
        versions.append(("previous: window bias, BMA weights", pd.read_csv(old)))
    cal = pd.concat([calibration(x).assign(version=v) for v, x in versions])
    cal.round(4).to_csv(ROOT / "data" / "backtest_calibration.csv", index=False)
    figure(b0, cal)
    print("inflation factor k by quarter (point-in-time):")
    print(ks.to_string(index=False))
    for v, x in versions:
        e19 = x.loc[x["days_left"] == 19, "log_err"]
        e0 = x.loc[x["days_left"] == 0, "log_err"]
        print(f"\n== {v}: P50 log error at 19 days left mean {e19.mean():+.3f} median {e19.median():+.3f}; "
              f"at quarter end mean {e0.mean():+.3f} median {e0.median():+.3f}")
        print(calibration(x).round(3).to_string(index=False))
    return k_all


if __name__ == "__main__":
    main()
