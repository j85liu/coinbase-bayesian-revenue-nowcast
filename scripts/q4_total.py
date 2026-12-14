"""Q4'26 total revenue = transaction (Step 4 model average) + S&S (posterior, ss_check.py) + other revenue.

Other revenue (corporate interest and other income, as presented in total revenue): random walk in logs from Q3'26, step
s.d. from the last eight quarter-on-quarter log changes; a drift variant (mean of the last four log changes) is reported
as a sensitivity. Lines are drawn independently.

  python scripts/q4_total.py                    distribution only
  python scripts/q4_total.py --consensus 1450   also P(total > consensus), consensus in USD millions (user-supplied;
                                                none is stored in this repo)

Reads data/derived/q4_2026_txn_draws.npy and q4_2026_ss_draws.npy (run nowcast_q4.py and ss_check.py first).
Writes data/q4_2026_total.csv and reports/figures/fig11_q4_total.png.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eda_step2 import AQUA, BLUE, FIG, GRAY, INK, INK2, NOTE, ORANGE

ROOT = Path(__file__).resolve().parents[1]
DER = ROOT / "data" / "derived"


def other_draws(q, n, rng, drift=False):
    x = np.log(q["other_revenue"].dropna().values)
    dx = np.diff(x)
    sd = np.std(dx[-8:], ddof=1)
    mu = x[-1] + (dx[-4:].mean() if drift else 0.0)
    return np.exp(rng.normal(mu, sd, n)), sd


def figure(lines, total):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    names = list(lines) + ["Total revenue"]
    y = np.arange(len(names))[::-1]
    for yi, nm in zip(y, names):
        d = (total if nm == "Total revenue" else lines[nm]) / 1e6
        lo, mid, hi = np.percentile(d, [10, 50, 90])
        c = ORANGE if nm == "Total revenue" else BLUE
        ax.plot([lo, hi], [yi, yi], color=c, lw=3 if nm == "Total revenue" else 2.5, solid_capstyle="round")
        ax.plot([mid], [yi], "o", color=c, ms=7, mec="white", mew=1.2)
        ax.annotate(f"{nm}: \\${mid:,.0f}M (P10-P90 {lo:,.0f}-{hi:,.0f})", (lo, yi), xytext=(0, 7), textcoords="offset points",
                    fontsize=8, color=INK, va="bottom")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color="#ececec")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, np.percentile(total, 90) / 1e6 * 1.08)
    ax.set_ylim(-0.6, len(names) - 0.2)
    ax.set_title("Q4'26 revenue by line ($M): median and P10-P90, as of the last data date")
    fig.text(0.01, 0.005, NOTE, fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / "fig11_q4_total.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--consensus", type=float, default=None, help="consensus total revenue for Q4'26, USD millions")
    args = ap.parse_args()
    q = pd.read_csv(ROOT / "data" / "quarterly_mapping.csv")
    txn = np.load(DER / "q4_2026_txn_draws.npy")
    ss = np.load(DER / "q4_2026_ss_draws.npy")
    n = min(len(txn), len(ss))
    rng = np.random.default_rng(11)
    txn, ss = rng.permutation(txn)[:n], rng.permutation(ss)[:n]
    oth, sd = other_draws(q, n, rng)
    oth_d, _ = other_draws(q, n, np.random.default_rng(12), drift=True)
    lines = {"Transaction revenue": txn, "Subscription & services": ss, "Other revenue": oth}
    total = txn + ss + oth
    total_d = txn + ss + oth_d
    rows = []
    for k, d in list(lines.items()) + [("Total revenue", total), ("Total revenue, other revenue with drift (sensitivity)", total_d)]:
        p = np.percentile(d, [10, 25, 50, 75, 90]) / 1e6
        rows.append(dict(line=k, p10_musd=p[0], p25_musd=p[1], p50_musd=p[2], p75_musd=p[3], p90_musd=p[4]))
    out = pd.DataFrame(rows)
    out.round(1).to_csv(ROOT / "data" / "q4_2026_total.csv", index=False)
    figure(lines, total)
    pd.set_option("display.width", 200)
    print(f"other revenue: Q3'26 ${q['other_revenue'].dropna().iloc[-1] / 1e6:.1f}M, step s.d. {sd:.3f} (log)")
    print(out.round(1).to_string(index=False))
    tv = np.var(total)
    print("share of variance of total (levels):", {k: round(float(np.var(v) / tv), 2) for k, v in lines.items()})
    if args.consensus is not None:
        c = args.consensus * 1e6
        print(f"P(total revenue > consensus ${args.consensus:,.0f}M) = {(total > c).mean():.2f}"
              f"  (other revenue with drift: {(total_d > c).mean():.2f})")


if __name__ == "__main__":
    main()
