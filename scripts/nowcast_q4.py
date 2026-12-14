"""Step 4: daily nowcast of Q4'26 transaction revenue (driver for nowcast_engine.py, which holds the method).

  revenue = rate (Step 3 posterior draws) x (exchange volume observed to date + simulated rest of quarter)

For each as-of date from Oct 1 the engine uses only information public on that date: the rate posterior updates on
Oct 29 (Q3 results and the Oct 1-25 window); rest-of-quarter volume comes from analog model A (unconditional) and,
while a crash-driven spike is active (from Dec 4), A and C (post-crash analogs x seasonal) 50/50. B (same season) is
excluded; score-weighted (pseudo-BMA+) averaging is reported as a sensitivity.

Also: rate-volume dependence check (quarterly surprises and inside disclosure windows), and as-of-date sensitivities:
each model alone, C with 7-day blocks, and a rate-volume correlation of +/-0.2.

Writes data/nowcast_q4_2026_daily.csv, data/remaining_volume_alternatives.csv, data/rate_volume_dependence.csv,
data/derived/q4_2026_txn_draws.npy (ignored), fig8_nowcast_q4.png, fig9_remaining_volume.png.
"""
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from eda_step2 import AQUA, BLUE, FIG, GRAY, INK, INK2, NOTE, ORANGE, YELLOW
from nowcast_engine import CACHE, Engine, quarter_bounds, summarize

ROOT = Path(__file__).resolve().parents[1]
QUARTER = "2026Q4"
Q_START, Q_END = quarter_bounds(QUARTER)
CROSS = pd.Timestamp("2026-12-04")  # current spike: first day the 7-day ratio >= 1.6 (detected by the engine)
ANCHOR = pd.Timestamp("2026-10-29")
N = 20000


def dependence(e):
    """Rate surprise vs volume surprise. Quarterly: Kalman one-step surprise (= change in log rate, since the fitted
    quarter noise is 0) on the change in log exchange volume. Windows: log(rest-of-quarter rate / window rate) on
    log(rest-of-quarter daily volume / window daily volume)."""
    q = e.q[e.q["rho"].notna()].reset_index(drop=True)
    dr, dv = q["rho"].diff(), np.log(q["exch_volume_usd"]).diff()
    rows = []
    for name, m in [("quarterly 2021-2026", dr.notna()), ("quarterly 2023-2026", dr.notna() & (q["quarter"] >= "2023Q1"))]:
        r = stats.linregress(dv[m], dr[m])
        rows.append(dict(sample=name, n=int(m.sum()), beta=r.slope, se=r.stderr, corr=r.rvalue, p=r.pvalue))
    w = pd.read_csv(ROOT / "data" / "partial_quarter_check.csv").dropna(subset=["full_q_bps"])
    qm = pd.read_csv(ROOT / "data" / "quarterly_mapping.csv").set_index("quarter")
    x, y = [], []
    for _, r in w.iterrows():
        Q = qm.loc[r["quarter"]]
        rev_w, vol_w = r["disclosed_txn_musd"] * 1e6, r["window_exch_vol_busd"] * 1e9
        y.append(np.log((Q["transaction_revenue"] - rev_w) / (Q["exch_volume_usd"] - vol_w) / (rev_w / vol_w)))
        x.append(np.log((Q["exch_volume_usd"] - vol_w) / (Q["days_in_quarter"] - r["days"]) / (vol_w / r["days"])))
    r = stats.linregress(x, y)
    rows.append(dict(sample="inside disclosure windows", n=len(x), beta=r.slope, se=r.stderr, corr=r.rvalue, p=r.pvalue))
    return pd.DataFrame(rows)


def fig8(t):
    t = t.copy()
    t["as_of"] = pd.to_datetime(t["as_of"])
    fig, axs = plt.subplots(2, 1, figsize=(9, 7.4), sharex=True, gridspec_kw={"height_ratios": [1.7, 1]})
    ax = axs[0]
    x = t["as_of"]
    ax.fill_between(x, t["rev_p10"] / 1e6, t["rev_p90"] / 1e6, color=BLUE, alpha=0.15, lw=0, step="mid")
    ax.fill_between(x, t["rev_p25"] / 1e6, t["rev_p75"] / 1e6, color=BLUE, alpha=0.30, lw=0, step="mid")
    ax.plot(x, t["rev_p50"] / 1e6, color=BLUE, lw=2, drawstyle="steps-mid")
    last = t.iloc[-1]
    ax.annotate(f"as of {last['as_of']:%b %d}: P50 ${last['rev_p50'] / 1e6:.0f}M\nP10-P90 ${last['rev_p10'] / 1e6:.0f}-"
                f"{last['rev_p90'] / 1e6:.0f}M", (x.iloc[-1], last["rev_p90"] / 1e6), xytext=(-4, 12),
                textcoords="offset points", ha="right", fontsize=8, color=INK)
    first = t.iloc[0]
    ax.annotate("P10-P90", (x.iloc[2], t["rev_p90"].iloc[2] / 1e6), xytext=(0, 4), textcoords="offset points", fontsize=7.5, color=INK2)
    ax.annotate("P25-P75", (x.iloc[2], t["rev_p75"].iloc[2] / 1e6), xytext=(0, 4), textcoords="offset points", fontsize=7.5, color=INK2)
    for dte, lab in [(ANCHOR, "Oct 29: Q3 results and\n~$165M Oct 1-25 disclosure"), (CROSS, "Dec 4: crash-driven volume spike\n(7-day volume 1.65x baseline);\npost-crash analogs (C) enter\nat 50%")]:
        for a in axs:
            a.axvline(dte, color=INK2, lw=0.8, ls="--")
        ax.annotate(lab, (dte, 1), xycoords=("data", "axes fraction"), xytext=(-4, -4),
                    textcoords="offset points", ha="right", va="top", fontsize=7.5, color=INK2)
    ax.set_ylabel("$M")
    ax.set_title("Q4'26 transaction revenue nowcast by as-of date ($M)")

    ax = axs[1]
    ax.stackplot(x, t["share_var_rate"] * 100, (1 - t["share_var_rate"]) * 100, colors=[ORANGE, AQUA], alpha=0.85, step="mid",
                 edgecolor="white", linewidth=0.5)
    ax.annotate("rest-of-quarter exchange volume", (x.iloc[len(x) // 2], 80), ha="center", fontsize=8, color=INK)
    ax.annotate("rate (bps on exchange volume)", (x.iloc[2], 3), ha="left", fontsize=8, color=INK)
    ax.set_ylim(0, 100)
    ax.set_ylabel("%")
    last = t.iloc[-1]
    ax.annotate(f"{last['share_var_rate'] * 100:.0f}%", (x.iloc[-1], last["share_var_rate"] * 100), xytext=(4, -4),
                textcoords="offset points", fontsize=8, color=INK, va="top")
    ax.set_title("Share of the variance of log revenue: rate vs rest-of-quarter volume (%)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    fig.text(0.01, 0.005, NOTE + "\nRate draws from Step 3; rest-of-quarter volume resampled from historical analogs "
             "(unconditional; 50/50 with post-crash analogs while a spike is active).", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(FIG / "fig8_nowcast_q4.png")


def fig9(v, d, alts, sims):
    fig, axs = plt.subplots(2, 1, figsize=(9, 8.4), gridspec_kw={"height_ratios": [1.2, 1.2]})
    ax = axs[0]
    hist = v["2026-10-15":d] / 1e9
    ax.bar(hist.index, hist.values, color=BLUE, width=0.8)
    days = pd.date_range(d + pd.Timedelta(days=1), Q_END)
    s = sims / 1e9
    ax.fill_between(days, np.percentile(s, 10, axis=0), np.percentile(s, 90, axis=0), color=ORANGE, alpha=0.2, lw=0, step="mid")
    ax.plot(days, np.median(s, axis=0), color=ORANGE, lw=2, drawstyle="steps-mid")
    ax.annotate("simulated (A and C 50/50): median and P10-P90 by day", (days[2], np.percentile(s, 90, axis=0)[2]), xytext=(0, 18),
                textcoords="offset points", fontsize=7.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7))
    ax.annotate("observed", (hist.index[0], hist.values[0]), xytext=(0, 4), textcoords="offset points", fontsize=7.5,
                color=INK, ha="left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.set_title(f"Coinbase Exchange daily volume ($B): observed to {d:%b %d}, then simulated")

    ax = axs[1]
    y = np.arange(len(alts))[::-1]
    for yi, (_, r) in zip(y, alts.iterrows()):
        c = ORANGE if r["label"].startswith("Headline") else BLUE
        ax.plot([r["vol_rest_p10"] / 1e9, r["vol_rest_p90"] / 1e9], [yi, yi], color=c, lw=2.5, solid_capstyle="round")
        ax.plot([r["vol_rest_p50"] / 1e9], [yi], "o", color=c, ms=7, mec="white", mew=1.2)
        ax.annotate(f"Q4 txn rev P50 ${r['rev_p50'] / 1e6:.0f}M", (r["vol_rest_p90"] / 1e9, yi), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=7.5, color=INK)
        ax.annotate(r["label"], (r["vol_rest_p10"] / 1e9, yi), xytext=(0, 8), textcoords="offset points", fontsize=8,
                    color=INK, va="bottom")
    ax.set_yticks([])
    ax.set_ylim(-0.6, len(alts) - 0.3)
    ax.grid(axis="x", color="#ececec")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(left=0, right=alts["vol_rest_p90"].max() / 1e9 * 1.5)
    ax.set_title(f"Rest-of-quarter exchange volume, Dec 13-31 ($B): P10, median, P90 by model")
    ax.spines["left"].set_visible(False)
    fig.text(0.01, 0.005, NOTE + " Simulated paths are resampled from past Coinbase Exchange volume.", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(FIG / "fig9_remaining_volume.png")


def mixture_daily(e, d, w, spike, n=4000, seed=5):
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n, [w[m] for m in w])
    return np.vstack([e.simulate_rest(d, Q_END, m, rng, k, spike) for m, k in zip(w, counts) if k > 0])


def main():
    pd.set_option("display.width", 220)
    e = Engine()
    last = e.last

    dep = dependence(e)
    dep.round(4).to_csv(ROOT / "data" / "rate_volume_dependence.csv", index=False)
    print("Rate vs volume surprises:")
    print(dep.round(3).to_string(index=False))

    rows = []
    for d in pd.date_range(Q_START, last):
        info, draws = e.nowcast(QUARTER, d, n=N)
        rows.append(summarize(info, draws))
    t = pd.DataFrame(rows)
    t.round(6).to_csv(ROOT / "data" / "nowcast_q4_2026_daily.csv", index=False)
    e.save_cache()

    alts = []
    specs = [("fixed", 0.0, None, "Headline: A and C 50/50"), ("bma", 0.0, None, "Score-weighted average (sensitivity)"), ("A", 0.0, None, "A  unconditional analogs"),
             ("B", 0.0, None, "B  same season, past years"), ("C", 0.0, None, "C  post-crash spike x seasonal"),
             ("C", 0.0, 7, "C  with 7-day blocks mixed across analogs"),
             ("fixed", 0.2, None, "Headline, rate-volume corr +0.2"), ("fixed", -0.2, None, "Headline, rate-volume corr -0.2")]
    for mode, rho, blk, lab in specs:
        info, draws = e.nowcast(QUARTER, last, n=N, mode=mode, rho=rho, block=blk, seed=7)
        row = summarize(info, draws)
        if mode == "bma" and rho == 0:
            lab += f": A {row['w_A']:.2f}, B {row['w_B']:.2f}, C {row['w_C']:.2f}"
        row.update(label=lab, mode=mode, rho=rho, block_days=blk or (Q_END - last).days)
        alts.append(row)
        if mode == "fixed" and rho == 0 and blk is None:
            CACHE.mkdir(parents=True, exist_ok=True)
            np.save(CACHE / "q4_2026_txn_draws.npy", draws["rev"])
            np.save(CACHE / "q4_2026_exch_volume_draws.npy", draws["vol"])
            np.save(CACHE / "q4_2026_rate_draws.npy", draws["rate"])
    alts = pd.DataFrame(alts)
    alts.round(6).to_csv(ROOT / "data" / "remaining_volume_alternatives.csv", index=False)
    head = alts.iloc[0]
    w = {m: head[f"w_{m}"] for m in "ABC" if head[f"w_{m}"] > 0}
    sims = mixture_daily(e, last, w, e.active_spike(last))
    fig8(t)
    fig9(e.v, last, alts.iloc[:6], sims)

    show = t.copy()
    for c in [c for c in show.columns if c.startswith(("vol", "rev"))]:
        show[c] = show[c] / (1e9 if c.startswith("vol") else 1e6)
    cols = ["as_of", "spike", "w_A", "w_B", "w_C", "n_eval", "vol_observed", "vol_q_p50", "rate_p50", "rev_p10", "rev_p50",
            "rev_p90", "share_var_rate"]
    print("\nDaily nowcast (vol $B, rev $M):")
    print(show[cols].iloc[[0, 14, 27, 28, 35, 42, 49, 56, 63, 64, 66, 69, 70, 71, 72]].round(2).to_string(index=False))
    a = alts.copy()
    for c in [c for c in a.columns if c.startswith(("vol", "rev"))]:
        a[c] = a[c] / (1e9 if c.startswith("vol") else 1e6)
    print(f"\nAlternatives as of {last.date()} (vol $B, rev $M):")
    print(a[["label", "w_A", "w_B", "w_C", "vol_rest_p10", "vol_rest_p50", "vol_rest_p90", "rev_p10", "rev_p50", "rev_p90",
             "share_var_rate"]].round(2).to_string(index=False))
    w_last, n_eval, lpd = e.weights(last, (Q_END - last).days, e.active_spike(last))
    print(f"\nscore-weighted (sensitivity) weights at {last.date()}: {dict((k, round(v, 3)) for k, v in w_last.items())} from {n_eval} past crash spikes;"
          f" summed log scores A/B/C: {lpd.sum(axis=0).round(2)}")


if __name__ == "__main__":
    main()
