"""Step 2 EDA: what does Coinbase Exchange volume do after a spike? Writes fig5 and data/volume_spikes.csv.

Definitions
  w7        trailing 7-day volume
  baseline  mean of w7 over the 8 weeks ending the day before the 7-day window (so the spike is excluded)
  ratio     w7 / baseline. A spike episode is a local peak with ratio >= 1.6, peaks >= 45 days apart.
  type      crash if BTC's 7-day log return at the peak <= -10%, rally if >= +10%, else mixed
  w+k       non-overlapping 7-day volume k weeks after the peak, divided by the same pre-spike baseline

Also reports the late-December seasonal: Dec 13-31 daily volume relative to the preceding 8 weeks.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eda_step2 import BLUE, FIG, GRAY, INK, INK2, NOTE, ORANGE

ROOT = Path(__file__).resolve().parents[1]
WEEKS = [0, 1, 2, 3, 4, 6, 8, 12]


def load():
    v = pd.read_parquet(ROOT / "data" / "coinbase_exchange_daily_volume.parquet")
    v["date"] = pd.to_datetime(v["date"])
    return v.set_index("date")


def episodes(v, threshold=1.6, gap_days=45):
    w7 = v["volume_usd"].rolling(7).sum()
    base = w7.shift(7).rolling(56).mean()
    ratio = w7 / base
    ret7 = np.log(v["close_btc"]).diff(7)
    peaks = []
    for d in ratio[ratio >= threshold].sort_values(ascending=False).index:
        if all(abs((d - p).days) >= gap_days for p in peaks):
            peaks.append(d)
    rows = []
    for p in sorted(peaks):
        r = {"peak": p.date(), "ratio": ratio[p], "btc_7d_ret": ret7[p], "baseline_7d_usd": base[p]}
        r["type"] = "crash" if ret7[p] <= -0.10 else "rally" if ret7[p] >= 0.10 else "mixed"
        for k in WEEKS:
            e = p + pd.Timedelta(days=7 * k)
            r[f"w+{k}"] = w7[e] / base[p] if e in w7.index else np.nan
        rows.append(r)
    return pd.DataFrame(rows), w7, base, ratio


def late_december(v):
    """Daily volume Dec 13-31 / mean daily volume of the 8 weeks before Dec 13, per year."""
    out = {}
    for y in sorted(set(v.index.year)):
        a, b = pd.Timestamp(f"{y}-12-13"), pd.Timestamp(f"{y}-12-31")
        if b not in v.index:
            continue
        pre = v.loc[a - pd.Timedelta(days=56):a - pd.Timedelta(days=1), "volume_usd"].mean()
        out[y] = v.loc[a:b, "volume_usd"].mean() / pre
    return pd.Series(out, name="dec13_31_vs_prior8w")


def figure(t, current):
    n_mixed = int((t["type"] == "mixed").sum())
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for typ, color in [("rally", ORANGE), ("crash", BLUE)]:
        s = t[t["type"] == typ]
        for _, r in s.iterrows():
            ax.plot(WEEKS, [r[f"w+{k}"] for k in WEEKS], color=color, lw=0.8, alpha=0.35)
        med = s[[f"w+{k}" for k in WEEKS]].median()
        ax.plot(WEEKS, med.values, color=color, lw=2.6, marker="o", ms=5)
        ax.annotate(f"{typ}-driven spikes, median (n={len(s)})", (WEEKS[-1], med.iloc[-1]), xytext=(-4, 8 if typ == "rally" else -16),
                    textcoords="offset points", ha="right", color=INK, fontsize=8, fontweight="bold")
    ax.scatter([0], [current["ratio"]], s=70, color=INK, zorder=5)
    ax.annotate(f"Dec '26 peak ({current['peak']:%b %d}): {current['ratio']:.1f}x,\nBTC {current['btc_7d_ret'] * 100:+.0f}% in 7 days",
                (0, current["ratio"]), xytext=(14, 30), textcoords="offset points", va="center", fontsize=8, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.axhline(1, color=INK2, lw=1, ls="--")
    ax.annotate("pre-spike baseline", (WEEKS[0], 1), xytext=(4, -11), textcoords="offset points", ha="left", fontsize=7.5, color=INK2)
    ax.set_yscale("log")
    ax.set_yticks([0.25, 0.5, 1, 2, 4], ["0.25x", "0.5x", "1x", "2x", "4x"])
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_ylim(0.25, 7)
    ax.set_xticks(WEEKS, ["peak"] + [f"+{k}w" for k in WEEKS[1:]])
    ax.set_title("7-day Coinbase Exchange volume after spikes, relative to the 8 weeks before (log scale)")
    fig.text(0.01, 0.005, NOTE + f"\nSpike: 7d vol >= 1.6x baseline; crash/rally: BTC 7d return <= -10% / >= +10% ({n_mixed} mixed omitted).",
             fontsize=6.5, color=INK2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIG / "fig5_spike_decay.png")


def main():
    v = load()
    t, w7, base, ratio = episodes(v)
    cur_peak = ratio["2026-11-15":].idxmax()
    current = {"peak": cur_peak, "ratio": ratio[cur_peak], "btc_7d_ret": np.log(v["close_btc"]).diff(7)[cur_peak],
               "baseline_daily": base[cur_peak] / 7}
    past = t[pd.to_datetime(t["peak"]) < cur_peak - pd.Timedelta(days=30)]
    past.to_csv(ROOT / "data" / "volume_spikes.csv", index=False)
    figure(past, current)

    pd.set_option("display.width", 200)
    print(past.drop(columns="baseline_7d_usd").round(2).to_string(index=False))
    print("\nmedian w+k by type:")
    print(past.groupby("type")[[f"w+{k}" for k in WEEKS]].median().round(2).to_string())
    print(f"\ncurrent episode: peak {cur_peak.date()}, ratio {current['ratio']:.2f}, BTC 7d {current['btc_7d_ret']*100:+.1f}%,"
          f" baseline ${current['baseline_daily']/1e9:.2f}B/day")
    last3 = v["volume_usd"].iloc[-3:]
    print("last 3 days vs baseline:", (last3 / current["baseline_daily"]).round(2).to_dict())
    dec = late_december(v)
    print("\nDec 13-31 daily volume / prior 8 weeks:", dec.round(2).to_dict(), "median", round(dec.median(), 2))

    # What the decay + seasonal evidence implies for the rest of Q4'26 (Dec 13-31, 19 days); not a forecast model
    qtd = v.loc["2026-10-01":, "volume_usd"].sum()
    pre8 = v.loc["2026-10-15":"2026-12-12", "volume_usd"].mean()
    crash = past[past["type"] == "crash"][["w+1", "w+2", "w+3"]].mean(axis=1)
    lo, mid, hi = np.quantile(crash, [0.1, 0.5, 0.9])
    print(f"\nQ4'26 QTD ${qtd/1e9:.1f}B. Naive pace x92/73: ${qtd*92/73/1e9:.1f}B")
    for name, m in [("crash p10", lo), ("crash median", mid), ("crash p90", hi)]:
        rest = 19 * current["baseline_daily"] * m * dec.median()
        print(f"  {name:13s} decay {m:.2f}x baseline x Dec seasonal {dec.median():.2f}: rest ${rest/1e9:.1f}B -> Q4 ${(qtd+rest)/1e9:.1f}B")
    print(f"  (8-week trailing average ${pre8/1e9:.2f}B/day, for reference)")


if __name__ == "__main__":
    main()
