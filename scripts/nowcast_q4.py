"""Step 4: daily nowcast of Q4'26 transaction revenue.

  revenue = rate (Step 3 posterior draws) x (exchange volume observed to date + simulated rest of quarter)

Rest-of-quarter volume is resampled from comparable historical periods, not drawn from a parametric model. Each
analog contributes its whole remaining-horizon path (one block = the full horizon), which keeps the persistence of
volume levels; a 7-day-block variant is shown to make that choice visible. Daily volume is day-of-week adjusted
before resampling (factors from the trailing year) and the target weekday pattern is put back on.

Remaining-volume models (as of date d, horizon d+1..Dec 31)
  A  unconditional    every past start date: path / trailing 28-day mean, scaled by the current 28-day mean
  B  same season      start dates within 7 calendar days of d in past years (carries holiday/late-December effects)
  C  post-crash spike past crash-type spikes (Step 2) at the same lag after the day their 7-day volume first
                      crossed 1.6x the pre-spike baseline: path / pre-spike baseline, scaled by the current pre-spike
                      baseline, times a late-December seasonal factor drawn from past years (relative to the
                      unconditional ratio). Alignment is point-in-time: on the crossing (Dec 4, BTC -28% over 7
                      days, observable that day) until the peak is confirmed, i.e. the 7-day ratio has fallen 15%
                      below its running maximum (Dec 10, confirming the Dec 9 peak); on the peak after that.
Headline: A before the Dec 4 crossing, C from Dec 4. B is shown, not used: for October start dates its pool is seven
past seasons, four of them bull-market fourth quarters, which is a thin basis for a seasonal.

The rate posterior changes on Oct 29, when Q3 results and the Oct 1-25 window were published (first anchor).
Rate and volume draws are independent, so var(log revenue) = var(log rate) + var(log volume) and the shares add to 1.

Writes data/nowcast_q4_2026_daily.csv, data/remaining_volume_alternatives.csv, fig8_nowcast_q4.png, fig9_remaining_volume.png.
"""
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eda_step2 import AQUA, BLUE, FIG, GRAY, INK, INK2, NOTE, ORANGE, YELLOW
from eda_spike_decay import episodes
from kalman_rate import fit, load_obs, q4_draws

ROOT = Path(__file__).resolve().parents[1]
Q_START, Q_END = pd.Timestamp("2026-10-01"), pd.Timestamp("2026-12-31")
CROSS = pd.Timestamp("2026-12-04")  # current spike: first day the 7-day ratio >= 1.6
ANCHOR = pd.Timestamp("2026-10-29")
HIST_START = pd.Timestamp("2019-03-01")
N = 20000


def load_volume():
    v = pd.read_parquet(ROOT / "data" / "coinbase_exchange_daily_volume.parquet")
    v["date"] = pd.to_datetime(v["date"])
    return v.set_index("date")["volume_usd"].asfreq("D")


def dow_factors(v):
    """Time-varying day-of-week factors: trailing-365-day mean of volume / centered 7-day mean, by weekday.
    Row t uses data through t-3 only (the centered mean needs three days ahead)."""
    r = v / v.rolling(7, center=True).mean()
    wd = v.index.day_of_week
    f = pd.DataFrame({w: r.where(wd == w).rolling(365, min_periods=30).mean() for w in range(7)}, index=v.index)
    f = f.ffill().shift(3).bfill()  # row t holds factors estimated through t-3
    return f.div(f.mean(axis=1), axis=0)


def adjust(v, f):
    return v / f.values[np.arange(len(v)), v.index.day_of_week]


def target_dow(f, d, days):
    """Day-of-week factors for future days, using the factors known at d."""
    row = f.loc[d]
    return np.array([row[x.weekday()] for x in days])


def paths_ratio(va, starts, H, denom):
    """Matrix of va[s+1..s+H] / denom[s] for each start s (integer positions)."""
    idx = np.asarray(starts)[:, None] + np.arange(1, H + 1)[None, :]
    return va[idx] / denom[np.asarray(starts)][:, None]


def remaining_volume(v, f, d, model, rng, n=N, block=None):
    """Simulated daily volume for d+1..Dec 31 (n x H, USD) under a remaining-volume model."""
    days = pd.date_range(d + pd.Timedelta(days=1), Q_END)
    H = len(days)
    if H == 0:
        return np.zeros((n, 0))
    va = adjust(v, f)
    m28 = va.rolling(28).mean()
    vals, m28v = va.values, m28.values
    pos = {t: i for i, t in enumerate(v.index)}
    i_d = pos[d]
    last_start = i_d - H - 1
    if model == "A":
        starts = [i for i in range(pos[HIST_START], last_start + 1) if not np.isnan(m28v[i])]
        R = paths_ratio(vals, starts, H, m28v)
        level = m28v[i_d]
    elif model == "B":
        starts = []
        for y in range(2019, d.year):
            c = pd.Timestamp(year=y, month=d.month, day=d.day)
            starts += [pos[c + pd.Timedelta(days=j)] for j in range(-7, 8) if HIST_START <= c + pd.Timedelta(days=j)
                       and pos.get(c + pd.Timedelta(days=j), 1e9) <= last_start]
        R = paths_ratio(vals, starts, H, m28v)
        level = m28v[i_d]
    elif model == "C":
        sp = pd.read_csv(ROOT / "data" / "volume_spikes.csv", parse_dates=["peak"])
        sp = sp[sp["type"] == "crash"]
        ratio, base = spike_ratio(v)
        kind, anchor = spike_anchor(ratio, d)
        lag = (d - anchor).days
        starts, denom = [], np.full(len(vals), np.nan)
        for _, e in sp.iterrows():
            c = crossing(ratio, e["peak"]) if kind == "crossing" else e["peak"]
            for j in range(-2, 3):
                s = pos[c] + lag + j
                if s + H < i_d:
                    starts.append(s)
                    denom[s] = base[c] / 7
        R = paths_ratio(vals, starts, H, denom)
        level = base[CROSS] / 7
    else:
        raise ValueError(model)
    if block is None:
        draw = R[rng.integers(0, len(R), n)]
    else:  # mix analogs block by block, keeping each block's position in the horizon
        draw = np.empty((n, H))
        for a in range(0, H, block):
            draw[:, a:a + block] = R[rng.integers(0, len(R), n)][:, a:a + block]
    if model == "C":  # late-December seasonal: one past year per simulated path, drawn independently of the analog
        sf = seasonal_factors(va, d, H)
        draw = draw * sf[rng.integers(0, len(sf), n)][:, None]
    return level * draw * target_dow(f, d, days)[None, :]


def spike_ratio(v):
    """7-day volume / pre-spike 8-week baseline, as defined in Step 2 (eda_spike_decay)."""
    w7 = v.rolling(7).sum()
    base = w7.shift(7).rolling(56).mean()
    return w7 / base, base


def crossing(ratio, peak, threshold=1.6):
    r = ratio[peak - pd.Timedelta(days=14):peak]
    return r[r >= threshold].index[0]


def spike_anchor(ratio, d, drop=0.85):
    """('peak', date) once the 7-day ratio has fallen to <= 85% of its running max since the crossing, else
    ('crossing', CROSS)."""
    r = ratio[CROSS:d]
    if ratio[d] <= drop * r.max():
        return "peak", r.idxmax()
    return "crossing", CROSS


def seasonal_factors(va, d, H):
    """Per past year: mean(d+1..Dec 31) / mean(56 days to d), divided by the median of the same ratio over all dates."""
    fy = []
    for y in range(2019, d.year):
        c = pd.Timestamp(year=y, month=d.month, day=d.day)
        fy.append(va[c + pd.Timedelta(days=1):pd.Timestamp(f"{y}-12-31")].mean() / va[c - pd.Timedelta(days=55):c].mean())
    fwd = va[::-1].rolling(H).mean()[::-1].shift(-1)
    back = va.rolling(56).mean()
    u = (fwd / back)[HIST_START:d - pd.Timedelta(days=H + 1)].median()
    return np.array(fy) / u


def headline_model(d):
    return "C" if d >= CROSS else "A"


def run_day(v, f, d, rate, rng, model=None, block=None):
    model = model or headline_model(d)
    obs = v[Q_START:d].sum()
    sim = remaining_volume(v, f, d, model, rng, block=block).sum(axis=1)
    vol = obs + sim
    r = rate[rng.integers(0, len(rate), N)]
    rev = r / 1e4 * vol
    lr, lv = np.log(r), np.log(vol)
    tot = np.var(lr) + np.var(lv)
    pct = lambda x, p: float(np.percentile(x, p))
    return dict(as_of=d.date(), model=model, rate_anchor="post Oct 29" if d >= ANCHOR else "pre Oct 29",
                vol_observed=obs, vol_rest_p10=pct(sim, 10), vol_rest_p50=pct(sim, 50), vol_rest_p90=pct(sim, 90),
                vol_q4_p10=pct(vol, 10), vol_q4_p50=pct(vol, 50), vol_q4_p90=pct(vol, 90),
                rate_p10=pct(r, 10), rate_p50=pct(r, 50), rate_p90=pct(r, 90),
                rev_p10=pct(rev, 10), rev_p25=pct(rev, 25), rev_p50=pct(rev, 50), rev_p75=pct(rev, 75), rev_p90=pct(rev, 90),
                share_var_rate=np.var(lr) / tot, share_var_volume=np.var(lv) / tot), rev, sim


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
    for dte, lab in [(ANCHOR, "Oct 29: Q3 results and\n~$165M Oct 1-25 disclosure"), (CROSS, "Dec 4: crash-driven volume spike\n(7-day volume 1.65x baseline);\nrest-of-quarter volume switches\nto post-crash analogs")]:
        for a in axs:
            a.axvline(dte, color=INK2, lw=0.8, ls="--")
        ax.annotate(lab, (dte, 1), xycoords=("data", "axes fraction"), xytext=(-4, -4),
                    textcoords="offset points", ha="right", va="top", fontsize=7.5, color=INK2)
    ax.set_ylabel("$M")
    ax.set_title("Q4'26 transaction revenue nowcast by as-of date ($M)")

    ax = axs[1]
    ax.stackplot(x, t["share_var_rate"] * 100, t["share_var_volume"] * 100, colors=[ORANGE, AQUA], alpha=0.85, step="mid",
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
             "(unconditional before Dec 4, post-crash-spike after).", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(FIG / "fig8_nowcast_q4.png")


def fig9(v, f, d, alts, sims):
    fig, axs = plt.subplots(2, 1, figsize=(9, 7.4), gridspec_kw={"height_ratios": [1.4, 1]})
    ax = axs[0]
    hist = v["2026-10-15":d] / 1e9
    ax.bar(hist.index, hist.values, color=BLUE, width=0.8)
    days = pd.date_range(d + pd.Timedelta(days=1), Q_END)
    s = sims["C"] / 1e9
    ax.fill_between(days, np.percentile(s, 10, axis=0), np.percentile(s, 90, axis=0), color=ORANGE, alpha=0.2, lw=0, step="mid")
    ax.plot(days, np.median(s, axis=0), color=ORANGE, lw=2, drawstyle="steps-mid")
    ax.annotate("simulated (model C): median and P10-P90 by day", (days[2], np.percentile(s, 90, axis=0)[2]), xytext=(0, 18),
                textcoords="offset points", fontsize=7.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7))
    ax.annotate("observed", (hist.index[0], hist.values[0]), xytext=(0, 4), textcoords="offset points", fontsize=7.5,
                color=INK, ha="left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.set_title(f"Coinbase Exchange daily volume ($B): observed to {d:%b %d}, then simulated")

    ax = axs[1]
    y = np.arange(len(alts))[::-1]
    for yi, (_, r) in zip(y, alts.iterrows()):
        c = ORANGE if r["model"] == "C" else BLUE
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
    ax.set_xlim(left=0, right=alts["vol_rest_p90"].max() / 1e9 * 1.45)
    ax.set_title(f"Rest-of-quarter exchange volume, Dec 13-31 ($B): P10, median, P90 by model")
    ax.spines["left"].set_visible(False)
    fig.text(0.01, 0.005, NOTE + " Simulated paths are resampled from past Coinbase Exchange volume.", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(FIG / "fig9_remaining_volume.png")


def main():
    pd.set_option("display.width", 220)
    v = load_volume()
    f = dow_factors(v)
    last = v.dropna().index[-1]
    q = load_obs()
    p = fit(q["rho"].values, q["window"].values)
    rate_pre, rate_post = q4_draws(q, p, as_of=ANCHOR - pd.Timedelta(days=1), n=N), q4_draws(q, p, n=N)
    rng = np.random.default_rng(42)

    rows = []
    for d in pd.date_range(Q_START, last):
        row, _, _ = run_day(v, f, d, rate_post if d >= ANCHOR else rate_pre, rng)
        rows.append(row)
    t = pd.DataFrame(rows)
    t.round(6).to_csv(ROOT / "data" / "nowcast_q4_2026_daily.csv", index=False)

    alts, sims = [], {}
    specs = [("A", None, "A  unconditional analogs"), ("B", None, "B  same season, past years"),
             ("C", None, "C  post-crash spike x late-Dec seasonal (headline)"), ("C", 7, "C  with 7-day blocks mixed across analogs")]
    for m, blk, lab in specs:
        row, rev, sim = run_day(v, f, last, rate_post, np.random.default_rng(7), model=m, block=blk)
        row["label"] = lab
        row["block_days"] = blk or (Q_END - last).days
        alts.append(row)
        if blk is None:
            sims[m] = remaining_volume(v, f, last, m, np.random.default_rng(7))
    alts = pd.DataFrame(alts)
    alts.round(6).to_csv(ROOT / "data" / "remaining_volume_alternatives.csv", index=False)
    fig8(t)
    fig9(v, f, last, alts, sims)

    show = t.copy()
    for c in [c for c in show.columns if c.startswith(("vol", "rev"))]:
        show[c] = show[c] / (1e9 if c.startswith("vol") else 1e6)
    cols = ["as_of", "model", "vol_observed", "vol_q4_p50", "rate_p50", "rev_p10", "rev_p50", "rev_p90", "share_var_rate"]
    print("Daily nowcast (vol $B, rev $M):")
    print(show[cols].iloc[[0, 14, 27, 28, 35, 42, 49, 56, 63, 66, 69, 70, 71, 72]].round(2).to_string(index=False))
    a = alts.copy()
    for c in [c for c in a.columns if c.startswith(("vol", "rev"))]:
        a[c] = a[c] / (1e9 if c.startswith("vol") else 1e6)
    print(f"\nAlternatives as of {last.date()} (vol $B, rev $M):")
    print(a[["label", "vol_rest_p10", "vol_rest_p50", "vol_rest_p90", "vol_q4_p50", "rev_p10", "rev_p50", "rev_p90",
             "share_var_rate"]].round(2).to_string(index=False))
    sf = seasonal_factors(adjust(v, f), last, (Q_END - last).days)
    print("\nlate-December seasonal factors by year 2019-2025 (vs unconditional):", np.round(sf, 2))
    print("current DOW factors (Mon..Sun):", f.loc[last].round(2).tolist())


if __name__ == "__main__":
    main()
