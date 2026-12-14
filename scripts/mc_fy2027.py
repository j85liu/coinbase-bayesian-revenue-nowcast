"""Step 6: FY2027 revenue Monte Carlo, quarterly, kept simple.

Start (Q4'26): exchange volume and rate draws from the Step 4 nowcast; USDC x fed funds and the stablecoin share as in
ss_check.py; other lines from Q3'26 actuals.

Per quarter of 2027
  exchange volume   block bootstrap of historical quarterly log changes, 2021Q2-2026Q3 (the period with reported revenue;
                    2019-21 changes, from a base a fifth of today's, give 10-15x year paths and are shown only as a
                    sensitivity): one block = four consecutive quarters (a year path), starting after a quarter in the
                    same volatility regime as now. Regime: BTC 30-day realized volatility at quarter end above/below
                    its median over the window (now: high).
  rate              random walk in log bps from the Q4'26 posterior, step variance drawn from the Step 3 parameter
                    posterior. Independent of volume (Step 4 found no meaningful rate-volume correlation).
  USDC supply       block bootstrap (four consecutive quarters) of quarterly log changes, 2023Q1-2026Q3 (the mature
                    period: earlier growth of 40-90% a quarter is not a guide), independent of the volume block.
  fed funds         no futures-implied path is freely available (FRED carries none); the 3-month bill (4.25% vs 4.14%
                    effective) is consistent with flat. Flat at the current effective rate, with a persistent shock whose
                    P10-P90 widens linearly to +/-50 bp by Q4'27.
  stablecoin share  random walk in logs from the Q4'26 posterior (step s.d. as estimated in ss_check.py)
  other S&S lines and other revenue: random walks in logs from Q3'26 with step s.d. from the last eight changes.

Layers are added one at a time to show how each moves P50 and the P10-P90 range. BTC price regime sensitivity: the
volume block is restricted to year paths whose cumulative BTC log return was bear (< -30%), flat, or bull (> +30%).

Writes data/fy2027_mc.csv, data/fy2027_layers.csv, data/fy2027_btc_regimes.csv, reports/figures/fig12_fy2027.png.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eda_step2 import AQUA, BLUE, FIG, GRAY, INK, INK2, NOTE, ORANGE
from kalman_rate import draw_params, fit, load_obs
from ss_check import OTHER, share_draws, usdc_x_ff_q4

ROOT = Path(__file__).resolve().parents[1]
DER = ROOT / "data" / "derived"
N = 20000
QUARTERS = ["2027Q1", "2027Q2", "2027Q3", "2027Q4"]
DAYS = np.array([90, 91, 92, 92])
FF_BAND = 0.50  # P10-P90 half-width by Q4'27, percentage points
VOL_START = "2021Q2"  # first quarterly volume change used


def history():
    q = pd.read_csv(ROOT / "data" / "quarterly_mapping.csv")
    v = pd.read_parquet(ROOT / "data" / "coinbase_exchange_daily_volume.parquet")
    v["date"] = pd.to_datetime(v["date"])
    v["quarter"] = v["date"].dt.to_period("Q").astype(str)
    q["rv_end"] = q["quarter"].map(v.groupby("quarter")["btc_realized_vol_30d"].last())
    q["dV"] = np.log(q["exch_volume_usd"]).diff()
    q["dU"] = np.log(q["usdc_avg"]).diff()
    q["dB"] = np.log(q["btc_close_avg"]).diff()
    return q


def volume_blocks(q, regime=None, btc=None, start=None):
    """Year paths (n x 4) of volume log changes from `start` to 2026Q3, starting after a quarter in `regime`."""
    start = start or VOL_START
    first = str(pd.Period(start, freq="Q") - 1)
    h = q[(q["quarter"] >= first) & (q["quarter"] <= "2026Q3")].reset_index(drop=True)
    med = h["rv_end"].median()
    out, cum_btc = [], []
    for i in range(1, len(h) - 3):  # change i follows quarter i-1
        if h.loc[i, "quarter"] < start:
            continue
        prev_high = h.loc[i - 1, "rv_end"] > med
        if regime is not None and prev_high != (regime == "high"):
            continue
        b = h.loc[i:i + 3, "dB"].sum()
        if btc == "bear" and not b < -0.30 or btc == "flat" and not -0.30 <= b <= 0.30 or btc == "bull" and not b > 0.30:
            continue
        out.append(h.loc[i:i + 3, "dV"].values)
        cum_btc.append(b)
    return np.array(out), np.array(cum_btc), med


def usdc_blocks(q):
    h = q[(q["quarter"] >= "2023Q1") & (q["quarter"] <= "2026Q3")]["dU"].values
    return np.array([h[i:i + 4] for i in range(len(h) - 3)])


def rw(last, sd, steps, n, rng):
    return last * np.exp(np.cumsum(rng.normal(0, sd, (n, steps)), axis=1))


def simulate(L, q, start, rng, regime="high", btc=None, vol_start=None):
    """L: set of active layers. Returns dict of (n x 4) quarterly arrays in USD."""
    n = N
    pick = lambda a: a[rng.integers(0, len(a), n)]
    # starting point
    if "start" in L:
        V0, r0 = start["vol"][:n], start["rate"][:n]
    else:
        V0, r0 = np.full(n, np.median(start["vol"])), np.full(n, np.median(start["rate"]))
    # exchange volume
    if "volume" in L:
        blocks, _, _ = volume_blocks(q, regime if "regime" in L else None, btc, vol_start)
        dV = pick(blocks)
    else:
        dV = np.zeros((n, 4))
    V = V0[:, None] * np.exp(np.cumsum(dV, axis=1))
    # rate
    if "rate" in L:
        qd, _, _ = draw_params(start["p"], n, rng)
        r = r0[:, None] * np.exp(np.cumsum(rng.normal(0, 1, (n, 4)) * np.sqrt(qd)[:, None], axis=1))
    else:
        r = np.repeat(r0[:, None], 4, axis=1)
    txn = r / 1e4 * V
    # stablecoin
    U = start["usdc"] * (np.exp(np.cumsum(pick(usdc_blocks(q)), axis=1)) if "usdc" in L else np.ones((n, 4)))
    ff = start["ff"] + (rng.normal(0, FF_BAND / 1.2816, n)[:, None] * np.arange(1, 5)[None, :] / 4 if "ff" in L else 0.0)
    ff = np.maximum(ff, 0.0)
    share = start["share"][:n] if "share" in L else np.full(n, np.median(start["share"]))
    share = share[:, None] * (np.exp(np.cumsum(rng.normal(0, start["share_step"], (n, 4)), axis=1)) if "share" in L else 1.0)
    stable = U * ff / 100 * DAYS / 365 * share
    # other lines: random walks over 5 steps from Q3'26, keep the last 4
    others = {}
    for c in OTHER + ["other_revenue"]:
        x = np.log(q[c].dropna().values)
        sd = np.std(np.diff(x)[-8:], ddof=1)
        last = np.exp(x[-1])
        others[c] = rw(last, sd, 5, n, rng)[:, 1:] if "others" in L else np.full((n, 4), last)
    ss = stable + sum(others[c] for c in OTHER)
    total = txn + ss + others["other_revenue"]
    return dict(txn=txn, stable=stable, ss=ss, other=others["other_revenue"], total=total, V=V, r=r)


LAYERS = [("start", "Q4'26 starting uncertainty (volume, rate)"), ("volume", "exchange volume: year-path bootstrap"),
          ("regime", "condition volume on volatility regime"), ("rate", "rate random walk"),
          ("usdc", "USDC supply growth bootstrap"), ("ff", "fed funds +/-50 bp"),
          ("share", "stablecoin share random walk"), ("others", "other S&S lines and other revenue random walks")]


def pct(x, p=(10, 50, 90)):
    return np.percentile(x, p)


def figure(q, full, layers, regimes):
    fig, axs = plt.subplots(3, 1, figsize=(9, 11), gridspec_kw={"height_ratios": [1.3, 1.1, 0.8]})
    ax = axs[0]
    hist = q[(q["quarter"] >= "2024Q1") & q["total_revenue"].notna()]
    xh = np.arange(len(hist))
    ax.bar(xh, hist["total_revenue"] / 1e9, color=GRAY, width=0.7)
    q4 = np.load(DER / "q4_2026_total_draws.npy") if (DER / "q4_2026_total_draws.npy").exists() else None
    x = len(hist)
    labels = list(hist["quarter"].str.replace("20", "'", n=1))
    if q4 is not None:
        lo, mid, hi = pct(q4) / 1e9
        ax.bar(x, mid, color=BLUE, alpha=0.5, width=0.7)
        ax.errorbar([x], [mid], yerr=[[mid - lo], [hi - mid]], fmt="none", color=INK, capsize=3, lw=1.2)
        labels.append("'26Q4")
        x += 1
    for k in range(4):
        lo, mid, hi = pct(full["total"][:, k]) / 1e9
        ax.bar(x + k, mid, color=ORANGE, alpha=0.6, width=0.7)
        ax.errorbar([x + k], [mid], yerr=[[mid - lo], [hi - mid]], fmt="none", color=INK, capsize=3, lw=1.2)
        labels.append(QUARTERS[k].replace("20", "'", 1))
    ax.set_xticks(np.arange(len(labels)), labels, fontsize=7.5)
    fy = full["total"].sum(axis=1) / 1e9
    lo, mid, hi = pct(fy)
    ax.set_title(f"Total revenue by quarter ($B): reported (gray), Q4'26 nowcast (blue), 2027 simulated (orange; P50, "
                 f"P10-P90)\nFY2027: P50 \\${mid:.1f}B, P10-P90 \\${lo:.1f}-{hi:.1f}B", fontsize=9.5)

    ax = axs[1]
    y = np.arange(len(layers))[::-1]
    for yi, (_, r) in zip(y, layers.iterrows()):
        ax.plot([r["p10_busd"], r["p90_busd"]], [yi, yi], color=BLUE, lw=2.5, solid_capstyle="round")
        ax.plot([r["p50_busd"]], [yi], "o", color=BLUE, ms=6, mec="white", mew=1.2)
        ax.annotate(f"+ {r['layer_label']}" if yi < len(layers) - 1 else r["layer_label"], (r["p90_busd"], yi), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=7.5, color=INK)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color="#ececec")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(layers["p10_busd"].min() * 0.9, layers["p90_busd"].max() * 1.6)
    ax.set_title("FY2027 total revenue ($B) as layers are added (cumulative, top to bottom): P50 and P10-P90")

    ax = axs[2]
    y = np.arange(len(regimes))[::-1]
    for yi, (_, r) in zip(y, regimes.iterrows()):
        ax.plot([r["p10_busd"], r["p90_busd"]], [yi, yi], color=AQUA, lw=2.5, solid_capstyle="round")
        ax.plot([r["p50_busd"]], [yi], "o", color=AQUA, ms=6, mec="white", mew=1.2)
        ax.annotate(f"{r['scenario']}: P50 \\${r['p50_busd']:.1f}B (n paths {int(r['n_paths'])})", (r["p90_busd"], yi),
                    xytext=(8, 0), textcoords="offset points", va="center", fontsize=7.5, color=INK)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color="#ececec")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(regimes["p10_busd"].min() * 0.9, regimes["p90_busd"].max() * 1.5)
    ax.set_ylim(-0.6, len(regimes) - 0.4)
    ax.set_title("FY2027 total revenue ($B): sensitivity to the regime of the historical year path")
    fig.text(0.01, 0.005, NOTE + "\nSimulated: block bootstrap of past quarterly changes; see scripts/mc_fy2027.py.",
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    fig.savefig(FIG / "fig12_fy2027.png")


def main():
    pd.set_option("display.width", 200)
    q = history()
    obs = load_obs()
    p = fit(obs["rho"].values, obs["window"].values)
    rng0 = np.random.default_rng(21)
    uxf, u_avg, ff_avg, _, _ = usdc_x_ff_q4()
    r_fred = pd.read_parquet(ROOT / "data" / "rates_fx_daily.parquet").dropna(subset=["fed_funds_effective"])
    share, share_step = share_draws(q, rng0)
    vol, rate = np.load(DER / "q4_2026_exch_volume_draws.npy"), np.load(DER / "q4_2026_rate_draws.npy")
    perm = rng0.permutation(len(vol))
    start = dict(vol=vol[perm], rate=rate[perm], p=p, usdc=u_avg, ff=float(r_fred["fed_funds_effective"].iloc[-1]),
                 share=share, share_step=share_step)
    tb = float(r_fred["tbill_3m"].dropna().iloc[-1])
    # Q4'26 total draws for the chart (same construction as q4_total.py)
    if (DER / "q4_2026_txn_draws.npy").exists() and (DER / "q4_2026_ss_draws.npy").exists():
        from q4_total import other_draws
        t, s = np.load(DER / "q4_2026_txn_draws.npy"), np.load(DER / "q4_2026_ss_draws.npy")
        m = min(len(t), len(s))
        np.save(DER / "q4_2026_total_draws.npy", t[:m] + s[:m] + other_draws(q, m, rng0)[0])

    _, _, med = volume_blocks(q)
    regime_now = "high" if q["rv_end"].iloc[-1] > med else "low"
    print(f"fed funds start {start['ff']:.2f}% (3-month bill {tb:.2f}%); USDC Q4'26 avg ${u_avg / 1e9:.1f}B; "
          f"BTC 30d vol at last date {q['rv_end'].iloc[-1]:.2f} vs median {med:.2f} -> regime {regime_now}")
    for reg in ["high", "low", None]:
        b, cb, _ = volume_blocks(q, reg)
        print(f"  volume year paths, regime {reg}: n={len(b)}, median cumulative log change {np.median(b.sum(axis=1)):+.2f}")

    rows, L = [], set()
    deterministic = simulate(set(), q, start, np.random.default_rng(1), regime_now)
    for key, lab in [("none", "all inputs at Q4'26 medians, flat")] + LAYERS:
        if key != "none":
            L = L | {key}
        res = simulate(L, q, start, np.random.default_rng(1), regime_now)
        fy = res["total"].sum(axis=1) / 1e9
        lo, mid, hi = pct(fy)
        rows.append(dict(layer=key, layer_label=lab, p10_busd=lo, p50_busd=mid, p90_busd=hi, width_busd=hi - lo))
    layers = pd.DataFrame(rows)
    layers["d_p50_busd"] = layers["p50_busd"].diff()
    layers["d_width_busd"] = layers["width_busd"].diff()
    layers.round(4).to_csv(ROOT / "data" / "fy2027_layers.csv", index=False)
    full = res

    out = []
    for name, arr in [("transaction", full["txn"]), ("stablecoin", full["stable"]), ("subscription_services", full["ss"]),
                      ("other_revenue", full["other"]), ("total", full["total"])]:
        for k, qq in enumerate(QUARTERS):
            lo, mid, hi = pct(arr[:, k]) / 1e6
            out.append(dict(line=name, period=qq, p10_musd=lo, p50_musd=mid, p90_musd=hi))
        lo, mid, hi = pct(arr.sum(axis=1)) / 1e6
        out.append(dict(line=name, period="FY2027", p10_musd=lo, p50_musd=mid, p90_musd=hi))
    out = pd.DataFrame(out)
    out.round(1).to_csv(ROOT / "data" / "fy2027_mc.csv", index=False)

    reg_rows = []
    allL = {k for k, _ in LAYERS}
    for scen, reg, btc, vs in [(f"headline (vol regime {regime_now})", regime_now, None, None),
                               ("vol regime low", "low" if regime_now == "high" else "high", None, None),
                               ("BTC bear year (< -30%)", None, "bear", None), ("BTC flat year", None, "flat", None),
                               ("BTC bull year (> +30%)", None, "bull", None),
                               ("volume history from 2019Q3", regime_now, None, "2019Q3")]:
        L2 = allL if reg is not None else allL - {"regime"}
        b, _, _ = volume_blocks(q, reg if reg is not None else None, btc, vs)
        if len(b) == 0:
            continue
        res = simulate(L2, q, start, np.random.default_rng(2), reg if reg is not None else regime_now, btc, vs)
        lo, mid, hi = pct(res["total"].sum(axis=1) / 1e9)
        reg_rows.append(dict(scenario=scen, n_paths=len(b), p10_busd=lo, p50_busd=mid, p90_busd=hi,
                             txn_p50_busd=np.median(res["txn"].sum(axis=1)) / 1e9))
    regimes = pd.DataFrame(reg_rows)
    regimes.round(4).to_csv(ROOT / "data" / "fy2027_btc_regimes.csv", index=False)
    figure(q, full, layers, regimes)

    print("\nFY2027 and quarters ($M):")
    print(out.round(0).to_string(index=False))
    print("\nLayers (cumulative, $B):")
    print(layers[["layer_label", "p10_busd", "p50_busd", "p90_busd", "d_p50_busd", "d_width_busd"]].round(2).to_string(index=False))
    print("\nBTC regime sensitivity ($B):")
    print(regimes.round(2).to_string(index=False))
    fy25 = q[q["quarter"].str.startswith("2025")]["total_revenue"].sum() / 1e9
    print(f"\nreference: FY2025 total revenue ${fy25:.2f}B; Q1-Q3'26 ${q[q['quarter'].str.startswith('2026')]['total_revenue'].sum() / 1e9:.2f}B")


if __name__ == "__main__":
    main()
