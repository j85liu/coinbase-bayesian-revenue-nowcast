"""Q4'26 consumer spot trading volume (Coinbase's reported KPI, e.g. $23.4B in Q3'26).

Target: consumer crypto spot trading volume as reported in the earnings decks from Q3'25. Earlier quarters only have
the legacy consumer trading volume (spot plus stablecoin trading, rounded to $1B), converted to spot as legacy / f.
f = legacy/spot from the three overlap quarters (Q3'25-Q1'26). It is a parameter with uncertainty:
log f ~ N(mean log ratio, s.d. / sqrt(3)), drawn and propagated through the filter.

Model (logs): y_t = log(consumer spot volume_t / Coinbase Exchange volume_t)
  y_t = mu_t + beta' x_t + eps_t,  eps_t ~ N(0, h)        quarter-specific deviation (includes legacy rounding)
  mu_t = mu_{t-1} + eta_t,         eta_t ~ N(0, q)        local level, same structure as the rate model
Parameters by maximum likelihood; parameter uncertainty by Laplace draws. Candidate covariates x_t, tested
point-in-time (expanding window from 2023Q1, log error of the quarter's ratio given the quarter's realized x):
  dV   log change in exchange volume vs the previous quarter (volume surprise vs a random walk)
  rv   log of BTC 30-day realized volatility, quarter average (volatility regime)
A covariate is kept only if it lowers the out-of-sample RMSE.

Q4'26 nowcast: c draws x the Step 4 Q4 exchange-volume draws (the same draws as the revenue nowcast), with x from each
volume draw. Daily backtest on 2023Q1-2026Q3 like Step 7 (engine volume draws, information public at each date),
against last quarter's ratio and the trailing-4-quarter ratio. Consistency check: implied consumer take rate on spot
volume = consumer share of transaction revenue x transaction revenue / consumer spot volume, vs its history.

Writes data/consumer_volume_q4_2026.csv, data/consumer_volume_model_test.csv, data/consumer_volume_backtest.csv,
data/consumer_volume_backtest_summary.csv, reports/figures/fig14_consumer_volume.png.
"""
import zlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

from eda_step2 import AQUA, BLUE, FIG, GRAY, INK, INK2, NOTE, ORANGE
from kalman_rate import hessian, kfilter, load_obs

ROOT = Path(__file__).resolve().parents[1]
DER = ROOT / "data" / "derived"
N = 20000
N_PARAM = 200
FIRST = "2021Q1"


# ---------------- data ----------------
def load():
    q = pd.read_csv(ROOT / "data" / "quarterly_mapping.csv")
    q = q[q["quarter"] >= FIRST].reset_index(drop=True)
    pub = load_obs().set_index("quarter")["results_public"]
    q["results_public"] = q["quarter"].map(pub)
    v = pd.read_parquet(ROOT / "data" / "coinbase_exchange_daily_volume.parquet")
    v["date"] = pd.to_datetime(v["date"])
    v["quarter"] = v["date"].dt.to_period("Q").astype(str)
    q["rv"] = np.log(q["quarter"].map(v.groupby("quarter")["btc_realized_vol_30d"].mean()))
    q["dV"] = np.log(q["exch_volume_usd"]).diff()
    return q, v


def splice_factor(q):
    o = q.dropna(subset=["consumer_trading_volume", "consumer_spot_volume"])
    lr = np.log(o["consumer_trading_volume"] / o["consumer_spot_volume"])
    return dict(n=len(lr), ratios=(o["consumer_trading_volume"] / o["consumer_spot_volume"]).round(4).tolist(),
                mean_log=lr.mean(), sd_log=lr.std(ddof=1), se_log=lr.std(ddof=1) / np.sqrt(len(lr)))


def target(q, f):
    """Consumer spot volume: reported spot where available, else legacy / f."""
    return q["consumer_spot_volume"].fillna(q["consumer_trading_volume"] / f)


def y_series(q, f):
    return np.log(target(q, f) / q["exch_volume_usd"]).values


# ---------------- model ----------------
def fit(y, X, keep):
    """MLE of (log sd_q, log sd_h, beta...) for the local level + noise with covariates X (n x k)."""
    k = X.shape[1]
    yk = np.where(keep, y, np.nan)

    def nll(th):
        q_, h_ = np.exp(th[0]) ** 2, np.exp(th[1]) ** 2
        adj = yk - X @ th[2:] if k else yk
        _, ll = kfilter(np.nan_to_num(adj, nan=np.nan), np.full(len(y), np.nan), q_, h_, 1.0, 0.0)
        # weak prior keeps the variances off zero/infinity with few observations
        return -(ll + norm.logpdf(th[0], np.log(0.1), 1.5) + norm.logpdf(th[1], np.log(0.05), 1.5))

    best = None
    for s in ([-2.3, -3.0], [-1.5, -2.0], [-3.0, -1.5]):
        r = minimize(nll, np.array(s + [0.0] * k), method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-8})
        if best is None or r.fun < best.fun:
            best = r
    cov = np.linalg.inv(hessian(nll, best.x))
    return dict(theta=best.x, cov=cov, k=k)


def predictive(y, X, t, keep, p, rng, n_draw=N_PARAM):
    """Per parameter draw: mean and variance of y_t - beta'x_t given kept observations, and beta (n_draw x k)."""
    th = rng.multivariate_normal(p["theta"], p["cov"], size=n_draw)
    yk = np.where(keep, y, np.nan)
    means, vars_ = np.empty(n_draw), np.empty(n_draw)
    for i in range(n_draw):
        adj = yk - X @ th[i, 2:] if p["k"] else yk
        st, _ = kfilter(adj, np.full(len(y), np.nan), np.exp(th[i, 0]) ** 2, np.exp(th[i, 1]) ** 2, 1.0, 0.0)
        means[i], vars_[i] = st.loc[t, "prior_mean"], st.loc[t, "prior_var"]
    return means, vars_, th[:, 2:]


class ConsumerModel:
    """Point-in-time consumer-ratio draws with splice-factor and parameter uncertainty."""

    def __init__(self, q, covs, sf, rng_seed=0):
        self.q, self.covs, self.sf = q, covs, sf
        rng = np.random.default_rng(rng_seed)
        self.f_draws = np.exp(rng.normal(sf["mean_log"], sf["se_log"], N_PARAM))
        self.f_hat = np.exp(sf["mean_log"])
        self.cache = {}

    def X(self):
        return self.q[self.covs].fillna(0.0).values if self.covs else np.zeros((len(self.q), 0))

    def draws(self, t, keep, x_t, rng, n):
        """log c draws for quarter t (n,), given covariate draws x_t (n x k) or None."""
        key = (t, keep.tobytes())
        if key not in self.cache:
            y_hat = y_series(self.q, self.f_hat)
            X = self.X()
            p = fit(y_hat, X, keep)
            r2 = np.random.default_rng(zlib.crc32(repr(key).encode()))
            m, v, b = predictive(y_hat, X, t, keep, p, r2)
            # splice factor: shifts every kept legacy-only quarter by -(log f - log f_hat); propagate by re-filtering
            legacy = self.q["consumer_spot_volume"].isna().values & keep
            shift = np.log(self.f_draws) - np.log(self.f_hat)
            m_f = np.empty(N_PARAM)
            for i in range(N_PARAM):
                yi = y_hat - shift[i] * legacy
                adj = np.where(keep, yi, np.nan) - (X @ b[i] if p["k"] else 0.0)
                st, _ = kfilter(adj, np.full(len(yi), np.nan), np.exp(p["theta"][0]) ** 2, np.exp(p["theta"][1]) ** 2, 1.0, 0.0)
                m_f[i] = st.loc[t, "prior_mean"]
            st0, _ = kfilter(np.where(keep, y_hat, np.nan) - (X @ p["theta"][2:] if p["k"] else 0.0),
                             np.full(len(y_hat), np.nan), np.exp(p["theta"][0]) ** 2, np.exp(p["theta"][1]) ** 2, 1.0, 0.0)
            m = m + (m_f - st0.loc[t, "prior_mean"])  # add the splice-factor effect to the parameter-draw means
            self.cache[key] = (m, v, b, p)
        m, v, b, p = self.cache[key]
        i = rng.integers(0, N_PARAM, n)
        out = rng.normal(m[i], np.sqrt(v[i]))
        if p["k"] and x_t is not None:
            out = out + np.sum(b[i] * x_t, axis=1)
        return out


# ---------------- tests ----------------
def quarterly_oos(q, sf, start="2023Q1"):
    """Point-in-time (expanding) one-quarter-ahead log error of the ratio, with realized covariates."""
    f_hat = np.exp(sf["mean_log"])
    y = y_series(q, f_hat)
    rows = []
    specs = {"none": [], "dV": ["dV"], "rv": ["rv"], "dV+rv": ["dV", "rv"]}
    for t in q.index[(q["quarter"] >= start) & ~np.isnan(y)]:
        keep = np.arange(len(q)) < t
        r = dict(quarter=q.loc[t, "quarter"], actual=y[t], last=y[t - 1],
                 trail4=np.log(target(q, f_hat).iloc[t - 4:t].sum() / q["exch_volume_usd"].iloc[t - 4:t].sum()))
        for name, cols in specs.items():
            X = q[cols].fillna(0.0).values if cols else np.zeros((len(q), 0))
            p = fit(y, X, keep)
            adj = np.where(keep, y, np.nan) - (X @ p["theta"][2:] if p["k"] else 0.0)
            st, _ = kfilter(adj, np.full(len(y), np.nan), np.exp(p["theta"][0]) ** 2, np.exp(p["theta"][1]) ** 2, 1.0, 0.0)
            r[name] = st.loc[t, "prior_mean"] + (X[t] @ p["theta"][2:] if p["k"] else 0.0)
            r[f"{name}_sd"] = np.sqrt(st.loc[t, "prior_var"])
            if name != "none":
                r[f"{name}_beta"] = list(np.round(p["theta"][2:], 3))
        rows.append(r)
    d = pd.DataFrame(rows)
    out = []
    for m in ["last", "trail4"] + list(specs):
        e = d["actual"] - d[m]
        out.append(dict(method=m, n=len(e), mean_log_err=e.mean(), rmse_log=np.sqrt((e ** 2).mean()), mae_log=e.abs().mean()))
    return pd.DataFrame(out), d


# ---------------- nowcast and backtest ----------------
def covariate_draws(q, covs, t, vol, d, v):
    """Covariates for quarter t from exchange-volume draws (dV) and BTC volatility observed to d (rv)."""
    cols = []
    for c in covs:
        if c == "dV":
            cols.append(np.log(vol / q.loc[t - 1, "exch_volume_usd"]))
        elif c == "rv":
            qs = pd.Period(q.loc[t, "quarter"], freq="Q").start_time
            rv = v[(v["date"] >= qs) & (v["date"] <= d)]["btc_realized_vol_30d"].mean()
            cols.append(np.full(len(vol), np.log(rv)))
    return np.column_stack(cols) if cols else None


def simple_ratios(q, t, keep, f_hat):
    tgt = target(q, f_hat)
    idx = np.where(keep & tgt.notna().values)[0]
    last = tgt.iloc[idx[-1]] / q["exch_volume_usd"].iloc[idx[-1]]
    i4 = idx[-4:]
    return last, tgt.iloc[i4].sum() / q["exch_volume_usd"].iloc[i4].sum()


def backtest(q, v, model, quarters, n=2000):
    from nowcast_engine import Engine, quarter_bounds
    e = Engine()
    rows = []
    for Q in quarters:
        t = int(np.where(q["quarter"] == Q)[0][0])
        qs, qe = quarter_bounds(Q)
        actual = target(q, model.f_hat).iloc[t]
        for d in pd.date_range(qs, qe):
            seed = zlib.crc32(f"cv{Q}{d.date()}".encode())
            rng = np.random.default_rng(seed)
            _, dr = e.nowcast(Q, d, n=n, seed=seed)
            vol = dr["vol"]
            keep = (q["results_public"] <= d).values & (np.arange(len(q)) < t)
            x = covariate_draws(q, model.covs, t, vol, d, v)
            cv = np.exp(model.draws(t, keep, x, rng, n)) * vol
            last, tr4 = simple_ratios(q, t, keep, model.f_hat)
            r = dict(quarter=Q, as_of=d.date(), days_left=(qe - d).days, actual=actual)
            for name, s in [("kalman", cv), ("last", last * vol), ("trail4", tr4 * vol)]:
                p10, p25, p50, p75, p90 = np.percentile(s, [10, 25, 50, 75, 90])
                r.update({f"{name}_p50": p50, f"{name}_pit": float((s < actual).mean()),
                          f"{name}_err": np.log(actual / p50)})
            rows.append(r)
        print(f"  {Q} done", flush=True)
    return pd.DataFrame(rows)


def summarize_backtest(b):
    out = []
    subsets = [("all as-of dates", b), ("61-91 days left", b[b["days_left"] > 60]), ("31-60 days left", b[(b["days_left"] > 30) & (b["days_left"] <= 60)]),
               ("1-30 days left", b[(b["days_left"] > 0) & (b["days_left"] <= 30)]), ("19 days left (as now)", b[b["days_left"] == 19]),
               ("quarter over", b[b["days_left"] == 0])]
    for lab, g in subsets:
        for m in ["kalman", "last", "trail4"]:
            u = g[f"{m}_pit"]
            out.append(dict(subset=lab, method=m, n=len(g), mean_err=g[f"{m}_err"].mean(), median_abs_err=g[f"{m}_err"].abs().median(),
                            rmse=np.sqrt((g[f"{m}_err"] ** 2).mean()), in_50=((u > 0.25) & (u < 0.75)).mean(),
                            in_80=((u > 0.1) & (u < 0.9)).mean()))
    return pd.DataFrame(out)


def figure(q, f_hat, cons, b):
    fig, axs = plt.subplots(2, 1, figsize=(9, 7.6), gridspec_kw={"height_ratios": [1.2, 1]})
    ax = axs[0]
    h = q[q["quarter"] >= "2023Q1"].reset_index(drop=True)
    tgt = target(h, f_hat) / 1e9
    x = np.arange(len(h))
    spot = h["consumer_spot_volume"].notna().values
    ax.bar(x[spot], tgt[spot], color=GRAY, width=0.7)
    ax.bar(x[~spot], tgt[~spot], color="white", edgecolor=GRAY, hatch="////", width=0.7)
    lo, mid, hi = np.percentile(cons, [10, 50, 90]) / 1e9
    t = len(h) - 1
    ax.bar(t, mid, color=BLUE, alpha=0.6, width=0.7)
    ax.errorbar([t], [mid], yerr=[[mid - lo], [hi - mid]], fmt="none", color=INK, capsize=3, lw=1.2)
    ax.annotate(f"Q4'26: P50 \\${mid:.1f}B\n(P10-P90 {lo:.1f}-{hi:.1f})", (t, hi), xytext=(-6, 4), textcoords="offset points",
                ha="right", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(x[::2], h["quarter"].str.replace("20", "'", n=1).iloc[::2], fontsize=7.5)
    ax.set_title("Consumer spot trading volume, \\$B: reported (solid), legacy ÷ splice factor (hatched), Q4'26 nowcast")
    ax = axs[1]
    g = b.groupby("days_left")
    for m, c, lab in [("trail4", GRAY, "trailing 4Q ratio"), ("last", ORANGE, "last quarter's ratio"), ("kalman", BLUE, "Kalman ratio")]:
        e = g[f"{m}_err"].apply(lambda s: s.abs().median()) * 100
        ax.plot(e.index, e.values, color=c, lw=2 if m == "kalman" else 1.4, label=lab)
    ax.invert_xaxis()
    ax.set_xlabel("days left in the quarter")
    ax.legend(fontsize=7.5, frameon=False)
    ax.set_title("Backtest, 2023Q1-2026Q3: median |log error| of P50 by days left (%)")
    fig.text(0.01, 0.005, NOTE + "\nConsumer spot volume as reported in Coinbase earnings decks; earlier quarters converted from the legacy metric.",
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / "fig14_consumer_volume.png")


def main():
    pd.set_option("display.width", 220)
    q, v = load()
    sf = splice_factor(q)
    print(f"splice factor legacy/spot: overlap ratios {sf['ratios']}, f = {np.exp(sf['mean_log']):.4f}, "
          f"s.e. {sf['se_log']:.4f} (log)")

    # 1. covariate test (quarterly, point-in-time)
    test, det = quarterly_oos(q, sf)
    test.round(4).to_csv(ROOT / "data" / "consumer_volume_model_test.csv", index=False)
    print("\nQuarterly out-of-sample log error of the consumer/exchange ratio, 2023Q1+:")
    print(test.round(4).to_string(index=False))
    base = test.set_index("method")["rmse_log"]
    best = min(["dV", "rv", "dV+rv"], key=lambda m: base[m])
    covs = {"none": [], "dV": ["dV"], "rv": ["rv"], "dV+rv": ["dV", "rv"]}[best] if base[best] < base["none"] else []
    print(f"covariates kept: {covs or 'none'} (best candidate {best}: RMSE {base[best]:.4f} vs none {base['none']:.4f})")

    model = ConsumerModel(q, covs, sf)
    t4 = int(np.where(q["quarter"] == "2026Q4")[0][0])
    vol = np.load(DER / "q4_2026_exch_volume_draws.npy")
    txn = np.load(DER / "q4_2026_txn_draws.npy")
    rng = np.random.default_rng(31)
    last_date = v["date"].max()
    keep = (q["results_public"] <= last_date).values & (np.arange(len(q)) < t4)
    x = covariate_draws(q, covs, t4, vol, last_date, v)
    c = np.exp(model.draws(t4, keep, x, rng, len(vol)))
    cons = c * vol
    q3 = q.loc[q["quarter"] == "2026Q3", "consumer_spot_volume"].iloc[0]

    # 5. implied consumer take rate on spot volume
    share_hist = np.log(q["txn_consumer"] / q["transaction_revenue"]).dropna().values
    share = np.exp(rng.normal(share_hist[-1], np.std(np.diff(share_hist)[-8:], ddof=1), len(vol)))
    take = share * txn / cons * 1e4
    hist_take = (q["txn_consumer"] / target(q, model.f_hat) * 1e4).dropna()
    lo_h, hi_h = hist_take.min(), hist_take.max()
    tp = np.percentile(take, [10, 50, 90])
    flag = "OUTSIDE" if not (lo_h <= tp[1] <= hi_h) else "inside"

    p = np.percentile(cons, [10, 25, 50, 75, 90])
    res = pd.DataFrame([
        dict(metric="consumer_spot_volume_usd", p10=p[0], p25=p[1], p50=p[2], p75=p[3], p90=p[4], q3_2026=q3,
             qoq_p50=p[2] / q3 - 1, qoq_p10=p[0] / q3 - 1, qoq_p90=p[4] / q3 - 1),
        dict(metric="consumer_over_exchange_ratio", p10=np.percentile(c, 10), p50=np.median(c), p90=np.percentile(c, 90),
             q3_2026=q3 / q.loc[t4 - 1, "exch_volume_usd"]),
        dict(metric="implied_consumer_take_rate_spot_bps", p10=tp[0], p50=tp[1], p90=tp[2],
             q3_2026=hist_take.iloc[-1], hist_min=lo_h, hist_max=hi_h, flag=flag),
        dict(metric="splice_factor_legacy_over_spot", p50=np.exp(sf["mean_log"]), p10=np.exp(sf["mean_log"] - 1.2816 * sf["se_log"]),
             p90=np.exp(sf["mean_log"] + 1.2816 * sf["se_log"])),
    ])
    res.to_csv(ROOT / "data" / "consumer_volume_q4_2026.csv", index=False)
    print("\nQ4'26:")
    print(res.round(4).to_string(index=False))
    print(f"implied consumer take rate history (spot basis, 2021Q1-2026Q3): {lo_h:.0f}-{hi_h:.0f} bps; "
          f"last four {hist_take.iloc[-4:].round(0).tolist()}")

    # 4. daily backtest
    quarters = [x for x in q["quarter"] if "2023Q1" <= x <= "2026Q3"]
    b = backtest(q, v, model, quarters)
    b.round(5).to_csv(ROOT / "data" / "consumer_volume_backtest.csv", index=False)
    s = summarize_backtest(b)
    s.round(4).to_csv(ROOT / "data" / "consumer_volume_backtest_summary.csv", index=False)
    print("\nDaily backtest (log errors):")
    print(s.round(3).to_string(index=False))
    figure(q, model.f_hat, cons, b)


if __name__ == "__main__":
    main()
