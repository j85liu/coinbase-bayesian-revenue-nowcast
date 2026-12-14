"""Q4'26 spot trading volume KPIs: consumer, total (consumer + institutional) and institutional = total - consumer.

Targets, as reported in the earnings decks from Q3'25 (Crypto Spot Trading Volume). Earlier quarters only have the
legacy trading volume (spot plus stablecoin trading, rounded to $1B), converted to spot as legacy / f. Each KPI has its
own splice factor f = legacy/spot from the three overlap quarters (Q3'25-Q1'26), treated as a parameter with
uncertainty: log f ~ N(mean log ratio, s.d. / sqrt(3)), drawn and propagated through the filter.

Model (logs), separately for consumer and total: y_t = log(spot volume_t / Coinbase Exchange volume_t)
  y_t = mu_t + beta' x_t + eps_t,  eps_t ~ N(0, h)        quarter-specific deviation (includes legacy rounding)
  mu_t = mu_{t-1} + eta_t,         eta_t ~ N(0, q)        local level, same structure as the rate model
Parameters by maximum likelihood (weak priors on the noise sizes); parameter uncertainty by Laplace draws. Candidate
covariates, tested point-in-time (expanding window from 2023Q1, log error of the quarter's share given the quarter's
realized x); one is kept only if it lowers the out-of-sample RMSE:
  dV   log change in exchange volume vs the previous quarter (volume surprise vs a random walk)
  rv   log of BTC 30-day realized volatility, quarter average (volatility regime)

Joint draws: both shares multiply the same Q4 exchange-volume draws as the revenue nowcast. The consumer and total share
errors are linked by a Gaussian copula whose correlation is that of the two models' point-in-time one-quarter-ahead
errors (quarters public by the as-of date, 2022Q1 on). Institutional spot = total - consumer, draw by draw.

Daily backtest on 2023Q1-2026Q3 like Step 7 (engine volume draws, only information public at each date), against last
quarter's share and the trailing-4-quarter share. Consistency checks: implied consumer and institutional take rates on
spot volume (segment transaction revenue / segment spot volume) vs their history.

Writes data/spot_volume_q4_2026.csv, data/spot_volume_model_test.csv, data/spot_volume_backtest.csv,
data/spot_volume_backtest_summary.csv, reports/figures/fig14_spot_volume.png.
"""
import zlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

from eda_step2 import BLUE, FIG, GRAY, INK, INK2, NOTE, ORANGE
from kalman_rate import hessian, kfilter, load_obs

ROOT = Path(__file__).resolve().parents[1]
DER = ROOT / "data" / "derived"
N_PARAM = 200
FIRST = "2021Q1"
SPECS = {"consumer": dict(spot="consumer_spot_volume", legacy="consumer_trading_volume", label="Consumer spot"),
         "total": dict(spot="spot_trading_volume", legacy="total_trading_volume", label="Total spot")}
COV_SPECS = {"none": [], "dV": ["dV"], "rv": ["rv"], "dV+rv": ["dV", "rv"]}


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


def splice_factor(q, spec):
    o = q.dropna(subset=[spec["legacy"], spec["spot"]])
    r = o[spec["legacy"]] / o[spec["spot"]]
    lr = np.log(r)
    return dict(n=len(lr), ratios=r.round(4).tolist(), mean_log=lr.mean(), sd_log=lr.std(ddof=1),
                se_log=lr.std(ddof=1) / np.sqrt(len(lr)))


def target(q, spec, f):
    """Spot volume: reported spot where available, else legacy / f."""
    return q[spec["spot"]].fillna(q[spec["legacy"]] / f)


def y_series(q, spec, f):
    return np.log(target(q, spec, f) / q["exch_volume_usd"]).values


def design(q, covs):
    return q[covs].fillna(0.0).values if covs else np.zeros((len(q), 0))


# ---------------- model ----------------
def filt(y, X, beta, keep, sq, sh):
    adj = np.where(keep, y, np.nan) - (X @ beta if X.shape[1] else 0.0)
    st, ll = kfilter(adj, np.full(len(y), np.nan), sq ** 2, sh ** 2, 1.0, 0.0)
    return st, ll


def fit(y, X, keep):
    """MAP of (log sd_q, log sd_h, beta...) for the local level + noise with covariates X (n x k)."""
    k = X.shape[1]

    def nll(th):
        _, ll = filt(y, X, th[2:], keep, np.exp(th[0]), np.exp(th[1]))
        # weak priors keep the noise sizes off zero/infinity with few observations
        return -(ll + norm.logpdf(th[0], np.log(0.1), 1.5) + norm.logpdf(th[1], np.log(0.05), 1.5))

    best = None
    for s in ([-2.3, -3.0], [-1.5, -2.0], [-3.0, -1.5]):
        r = minimize(nll, np.array(s + [0.0] * k), method="Nelder-Mead",
                     options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-8})
        if best is None or r.fun < best.fun:
            best = r
    return dict(theta=best.x, cov=np.linalg.inv(hessian(nll, best.x)), k=k)


class ShareModel:
    """Point-in-time draws of log(spot volume / exchange volume) with splice-factor and parameter uncertainty."""

    def __init__(self, q, spec, covs, sf, rng_seed=0):
        self.q, self.spec, self.covs, self.sf = q, spec, covs, sf
        rng = np.random.default_rng(rng_seed)
        self.f_draws = np.exp(rng.normal(sf["mean_log"], sf["se_log"], N_PARAM))
        self.f_hat = np.exp(sf["mean_log"])
        self.cache = {}

    def _prepare(self, t, keep):
        y_hat = y_series(self.q, self.spec, self.f_hat)
        X = design(self.q, self.covs)
        p = fit(y_hat, X, keep)
        r2 = np.random.default_rng(zlib.crc32(repr((t, keep.tobytes())).encode()))
        th = r2.multivariate_normal(p["theta"], p["cov"], size=N_PARAM)
        m, v = np.empty(N_PARAM), np.empty(N_PARAM)
        for i in range(N_PARAM):
            st, _ = filt(y_hat, X, th[i, 2:], keep, np.exp(th[i, 0]), np.exp(th[i, 1]))
            m[i], v[i] = st.loc[t, "prior_mean"], st.loc[t, "prior_var"]
        # splice factor: shifts every kept legacy-only quarter by -(log f - log f_hat); propagate by re-filtering
        legacy = self.q[self.spec["spot"]].isna().values & keep
        shift = np.log(self.f_draws) - np.log(self.f_hat)
        sq, sh = np.exp(p["theta"][:2])
        m_f = np.array([filt(y_hat - s * legacy, X, th[i, 2:], keep, sq, sh)[0].loc[t, "prior_mean"]
                        for i, s in enumerate(shift)])
        m_f0 = np.array([filt(y_hat, X, th[i, 2:], keep, sq, sh)[0].loc[t, "prior_mean"] for i in range(N_PARAM)])
        return m + (m_f - m_f0), v, th[:, 2:], p

    def draws(self, t, keep, x_t, rng, n, z=None):
        """log share draws for quarter t (n,), given covariate draws x_t (n x k) or None, and optional standard-normal
        scores z (for the copula). Returns (draws, z)."""
        key = (t, keep.tobytes())
        if key not in self.cache:
            self.cache[key] = self._prepare(t, keep)
        m, v, b, p = self.cache[key]
        i = rng.integers(0, N_PARAM, n)
        if z is None:
            z = rng.standard_normal(n)
        out = m[i] + np.sqrt(v[i]) * z
        if p["k"] and x_t is not None:
            out = out + np.sum(b[i] * x_t, axis=1)
        return out, z


# ---------------- tests ----------------
def quarterly_oos(q, spec, sf, start="2022Q1"):
    """Point-in-time (expanding) one-quarter-ahead log error of the share, with realized covariates."""
    f_hat = np.exp(sf["mean_log"])
    y = y_series(q, spec, f_hat)
    tgt = target(q, spec, f_hat)
    rows = []
    for t in q.index[(q["quarter"] >= start) & ~np.isnan(y)]:
        keep = np.arange(len(q)) < t
        r = dict(quarter=q.loc[t, "quarter"], actual=y[t], last=y[t - 1],
                 trail4=np.log(tgt.iloc[t - 4:t].sum() / q["exch_volume_usd"].iloc[t - 4:t].sum()))
        for name, cols in COV_SPECS.items():
            X = design(q, cols)
            p = fit(y, X, keep)
            st, _ = filt(y, X, p["theta"][2:], keep, *np.exp(p["theta"][:2]))
            r[name] = st.loc[t, "prior_mean"] + (X[t] @ p["theta"][2:] if p["k"] else 0.0)
        rows.append(r)
    return pd.DataFrame(rows)


def oos_table(det, start="2023Q1"):
    d = det[det["quarter"] >= start]
    out = []
    for m in ["last", "trail4"] + list(COV_SPECS):
        e = d["actual"] - d[m]
        out.append(dict(method=m, n=len(e), mean_log_err=e.mean(), rmse_log=np.sqrt((e ** 2).mean()),
                        mae_log=e.abs().mean()))
    return pd.DataFrame(out)


def choose_covs(test):
    base = test.set_index("method")["rmse_log"]
    best = min(["dV", "rv", "dV+rv"], key=lambda m: base[m])
    return (COV_SPECS[best] if base[best] < base["none"] else []), best, base


def copula_rho(errs, q, d=None):
    """Correlation of the consumer and total models' point-in-time errors, quarters public by d (all if None)."""
    e = errs
    if d is not None:
        pub = q.set_index("quarter")["results_public"]
        e = e[e["quarter"].map(pub) <= d]
    if len(e) < 4:
        return 0.0
    return float(np.clip(np.corrcoef(e["consumer"], e["total"])[0, 1], -0.9, 0.9))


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


def simple_ratios(q, tgt, t, keep):
    idx = np.where(keep & tgt.notna().values)[0]
    i4 = idx[-4:]
    return (tgt.iloc[idx[-1]] / q["exch_volume_usd"].iloc[idx[-1]],
            tgt.iloc[i4].sum() / q["exch_volume_usd"].iloc[i4].sum())


def joint_draws(q, v, models, t, keep, vol, d, rho, rng_c, rng_s):
    """Consumer draws (rng_c, unchanged from the single-KPI version) and copula-linked total draws (rng_s)."""
    mc, mt = models["consumer"], models["total"]
    lc, zc = mc.draws(t, keep, covariate_draws(q, mc.covs, t, vol, d, v), rng_c, len(vol))
    zt = rho * zc + np.sqrt(1 - rho ** 2) * rng_s.standard_normal(len(vol))
    lt, _ = mt.draws(t, keep, covariate_draws(q, mt.covs, t, vol, d, v), rng_s, len(vol), z=zt)
    cons, tot = np.exp(lc) * vol, np.exp(lt) * vol
    return dict(consumer=cons, total=tot, institutional=tot - cons)


def backtest(q, v, models, errs, quarters, n=2000):
    from nowcast_engine import Engine, quarter_bounds
    e = Engine()
    tg = {k: target(q, m.spec, m.f_hat) for k, m in models.items()}
    tg["institutional"] = tg["total"] - tg["consumer"]
    rows = []
    for Q in quarters:
        t = int(np.where(q["quarter"] == Q)[0][0])
        qs, qe = quarter_bounds(Q)
        for d in pd.date_range(qs, qe):
            seed = zlib.crc32(f"cv{Q}{d.date()}".encode())
            _, dr = e.nowcast(Q, d, n=n, seed=seed)
            vol = dr["vol"]
            keep = (q["results_public"] <= d).values & (np.arange(len(q)) < t)
            rho = copula_rho(errs, q, d)
            jd = joint_draws(q, v, models, t, keep, vol, d, rho, np.random.default_rng(seed),
                             np.random.default_rng(seed + 1))
            for kpi, s_k in jd.items():
                actual = tg[kpi].iloc[t]
                last, tr4 = simple_ratios(q, tg[kpi], t, keep)
                for name, s in [("model", s_k), ("last", last * vol), ("trail4", tr4 * vol)]:
                    p50 = np.median(s)
                    rows.append(dict(kpi=kpi, method=name, quarter=Q, as_of=d.date(), days_left=(qe - d).days,
                                     actual=actual, p50=p50, pit=float((s < actual).mean()),
                                     err=np.log(actual / p50) if p50 > 0 else np.nan, rho=rho))
        print(f"  {Q} done", flush=True)
    return pd.DataFrame(rows)


def summarize_backtest(b):
    subsets = [("all as-of dates", lambda g: g), ("61-91 days left", lambda g: g[g["days_left"] > 60]),
               ("31-60 days left", lambda g: g[(g["days_left"] > 30) & (g["days_left"] <= 60)]),
               ("1-30 days left", lambda g: g[(g["days_left"] > 0) & (g["days_left"] <= 30)]),
               ("19 days left (as now)", lambda g: g[g["days_left"] == 19]),
               ("quarter over", lambda g: g[g["days_left"] == 0])]
    out = []
    for kpi in ["consumer", "total", "institutional"]:
        for lab, sel in subsets:
            for m in ["model", "last", "trail4"]:
                g = sel(b[(b["kpi"] == kpi) & (b["method"] == m)])
                u = g["pit"]
                out.append(dict(kpi=kpi, subset=lab, method=m, n=len(g), mean_err=g["err"].mean(),
                                median_abs_err=g["err"].abs().median(), rmse=np.sqrt((g["err"] ** 2).mean()),
                                in_50=((u > 0.25) & (u < 0.75)).mean(), in_80=((u > 0.1) & (u < 0.9)).mean()))
    return pd.DataFrame(out)


def take_rate(q, rev_col, vol_hist, vol_draws, txn, rng):
    """Segment share of transaction revenue (random walk in logs from Q3'26) x txn draws / volume draws, in bps."""
    s = np.log(q[rev_col] / q["transaction_revenue"]).dropna().values
    share = np.exp(rng.normal(s[-1], np.std(np.diff(s)[-8:], ddof=1), len(txn)))
    hist = (q[rev_col] / vol_hist * 1e4).dropna()
    return share * txn / vol_draws * 1e4, hist


def figure(q, models, jd, b):
    fig, axs = plt.subplots(2, 2, figsize=(13, 7.6), gridspec_kw={"height_ratios": [1.2, 1]})
    h0 = q["quarter"] >= "2023Q1"
    h = q[h0].reset_index(drop=True)
    x = np.arange(len(h))
    lab = h["quarter"].str.replace("20", "'", n=1)
    for j, kpi in enumerate(["consumer", "total"]):
        m = models[kpi]
        ax = axs[0, j]
        tgt = target(q, m.spec, m.f_hat)[h0].values / 1e9
        spot = h[m.spec["spot"]].notna().values
        ax.bar(x[spot], tgt[spot], color=GRAY, width=0.7)
        ax.bar(x[~spot & ~np.isnan(tgt)], tgt[~spot & ~np.isnan(tgt)], color="white", edgecolor=GRAY,
               hatch="////", width=0.7)
        lo, mid, hi = np.percentile(jd[kpi], [10, 50, 90]) / 1e9
        t = len(h) - 1
        ax.bar(t, mid, color=BLUE, alpha=0.6, width=0.7)
        ax.errorbar([t], [mid], yerr=[[mid - lo], [hi - mid]], fmt="none", color=INK, capsize=3, lw=1.2)
        ax.annotate(f"Q4'26 P50 \\${mid:.0f}B\n(P10-P90 {lo:.0f}-{hi:.0f})", (t, hi), xytext=(-6, 4),
                    textcoords="offset points", ha="right", va="bottom", fontsize=7.5, color=INK)
        ax.set_xticks(x[::2], lab.iloc[::2], fontsize=7.5)
        ax.set_title(f"{m.spec['label']} trading volume, \\$B", fontsize=10)
        ax = axs[1, j]
        for meth, c, name in [("trail4", GRAY, "trailing 4Q share"), ("last", ORANGE, "last quarter's share"),
                              ("model", BLUE, "Kalman share")]:
            g = b[(b["kpi"] == kpi) & (b["method"] == meth)]
            e = g.groupby("days_left")["err"].apply(lambda s: s.abs().median()) * 100
            ax.plot(e.index, e.values, color=c, lw=2 if meth == "model" else 1.4, label=name)
        ax.invert_xaxis()
        ax.set_xlabel("days left in the quarter")
        ax.set_title(f"{m.spec['label']}: backtest median |log error| of P50, %", fontsize=10)
        if j == 0:
            ax.legend(fontsize=7.5, frameon=False)
    fig.text(0.01, 0.005, NOTE + "\nTop: reported spot volume (solid), legacy volume ÷ splice factor (hatched), "
             "Q4'26 nowcast (blue, P10-P90). Bottom: backtest 2023Q1-2026Q3.", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG / "fig14_spot_volume.png")


def pct_row(kpi, metric, s, q3=None, **extra):
    p = np.percentile(s, [10, 25, 50, 75, 90])
    r = dict(kpi=kpi, metric=metric, p10=p[0], p25=p[1], p50=p[2], p75=p[3], p90=p[4], q3_2026=q3)
    if q3 is not None and metric.endswith("_usd"):
        r.update(qoq_p10=p[0] / q3 - 1, qoq_p50=p[2] / q3 - 1, qoq_p90=p[4] / q3 - 1)
    r.update(extra)
    return r


def main():
    pd.set_option("display.width", 220)
    q, v = load()
    models, tests, errs = {}, [], None
    for kpi, spec in SPECS.items():
        sf = splice_factor(q, spec)
        print(f"{kpi}: splice factor legacy/spot, overlap ratios {sf['ratios']}, f = {np.exp(sf['mean_log']):.4f}, "
              f"s.e. {sf['se_log']:.4f} (log)")
        det = quarterly_oos(q, spec, sf)
        test = oos_table(det)
        covs, best, base = choose_covs(test)
        print(f"  covariates kept: {covs or 'none'} (best candidate {best}: RMSE {base[best]:.4f} vs none "
              f"{base['none']:.4f})")
        tests.append(test.assign(kpi=kpi, kept=lambda d, c="+".join(covs) or "none": d["method"] == c))
        models[kpi] = ShareModel(q, spec, covs, sf)
        name = "+".join(covs) or "none"
        e = det[["quarter"]].assign(**{kpi: det["actual"] - det[name]})
        errs = e if errs is None else errs.merge(e, on="quarter")
    test = pd.concat(tests)[["kpi", "method", "n", "mean_log_err", "rmse_log", "mae_log", "kept"]]
    test.round(4).to_csv(ROOT / "data" / "spot_volume_model_test.csv", index=False)
    print("\nQuarterly out-of-sample log error of the share of exchange volume, 2023Q1+:")
    print(test.round(4).to_string(index=False))

    t4 = int(np.where(q["quarter"] == "2026Q4")[0][0])
    vol = np.load(DER / "q4_2026_exch_volume_draws.npy")
    txn = np.load(DER / "q4_2026_txn_draws.npy")
    last_date = v["date"].max()
    keep = (q["results_public"] <= last_date).values & (np.arange(len(q)) < t4)
    rho = copula_rho(errs, q)
    print(f"\ncopula correlation of consumer and total share errors: {rho:.3f} ({len(errs)} quarters)")
    rng_c, rng_s = np.random.default_rng(31), np.random.default_rng(32)
    jd = joint_draws(q, v, models, t4, keep, vol, last_date, rho, rng_c, rng_s)

    tg = {k: target(q, m.spec, m.f_hat) for k, m in models.items()}
    tg["institutional"] = tg["total"] - tg["consumer"]
    q3 = {k: tg[k].iloc[t4 - 1] for k in tg}
    rows = [pct_row(k, "spot_volume_usd", jd[k], q3[k]) for k in ["consumer", "institutional", "total"]]
    rows.append(pct_row("institutional", "share_of_total_spot", jd["institutional"] / jd["total"],
                        q3["institutional"] / q3["total"], p_negative=float((jd["institutional"] <= 0).mean())))
    for k in ["consumer", "total"]:
        rows.append(pct_row(k, "share_of_exchange_volume", jd[k] / vol, q3[k] / q.loc[t4 - 1, "exch_volume_usd"]))
    flags = {}
    for k, col, rng in [("consumer", "txn_consumer", rng_c), ("institutional", "txn_institutional",
                                                               np.random.default_rng(33))]:
        tr, hist = take_rate(q, col, tg[k], jd[k], txn, rng)
        p50 = np.median(tr)
        flags[k] = "inside" if hist.min() <= p50 <= hist.max() else "OUTSIDE"
        rows.append(pct_row(k, "implied_take_rate_spot_bps", tr, hist.iloc[-1], hist_min=hist.min(),
                            hist_max=hist.max(), flag=flags[k]))
        print(f"implied {k} take rate history (spot basis, 2021Q1-2026Q3): {hist.min():.1f}-{hist.max():.1f} bps; "
              f"last four {hist.iloc[-4:].round(1).tolist()}")
    for k, m in models.items():
        sf = m.sf
        rows.append(dict(kpi=k, metric="splice_factor_legacy_over_spot",
                         p10=np.exp(sf["mean_log"] - 1.2816 * sf["se_log"]), p50=np.exp(sf["mean_log"]),
                         p90=np.exp(sf["mean_log"] + 1.2816 * sf["se_log"])))
    rows.append(dict(kpi="joint", metric="copula_rho_consumer_total", p50=rho))
    res = pd.DataFrame(rows)
    res.to_csv(ROOT / "data" / "spot_volume_q4_2026.csv", index=False)
    print("\nQ4'26:")
    print(res.round(4).to_string(index=False))

    quarters = [x for x in q["quarter"] if "2023Q1" <= x <= "2026Q3"]
    b = backtest(q, v, models, errs, quarters)
    b.round(5).to_csv(ROOT / "data" / "spot_volume_backtest.csv", index=False)
    s = summarize_backtest(b)
    s.round(4).to_csv(ROOT / "data" / "spot_volume_backtest_summary.csv", index=False)
    print("\nDaily backtest (log errors):")
    print(s.round(3).to_string(index=False))
    figure(q, models, jd, b)


if __name__ == "__main__":
    main()
