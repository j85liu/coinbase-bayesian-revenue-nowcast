"""Step 3: latent transaction-revenue rate on Coinbase Exchange volume.

Model (all in logs of basis points, so errors are proportional)
  rho_t = log(transaction revenue_t / exchange volume_t)       the quarter's realized rate
  rho_t = mu_t + eps_t,      eps_t ~ N(0, h)                    quarter-specific deviation
  mu_t  = mu_{t-1} + eta_t,  eta_t ~ N(0, q)                    local level (random walk)
  window_t = rho_t + b + e_t, e_t ~ N(0, s2)                    partial-quarter disclosure: disclosed revenue over
                                                                exchange volume in the same window
The quarterly observation is rho_t itself (no noise). The window observation arrives first inside the quarter, so the
posterior on rho_t after the window is the input to the daily nowcast. State x_t = (mu_t, eps_t).

Parameters (q, h, s2, b) are estimated by maximum likelihood with weak priors on the window terms (MAP), because
there are only 12 windows. Fitted jointly, h goes to zero (the quarter-to-quarter moves are all persistent), so h is
fixed at 0: the level is observed exactly each quarter and the windows are noisy, possibly biased, reads of it.
The bias b (windows running ~4% below the quarter) is significant in sample (likelihood ratio 5.5) but was dropped:
the point-in-time nowcast backtest (Step 7) showed it pushed late-quarter nowcasts high. Default: b = 0; the
with-bias fit and its out-of-sample record are still reported. Parameter uncertainty is carried by
drawing (q, s, b) from the Laplace approximation to their posterior; the rate posterior is the resulting mixture.

Out-of-sample comparison, 2023Q1 onward, parameters re-estimated each quarter on data available at the time:
  last      last quarter's rate
  trail4    trailing four quarters: sum of revenue / sum of exchange volume
  kf        Kalman one-step prediction (information at the start of the quarter)
  window    the partial-quarter window rate alone
  kf+window Kalman posterior after the window
Errors are log(actual rate / forecast) = log(actual revenue / forecast revenue at the actual volume).

Writes data/rate_state.csv, data/rate_backtest.csv, reports/figures/fig7_rate_state.png.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

from eda_step2 import BLUE, FIG, INK, INK2, NOTE, ORANGE, AQUA, GRAY

ROOT = Path(__file__).resolve().parents[1]
FIRST_Q = "2021Q1"
# Weak priors for the window terms: bias ~ N(0, 0.10^2); log s ~ N(log 0.08, 0.7^2)
PRIOR_B, PRIOR_LOG_S = (0.0, 0.10), (np.log(0.08), 0.7)


def load_obs():
    """Quarterly rates, window rates, and the date each became public."""
    q = pd.read_csv(ROOT / "data" / "quarterly_mapping.csv")
    q = q[q["quarter"] >= FIRST_Q].reset_index(drop=True)
    q["rho"] = np.log(q["transaction_revenue"] / q["exch_volume_usd"] * 1e4)
    w = pd.read_csv(ROOT / "data" / "partial_quarter_check.csv").set_index("quarter")
    q["window_bps"] = q["quarter"].map(w["window_bps"])
    q["window"] = np.log(q["window_bps"])
    dis = pd.read_csv(ROOT / "data" / "disclosures.csv")
    win = dis[dis["type"] == "partial_quarter_actual"].set_index("quarter_referenced")
    q["window_public"] = pd.to_datetime(q["quarter"].map(win["disclosure_date"]))
    # A quarter's results are published in the letter that discloses the next quarter's window; else period end + 40d
    nxt = (pd.PeriodIndex(q["quarter"], freq="Q") + 1).astype(str)
    q["results_public"] = pd.to_datetime(pd.Series(nxt).map(win["disclosure_date"]).values)
    fallback = pd.PeriodIndex(q["quarter"], freq="Q").end_time.normalize() + pd.Timedelta(days=40)
    q["results_public"] = q["results_public"].fillna(pd.Series(fallback))
    return q


def kfilter(rho, win, q, h, s2, b, keep=None):
    """Run the filter. rho/win: arrays with NaN where unobserved. keep: optional boolean masks (rho_ok, win_ok)
    to hide observations (for point-in-time runs). Returns per-quarter dict rows and the log-likelihood."""
    n = len(rho)
    rho_ok = ~np.isnan(rho) if keep is None else keep[0] & ~np.isnan(rho)
    win_ok = ~np.isnan(win) if keep is None else keep[1] & ~np.isnan(win)
    m, P = np.array([0.0, 0.0]), np.diag([1e4, 0.0])  # diffuse level
    Z = np.array([1.0, 1.0])
    ll, rows, started = 0.0, [], False
    for t in range(n):
        m = np.array([m[0], 0.0])
        P = np.array([[P[0, 0] + q, 0.0], [0.0, h]])
        row = {"prior_mean": Z @ m, "prior_var": Z @ P @ Z, "level_prior_mean": m[0], "level_prior_var": P[0, 0]}
        if win_ok[t]:
            v, F = win[t] - b - Z @ m, Z @ P @ Z + s2
            if started:
                ll += norm.logpdf(v, 0, np.sqrt(F))
            K = P @ Z / F
            m, P = m + K * v, P - np.outer(K, Z @ P)
        row.update(post_window_mean=Z @ m, post_window_var=max(Z @ P @ Z, 0.0))
        if rho_ok[t]:
            v, F = rho[t] - Z @ m, Z @ P @ Z + 1e-10
            if started:
                ll += norm.logpdf(v, 0, np.sqrt(F))
            started = True
            K = P @ Z / F
            m, P = m + K * v, P - np.outer(K, Z @ P)
        row.update(level_mean=m[0], level_var=P[0, 0])
        rows.append(row)
    return pd.DataFrame(rows), ll


def fit(rho, win, keep=None, use_bias=False):
    n_win = int(((~np.isnan(win)) & (keep[1] if keep is not None else True)).sum())

    def nll(th):
        q, s = np.exp(th[0]) ** 2, np.exp(th[1])
        b = th[2] if use_bias else 0.0
        _, ll = kfilter(rho, win, q, 0.0, s * s, b, keep)
        lp = norm.logpdf(th[1], *PRIOR_LOG_S) + (norm.logpdf(b, *PRIOR_B) if use_bias else 0.0)
        return -(ll + lp)

    k = 3 if use_bias else 2
    best = None
    for start in ([-2.0, -2.5, 0.0], [-2.5, -2.0, -0.05], [-1.5, -3.0, 0.02]):
        r = minimize(nll, start[:k], method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-7, "fatol": 1e-9})
        if best is None or r.fun < best.fun:
            best = r
    th = best.x
    cov = np.linalg.inv(hessian(nll, th))
    return dict(q=np.exp(th[0]) ** 2, h=0.0, s2=np.exp(th[1]) ** 2, b=th[2] if use_bias else 0.0, nll=best.fun,
                n_win=n_win, theta=th, cov=cov)


def hessian(f, x, eps=1e-3):
    n = len(x)
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            ei, ej = np.eye(n)[i] * eps, np.eye(n)[j] * eps
            H[i, j] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * eps * eps)
    w, V = np.linalg.eigh((H + H.T) / 2)
    return V @ np.diag(np.maximum(w, 1e-6)) @ V.T


def draw_params(p, n, rng):
    """Parameter draws from the Laplace approximation: rows of (q, s2, b)."""
    th = rng.multivariate_normal(p["theta"], p["cov"], size=n)
    b = th[:, 2] if th.shape[1] == 3 else np.zeros(n)
    return np.exp(th[:, 0]) ** 2, np.exp(th[:, 1]) ** 2, b


def rate_draws(q, p, t, keep, n=2000, seed=0, stage="post_window"):
    """Draws of the log rate for quarter index t: a mixture over parameter draws."""
    rng = np.random.default_rng(seed)
    qq, ss, bb = draw_params(p, 200, rng)
    out = []
    for i in range(200):
        st, _ = kfilter(q["rho"].values, q["window"].values, qq[i], 0.0, ss[i], bb[i], keep)
        mu, var = st.loc[t, f"{stage}_mean"], st.loc[t, f"{stage}_var"]
        out.append(rng.normal(mu, np.sqrt(var), n // 200))
    return np.concatenate(out)


def run_filter(q, p):
    st, _ = kfilter(q["rho"].values, q["window"].values, p["q"], p["h"], p["s2"], p["b"])
    return pd.concat([q[["quarter"]], st], axis=1)


def backtest(q, start="2023Q1", use_bias=False):
    rows = []
    for t in q.index[q["quarter"] >= start]:
        if np.isnan(q.loc[t, "rho"]):
            continue
        past = np.arange(len(q)) < t
        p = fit(q["rho"].values, q["window"].values, keep=(past, past), use_bias=use_bias)
        keep = (past, np.arange(len(q)) <= t)  # the quarter's own window is known before its results
        st, _ = kfilter(q["rho"].values, q["window"].values, p["q"], p["h"], p["s2"], p["b"], keep)
        s = st.iloc[t]
        rev, vol = q["transaction_revenue"], q["exch_volume_usd"]
        r = dict(quarter=q.loc[t, "quarter"], actual_bps=np.exp(q.loc[t, "rho"]),
                 last=np.exp(q.loc[t - 1, "rho"]),
                 trail4=rev.iloc[t - 4:t].sum() / vol.iloc[t - 4:t].sum() * 1e4,
                 kf=np.exp(s["prior_mean"]), kf_sd=np.sqrt(s["prior_var"]))
        has_w = not np.isnan(q.loc[t, "window"])
        r["window"] = q.loc[t, "window_bps"] if has_w else np.nan
        r["kf_window"] = np.exp(s["post_window_mean"]) if has_w else np.nan
        r["kf_window_sd"] = np.sqrt(s["post_window_var"]) if has_w else np.nan
        # probability integral transform of the actual under the parameter-mixture posterior
        for stage, col in [("prior", "pit_kf"), ("post_window", "pit_kf_window")]:
            if stage == "post_window" and not has_w:
                r[col] = np.nan
                continue
            d = rate_draws(q, p, t, keep, stage=stage, seed=t)
            r[col] = (d < q.loc[t, "rho"]).mean()
        rows.append(r)
    return pd.DataFrame(rows)


def score(bt):
    out = []
    for subset, mask in [("all quarters", bt["actual_bps"].notna()), ("quarters with a window", bt["window"].notna())]:
        for m in ["last", "trail4", "kf", "window", "kf_window"]:
            e = np.log(bt.loc[mask, "actual_bps"] / bt.loc[mask, m]).dropna()
            if len(e) == 0:
                continue
            out.append(dict(subset=subset, method=m, n=len(e), mean_log_err=e.mean(), rmse_log=np.sqrt((e ** 2).mean()),
                            mae_log=e.abs().mean()))
    return pd.DataFrame(out)


def coverage(bt):
    """Share of actuals inside the central 50% / 80% intervals: plug-in parameters vs parameter mixture."""
    out = []
    for m, sd, pit in [("kf", "kf_sd", "pit_kf"), ("kf_window", "kf_window_sd", "pit_kf_window")]:
        d = bt.dropna(subset=[m])
        z = np.log(d["actual_bps"] / d[m]) / d[sd]
        u = d[pit]
        out.append(dict(method=m, n=len(d), plugin_in_50=(z.abs() <= norm.ppf(0.75)).mean(),
                        plugin_in_80=(z.abs() <= norm.ppf(0.9)).mean(),
                        mixture_in_50=((u > 0.25) & (u < 0.75)).mean(), mixture_in_80=((u > 0.1) & (u < 0.9)).mean()))
    return pd.DataFrame(out)


def figure(q, st, bt, post):
    x = np.arange(len(q))
    labels = q["quarter"].str.replace("20", "'", n=1)
    fig, axs = plt.subplots(2, 1, figsize=(9, 7.6), gridspec_kw={"height_ratios": [1.5, 1]})
    ax = axs[0]
    ok = q["rho"].notna().values
    ax.plot(x[ok], np.exp(q["rho"])[ok], color=BLUE, lw=2, marker="o", ms=4.5, mfc=INK, mec=INK)
    wk = q["window"].notna().values
    ax.plot(x[wk], q["window_bps"][wk], "D", color=ORANGE, ms=5, mec="white", mew=0.8)
    t = len(q) - 1
    lo, mid, hi = post["p10"], post["p50"], post["p90"]
    ax.errorbar([t + 0.25], [mid], yerr=[[mid - lo], [hi - mid]], fmt="o", color=BLUE, ms=6, capsize=3, lw=1.5)
    ax.annotate(f"Q4'26 posterior after the Oct 1-25 window\n{mid:.1f} bps, P10-P90 {lo:.1f}-{hi:.1f}", (t, hi), xytext=(-6, 10),
                textcoords="offset points", ha="right", fontsize=7.5, color=INK)
    ax.plot([], [], "o-", color=BLUE, mfc=INK, mec=INK, ms=4.5, label="quarter: transaction revenue / exchange volume (= latent level; fitted quarter noise is 0)")
    ax.plot([], [], "D", color=ORANGE, ms=5, label="partial-quarter disclosure window")
    ax.legend(loc="lower right", fontsize=7.5, frameon=False)
    ax.set_xticks(x[::2], labels.iloc[::2], fontsize=7.5)
    ax.set_ylim(15, 60)
    ax.set_title("Transaction revenue per $ of Coinbase Exchange volume (bps): data and latent level")

    ax = axs[1]
    xb = np.arange(len(bt))
    for m, c, lab in [("trail4", GRAY, "trailing 4Q"), ("kf", BLUE, "last quarter (= Kalman at quarter start)"),
                      ("kf_window", AQUA, "Kalman + window")]:
        e = np.log(bt["actual_bps"] / bt[m]) * 100
        ax.plot(xb, e, marker="o", ms=3.5, lw=1.3 if m != "kf_window" else 2, color=c, label=lab)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(xb[::2], bt["quarter"].str.replace("20", "'", n=1).iloc[::2], fontsize=7.5)
    ax.set_title("Out-of-sample forecast error of the quarter's rate (log %, actual vs forecast)")
    ax.legend(ncol=3, fontsize=7.5, frameon=False, loc="upper right")
    ax.set_ylim(-30, 60)
    fig.text(0.01, 0.005, NOTE, fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(FIG / "fig7_rate_state.png")


def keep_as_of(q, as_of):
    as_of = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.max
    return (q["results_public"] <= as_of).values, (q["window_public"] <= as_of).values


def posterior_q4(q, p, as_of=None):
    """Plug-in posterior on the 2026Q4 quarter rate (log bps mean, sd), using observations public by as_of."""
    st, _ = kfilter(q["rho"].values, q["window"].values, p["q"], p["h"], p["s2"], p["b"], keep_as_of(q, as_of))
    t = int(np.where(q["quarter"] == "2026Q4")[0][0])
    return st.loc[t, "post_window_mean"], np.sqrt(st.loc[t, "post_window_var"])


def q4_draws(q, p, as_of=None, n=4000, seed=0):
    """Draws of the 2026Q4 rate in bps (parameter mixture), using observations public by as_of."""
    t = int(np.where(q["quarter"] == "2026Q4")[0][0])
    return np.exp(rate_draws(q, p, t, keep_as_of(q, as_of), n=n, seed=seed))


def main():
    pd.set_option("display.width", 200)
    q = load_obs()
    p_b = fit(q["rho"].values, q["window"].values, use_bias=True)
    p_0 = fit(q["rho"].values, q["window"].values, use_bias=False)
    print("full-sample MAP, with bias:", {k: round(float(v), 5) for k, v in p_b.items() if k not in ("theta", "cov")})
    print("full-sample MAP, no bias:  ", {k: round(float(v), 5) for k, v in p_0.items() if k not in ("theta", "cov")})
    print(f"  sd: level step {np.sqrt(p_b['q']):.3f}, window {np.sqrt(p_b['s2']):.3f} (log units); bias se {np.sqrt(p_b['cov'][2, 2]):.3f}")
    print(f"  2 x log-lik gain from bias: {2 * (p_0['nll'] - p_b['nll']):.2f} (chi2_1 5% = 3.84)")

    for name, p in [("with bias", p_b), ("no bias", p_0)]:
        mu, sd = posterior_q4(q, p)
        mu0, sd0 = posterior_q4(q, p, as_of="2026-10-28")
        d = q4_draws(q, p)
        print(f"Q4'26 rate, {name}: before Oct 29 {np.exp(mu0):.1f} bps (sd {sd0:.3f}); after window {np.exp(mu):.1f} bps "
              f"plug-in P10-P90 {np.exp(mu - 1.2816 * sd):.1f}-{np.exp(mu + 1.2816 * sd):.1f}; mixture P10/50/90 "
              f"{np.percentile(d, 10):.1f}/{np.percentile(d, 50):.1f}/{np.percentile(d, 90):.1f}")

    bt_b, bt_0 = backtest(q, use_bias=True), backtest(q, use_bias=False)
    print("\nOut-of-sample, bias model:")
    print(score(bt_b).round(4).to_string(index=False))
    print("\nOut-of-sample, no-bias model (kf rows only differ):")
    print(score(bt_0).query("method in ['kf','kf_window']").round(4).to_string(index=False))
    print("\ninterval coverage (nominal 50% / 80%):")
    print("bias:   ", coverage(bt_b).round(2).to_dict("records"))
    print("no bias:", coverage(bt_0).round(2).to_dict("records"))
    print()
    print(bt_b.round(2).to_string(index=False))

    return q, p_b, p_0, bt_b, bt_0


def finish(q, p, bt):
    st = run_filter(q, p)
    st.assign(rate_bps=np.exp(q["rho"]), window_bps=q["window_bps"]).round(5).to_csv(ROOT / "data" / "rate_state.csv", index=False)
    bt.round(4).to_csv(ROOT / "data" / "rate_backtest.csv", index=False)
    d = q4_draws(q, p)
    post = {k: np.percentile(d, v) for k, v in [("p10", 10), ("p50", 50), ("p90", 90)]}
    figure(q, st, bt, post)


if __name__ == "__main__":
    import sys
    if "--figure-only" in sys.argv:
        q = load_obs()
        finish(q, fit(q["rho"].values, q["window"].values), pd.read_csv(ROOT / "data" / "rate_backtest.csv"))
    else:
        q, p_b, p_0, bt_b, bt_0 = main()
        finish(q, p_0, bt_0)
        bt_b.round(4).to_csv(ROOT / "data" / "rate_backtest_with_bias.csv", index=False)
