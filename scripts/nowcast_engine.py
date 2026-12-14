"""Point-in-time nowcast engine for any quarter's transaction revenue (used by Step 4 for Q4'26 and Step 7 for the backtest).

  revenue = rate x (exchange volume observed to date + simulated rest of quarter)

Rate: Step 3 posterior for the quarter (parameter mixture), from observations public by the as-of date, with parameters
fitted on those observations only.

Rest-of-quarter volume: analog paths resampled from past Coinbase Exchange volume, day-of-week adjusted (factors from
the trailing year), one analog per simulated path (block = the whole remaining horizon).
  A  unconditional  every past start date: path / trailing 28-day mean, scaled by the current 28-day mean
  B  same season    start dates within 7 calendar days of the as-of date in past years
  C  post-crash     only while a crash-driven spike is active (7-day volume crossed 1.6x its pre-spike baseline in the
                    last 21 days, BTC 7-day return <= -10% since): past crash spikes at the same lag after their crossing
                    (or after their peak, once the 7-day ratio has fallen 15% below its running max), scaled by the
                    pre-spike baseline, times a seasonal factor for the same calendar window drawn from past years.
Headline weights are fixed: A alone without an active spike; A and C 50/50 during one. B is excluded: its pool of a few
past seasons gives intervals that are too narrow and missed badly in the score backtest. As a sensitivity, models can
instead be averaged with pseudo-BMA+ weights (Yao et al. 2018: Bayesian-bootstrap-stabilized weights from summed
out-of-sample log predictive densities; mode="bma"). The evaluation set is point-in-time:
  no active spike  past quarters at the same number of days left in the quarter (A, B)
  active spike     past crash spikes at the same lag and horizon (A, B, C)
The log score is the density of log(actual rest-of-quarter volume) under a KDE of simulated log volumes, floored at
1e-6 so one miss cannot set a weight to zero by itself.

Variance inflation: optional factor k on the spread of simulated log rest-of-quarter volume around its median
(k = 1: none), estimated point-in-time from the backtest (backtest_nowcast.py).

Rate-volume dependence: optional Gaussian copula with correlation rho between the quarter's log rate and log total
volume (marginals unchanged). Step 4 estimates rho at about zero, so the default is independence.
"""
import pickle
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import gaussian_kde, norm, rankdata

from kalman_rate import fit, kfilter, load_obs, rate_draws

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "derived"
HIST_START = pd.Timestamp("2019-03-01")
MODELS = ("A", "B", "C")
N_SCORE = 2000


def quarter_bounds(quarter):
    p = pd.Period(quarter, freq="Q")
    return p.start_time.normalize(), p.end_time.normalize()


class Engine:
    def __init__(self, cache_name="score_cache.pkl"):
        v = pd.read_parquet(ROOT / "data" / "coinbase_exchange_daily_volume.parquet")
        v["date"] = pd.to_datetime(v["date"])
        v = v.set_index("date").asfreq("D")
        self.v = v["volume_usd"]
        self.idx = self.v.index
        self.pos = {t: i for i, t in enumerate(self.idx)}
        self.last = self.v.dropna().index[-1]
        r = self.v / self.v.rolling(7, center=True).mean()
        wd = self.idx.day_of_week
        f = pd.DataFrame({w: r.where(wd == w).rolling(365, min_periods=30).mean() for w in range(7)}, index=self.idx)
        f = f.ffill().shift(3).bfill()  # row t: factors estimated through t-3
        self.f = f.div(f.mean(axis=1), axis=0)
        self.va = self.v / self.f.values[np.arange(len(self.v)), wd]
        self.vals = self.va.values
        self.m28 = self.va.rolling(28).mean().values
        w7 = self.v.rolling(7).sum()
        self.base = w7.shift(7).rolling(56).mean()
        self.ratio = w7 / self.base
        self.ret7 = np.log(v["close_btc"]).diff(7)
        sp = pd.read_csv(ROOT / "data" / "volume_spikes.csv", parse_dates=["peak"])
        sp = sp[sp["type"] == "crash"].copy()
        sp["cross"] = [self.up_crossing(p) for p in sp["peak"]]
        self.episodes = sp.reset_index(drop=True)
        self.q = load_obs()
        self.cache_path = CACHE / f"{self.last:%Y%m%d}_{cache_name}"  # scores depend on the data vintage
        self.scores = pickle.load(open(self.cache_path, "rb")) if self.cache_path.exists() else {}
        self.rate_cache = {}

    # ---------- spikes ----------
    def up_crossing(self, peak, threshold=1.6, back=30):
        r = self.ratio[peak - pd.Timedelta(days=back):peak]
        up = (r >= threshold) & (r.shift(1) < threshold)
        return up[up].index[-1] if up.any() else r[r >= threshold].index[0]

    def active_spike(self, d, lookback=21, threshold=1.6):
        r = self.ratio[d - pd.Timedelta(days=lookback):d]
        up = (r >= threshold) & (self.ratio.shift(1)[r.index] < threshold)
        if not up.any():
            return None
        c = up[up].index[-1]
        if self.ret7[c:d].min() > -0.10:
            return None
        seg = self.ratio[c:d]
        if self.ratio[d] <= 0.85 * seg.max():
            return dict(kind="peak", anchor=seg.idxmax(), cross=c)
        return dict(kind="crossing", anchor=c, cross=c)

    # ---------- remaining-volume models ----------
    def seasonal_factors(self, d, H):
        fy = []
        for y in range(2019, d.year):
            c = d - pd.DateOffset(years=d.year - y)
            if c - pd.Timedelta(days=55) < self.idx[0]:
                continue
            fy.append(self.va[c + pd.Timedelta(days=1):c + pd.Timedelta(days=H)].mean() / self.va[c - pd.Timedelta(days=55):c].mean())
        fwd = self.va[::-1].rolling(H).mean()[::-1].shift(-1)
        back = self.va.rolling(56).mean()
        u = (fwd / back)[HIST_START:d - pd.Timedelta(days=H + 1)].median()
        return np.array(fy) / u

    def analog_ratios(self, d, H, model, spike=None):
        """Matrix of analog paths (n_analogs x H) as multiples of the current level, and that level (adjusted USD/day)."""
        i_d = self.pos[d]
        last_start = i_d - H - 1
        first = self.pos[HIST_START] + 27
        if model == "A":
            starts = np.arange(first, last_start + 1)
            denom, level = self.m28, self.m28[i_d]
        elif model == "B":
            starts = []
            for y in range(2019, d.year):
                c = d - pd.DateOffset(years=d.year - y)
                for j in range(-7, 8):
                    s = self.pos.get(c + pd.Timedelta(days=j))
                    if s is not None and first <= s <= last_start:
                        starts.append(s)
            starts = np.array(starts, dtype=int)
            denom, level = self.m28, self.m28[i_d]
        elif model == "C":
            lag = (d - spike["anchor"]).days
            starts, denom = [], np.full(len(self.vals), np.nan)
            for _, e in self.episodes.iterrows():
                a = e["cross"] if spike["kind"] == "crossing" else e["peak"]
                for j in range(-2, 3):
                    s = self.pos[a] + lag + j
                    if s + H < i_d:
                        starts.append(s)
                        denom[s] = self.base[a] / 7
            starts = np.array(starts, dtype=int)
            level = self.base[spike["anchor"]] / 7
        else:
            raise ValueError(model)
        if len(starts) == 0:
            return None, None
        idx = starts[:, None] + np.arange(1, H + 1)[None, :]
        return self.vals[idx] / denom[starts][:, None], level

    def simulate_rest(self, d, end, model, rng, n, spike=None, block=None):
        """Simulated daily volume d+1..end (n x H, USD). None if the model has no analogs at d."""
        days = pd.date_range(d + pd.Timedelta(days=1), end)
        H = len(days)
        if H == 0:
            return np.zeros((n, 0))
        R, level = self.analog_ratios(d, H, model, spike)
        if R is None:
            return None
        if block is None:
            draw = R[rng.integers(0, len(R), n)]
        else:
            draw = np.empty((n, H))
            for a in range(0, H, block):
                draw[:, a:a + block] = R[rng.integers(0, len(R), n)][:, a:a + block]
        if model == "C":
            sf = self.seasonal_factors(d, H)
            draw = draw * sf[rng.integers(0, len(sf), n)][:, None]
        dow = self.f.loc[d].values[days.day_of_week]
        return level * draw * dow[None, :]

    # ---------- model weights ----------
    def score(self, key, d, H, model, spike=None):
        if key in self.scores:
            return self.scores[key]
        rng = np.random.default_rng(zlib.crc32(repr(key).encode()))
        sim = self.simulate_rest(d, d + pd.Timedelta(days=H), model, rng, N_SCORE, spike)
        if sim is None:
            val = np.nan
        else:
            actual = self.v[d + pd.Timedelta(days=1):d + pd.Timedelta(days=H)].sum()
            x = np.log(sim.sum(axis=1))
            dens = gaussian_kde(x)(np.log(actual))[0] if np.std(x) > 0 else 0.0
            val = float(np.log(max(dens, 1e-6)))
        self.scores[key] = val
        return val

    def eval_set(self, d, H, spike):
        """Point-in-time evaluation rows: list of (key_prefix, as_of, spike_or_None) whose outcome is known at d."""
        rows = []
        if spike is None:
            for p in pd.period_range("2019Q2", d.to_period("Q") - 1, freq="Q"):
                qs, qe = p.start_time.normalize(), p.end_time.normalize()
                a = qe - pd.Timedelta(days=H)
                if a < qs or qe >= d or a < HIST_START + pd.Timedelta(days=60):
                    continue
                rows.append((("Q", str(p), H), a, None))
        else:
            lag = (d - spike["anchor"]).days
            for _, e in self.episodes.iterrows():
                anc = e["cross"] if spike["kind"] == "crossing" else e["peak"]
                a = anc + pd.Timedelta(days=lag)
                if a + pd.Timedelta(days=H) >= d:
                    continue
                sp = dict(kind=spike["kind"], anchor=anc, cross=e["cross"])
                rows.append((("S", str(e["peak"].date()), spike["kind"], lag, H), a, sp))
        return rows

    def weights(self, d, H, spike):
        models = ["A", "B"] + (["C"] if spike is not None else [])
        lpd = []
        for prefix, a, sp in self.eval_set(d, H, spike):
            row = [self.score(prefix + (m,), a, H, m, sp) for m in models]
            if not np.any(np.isnan(row)):
                lpd.append(row)
        lpd = np.array(lpd)
        if len(lpd) == 0:
            return dict(zip(models, np.full(len(models), 1 / len(models)))), 0, lpd
        rng = np.random.default_rng(0)
        a = rng.dirichlet(np.ones(len(lpd)), 1000)
        w = softmax(len(lpd) * a @ lpd, axis=1).mean(axis=0)
        return dict(zip(models, w)), len(lpd), lpd

    def save_cache(self):
        CACHE.mkdir(parents=True, exist_ok=True)
        pickle.dump(self.scores, open(self.cache_path, "wb"))

    # ---------- rate ----------
    def rate_draws(self, quarter, d, n, seed=0):
        q = self.q
        keep = ((q["results_public"] <= d).values, (q["window_public"] <= d).values)
        key = (quarter, keep[0].tobytes(), keep[1].tobytes())
        if key not in self.rate_cache:
            t = int(np.where(q["quarter"] == quarter)[0][0])
            p = fit(q["rho"].values, q["window"].values, keep=keep)
            self.rate_cache[key] = np.exp(rate_draws(q, p, t, keep, n=n, seed=seed))
        return self.rate_cache[key]

    # ---------- nowcast ----------
    def nowcast(self, quarter, d, n=20000, mode="fixed", rho=0.0, seed=1, block=None, infl=1.0):
        """Draws of the quarter's transaction revenue as of d. mode: 'fixed' (headline), 'bma', or one model letter."""
        qs, qe = quarter_bounds(quarter)
        rng = np.random.default_rng(seed)
        obs = self.v[qs:d].sum()
        H = (qe - d).days
        spike = self.active_spike(d)
        if mode == "fixed":
            w, n_eval = ({"A": 0.5, "C": 0.5} if spike is not None else {"A": 1.0}), 0
        elif mode == "bma":
            w, n_eval, _ = self.weights(d, H, spike) if H > 0 else ({"A": 1.0}, 0, None)
        else:
            w, n_eval = {mode: 1.0}, 0
        counts = rng.multinomial(n, [w[m] for m in w])
        parts = []
        for m, k in zip(w, counts):
            if k == 0:
                continue
            sim = self.simulate_rest(d, qe, m, rng, k, spike, block)
            if sim is None:  # model unavailable: fall back to A
                sim = self.simulate_rest(d, qe, "A", rng, k)
            parts.append(sim.sum(axis=1))
        rest = rng.permutation(np.concatenate(parts))
        if infl != 1.0 and H > 0:
            lr_ = np.log(rest)
            m_ = np.median(lr_)
            rest = np.exp(m_ + infl * (lr_ - m_))
        vol = obs + rest
        r = self.rate_draws(quarter, d, n)[rng.integers(0, n, n)]
        if rho != 0:
            zv = norm.ppf(rankdata(vol) / (n + 1))
            z = rho * zv + np.sqrt(1 - rho ** 2) * rng.standard_normal(n)
            r = np.sort(r)[np.clip((norm.cdf(z) * n).astype(int), 0, n - 1)]
        rev = r / 1e4 * vol
        lr, lv = np.log(r), np.log(vol)
        tot = np.var(lr) + np.var(lv)
        info = dict(as_of=d.date(), quarter=quarter, days_left=H, spike=None if spike is None else spike["kind"],
                    w_A=w.get("A", 0.0), w_B=w.get("B", 0.0), w_C=w.get("C", 0.0), n_eval=n_eval,
                    vol_observed=obs, share_var_rate=np.var(lr) / tot if tot > 0 else 1.0)
        return info, dict(rev=rev, vol=vol, rest=rest, rate=r)


def summarize(info, draws):
    pct = lambda x, p: float(np.percentile(x, p))
    out = dict(info)
    for k, x in [("vol_rest", draws["rest"]), ("vol_q", draws["vol"]), ("rate", draws["rate"])]:
        for p in (10, 50, 90):
            out[f"{k}_p{p}"] = pct(x, p)
    for p in (10, 25, 50, 75, 90):
        out[f"rev_p{p}"] = pct(draws["rev"], p)
    return out
