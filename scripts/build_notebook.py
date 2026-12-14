"""Step 8: build and execute notebooks/coinbase_revenue_nowcast.ipynb from the committed outputs.

The notebook reads only data/*.csv and reports/figures/*.png (no model reruns), so every number in it comes from the
current outputs. Rebuild after rerunning the pipeline:  python scripts/build_notebook.py
"""
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "coinbase_revenue_nowcast.ipynb"

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

cells = [
    md("# Coinbase revenue nowcast: Q4'26 and FY2027\n\n"
       "Independent research from public data only: Coinbase Exchange public market data, DefiLlama, FRED and SEC EDGAR "
       "filings. **Not investment advice.** Figures are model estimates with stated uncertainty, not forecasts of record."),
    code("""import numpy as np, pandas as pd
from pathlib import Path
from IPython.display import Image, Markdown, display
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
D, F = ROOT / "data", ROOT / "reports" / "figures"
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
daily = pd.read_csv(D / "nowcast_q4_2026_daily.csv")
total = pd.read_csv(D / "q4_2026_total.csv").set_index("line")
fy = pd.read_csv(D / "fy2027_mc.csv")
last = daily.iloc[-1]
fyt = fy[(fy["line"] == "total") & (fy["period"] == "FY2027")].iloc[0]
t, tx = total.loc["Total revenue"], total.loc["Transaction revenue"]
q3 = pd.read_csv(D / "quarterly_mapping.csv").set_index("quarter").loc["2026Q3", "total_revenue"] / 1e6
display(Markdown(
    f"**As of {last['as_of']}: Q4'26 total revenue P50 \\\\${t['p50_musd']:,.0f}M (80% range \\\\${t['p10_musd']:,.0f}-"
    f"{t['p90_musd']:,.0f}M), {t['p50_musd'] / q3 - 1:+.0%} vs Q3'26 (\\\\${q3:,.0f}M), driven by higher exchange volume "
    f"(P50 \\\\${last['vol_q_p50']/1e9:,.0f}B) and a rate of {last['rate_p50']:.1f} bps.**"))
display(Markdown(
    f"Q4'26 transaction revenue P50 \\\\${tx['p50_musd']:,.0f}M (80% range \\\\${tx['p10_musd']:,.0f}-{tx['p90_musd']:,.0f}M); "
    f"FY2027 total revenue P50 \\\\${fyt['p50_musd']/1e3:,.1f}B (\\\\${fyt['p10_musd']/1e3:,.1f}-{fyt['p90_musd']/1e3:,.1f}B)."))"""),
    md("## How the Q4'26 estimate narrowed through the quarter\n\n"
       "Each day the nowcast is recomputed with only the information public that day. The Oct 29 disclosure (Q3 results "
       "and about \\$165M of transaction revenue for Oct 1-25) pins down the rate; after that the range narrows as the "
       "quarter's exchange volume is observed. The lower panel splits the remaining uncertainty between the rate and the "
       "volume still to come."),
    code("""display(Image(F / "fig8_nowcast_q4.png"))
cols = ["as_of", "w_A", "w_B", "w_C", "vol_observed", "rate_p50", "rev_p10", "rev_p50", "rev_p90", "share_var_rate"]
show = daily[cols].copy()
show[["vol_observed"]] /= 1e9; show[["rev_p10", "rev_p50", "rev_p90"]] /= 1e6
show.iloc[[0, 14, 28, 42, 56, 63, 66, 69, 72]].round(2)"""),
    md("## Q4'26 by revenue line"),
    code("""display(Image(F / "fig11_q4_total.png"))
total.round(0)"""),
    md("Q4'26 spot trading volume, \\$B (consumer and total modelled; institutional = total - consumer, joint draws; "
       "see *Spot trading volume* below):"),
    code("""sv = pd.read_csv(D / "spot_volume_q4_2026.csv")
vol_tab = sv[sv["metric"] == "spot_volume_usd"].set_index("kpi")[["p10", "p50", "p90", "q3_2026"]] / 1e9
vol_tab.assign(qoq_p50=vol_tab["p50"] / vol_tab["q3_2026"] - 1).round(3)"""),
    md("## Method\n\n"
       "**1. Reported KPIs** (Step 1). Revenue lines, volumes and outlooks from 10-Qs/10-Ks and earnings exhibits, each "
       "with its source URL; restated and first-reported values kept apart; definition changes flagged "
       "(`data/reported_kpis.csv`, `data/disclosures.csv`).\n\n"
       "**2. Mapping** (Step 2). Transaction revenue tracks Coinbase Exchange USD volume closely; the ratio (bps) moves "
       "slowly. Stablecoin revenue tracks USDC supply x fed funds x a share of about 45%.\n\n"
       "**3. Rate** (Step 3). Transaction revenue / exchange volume (log bps) is a random-walk level observed exactly each "
       "quarter and noisily in each partial-quarter disclosure window. Kalman filter; parameters by MAP; parameter "
       "uncertainty carried by Laplace draws. A bias term for the windows (they run about 4% below the quarter) was "
       "significant in sample but did not hold up in the point-in-time backtest (see Validation), so it was removed."),
    code("""display(Image(F / "fig7_rate_state.png"))
bt = pd.read_csv(D / "rate_backtest.csv")
rows = []
for m in ["trail4", "last", "kf", "window", "kf_window"]:
    e = np.log(bt["actual_bps"] / bt[m]).dropna()
    rows.append(dict(method=m, n=len(e), mean_log_err=e.mean(), rmse_log=np.sqrt((e**2).mean()), mae_log=e.abs().mean()))
display(Markdown("Out-of-sample error of the quarter's rate, 2023Q1 onward (log units; parameters re-fitted each quarter):"))
pd.DataFrame(rows).round(3)"""),
    md("**4. Remaining volume** (Step 4). Rest-of-quarter exchange volume is resampled from past volume paths "
       "(day-of-week adjusted, whole-horizon blocks): A from any past start date, B from the same season in past years, "
       "and C, while a crash-driven spike is active, from past crash spikes at the same stage times a seasonal factor. "
       "Headline: A alone, or A and C 50/50 during a spike. B is excluded (too narrow; it missed badly in the score "
       "backtest). Score-weighted averaging is shown as a sensitivity. Revenue = "
       "rate draws x (observed + simulated volume). Rate and volume surprises are uncorrelated in the data, so they are "
       "drawn independently."),
    code("""display(Image(F / "fig9_remaining_volume.png"))
alt = pd.read_csv(D / "remaining_volume_alternatives.csv")
a = alt[["label", "vol_rest_p50", "rev_p10", "rev_p50", "rev_p90"]].copy()
a["vol_rest_p50"] /= 1e9; a[["rev_p10", "rev_p50", "rev_p90"]] /= 1e6
pd.set_option("display.max_colwidth", 80)
display(a.round(2))
pd.read_csv(D / "rate_volume_dependence.csv").round(3)"""),
    md("**5. Subscription & services** (Step 5 check). USDC x fed funds x share for stablecoin revenue, random walks for "
       "the other lines, combined with the company's outlook track record (13 past outlooks)."),
    code("""display(Image(F / "fig10_ss_check.png"))
pd.read_csv(D / "ss_check_q4_2026.csv").round(2)"""),
    md("**6. FY2027** (Step 6). Quarterly Monte Carlo: exchange volume by block bootstrap of year paths of past quarterly "
       "changes (2021Q2 onward, unconditional), rate random walk, USDC growth bootstrap, fed funds flat with a "
       "+/-50 bp band, other lines as random walks. Layers are added one at a time to show what moves the answer. "
       "Regime rows are sensitivities resting on 5-10 overlapping year paths; the high-volatility row is mostly 2022."),
    code("""display(Image(F / "fig12_fy2027.png"))
display(pd.read_csv(D / "fy2027_layers.csv")[["layer_label", "p10_busd", "p50_busd", "p90_busd", "d_p50_busd", "d_width_busd"]].round(2))
pd.read_csv(D / "fy2027_btc_regimes.csv").round(2)"""),
    md("## Validation\n\n"
       "Point-in-time backtest of the daily nowcast on the 12 past quarters with a partial-quarter disclosure (Step 7). "
       "A calibrated model has a flat PIT histogram and covers the actual 50% / 80% of the time. As-of dates within a "
       "quarter are strongly dependent: the effective sample is close to 12 quarters."),
    code("""display(Image(F / "fig13_backtest.png"))
cal = pd.read_csv(D / "backtest_calibration.csv")
display(cal[cal["version"].str.startswith("headline")].drop(columns="version").round(3))
bn = pd.read_csv(D / "backtest_nowcast.csv")
display(Markdown("Variance-inflation factor estimated point-in-time (not applied):"))
pd.read_csv(D / "backtest_inflation.csv")"""),
    md("**The dropped window-bias correction.** It was significant in sample (likelihood ratio 5.5), but in the point-in-time "
       "backtest it pushed late-quarter nowcasts high. The comparison below is the same backtest with and without it "
       "(the previous version also used score-weighted model weights, which on their own change little)."),
    code("""keep = ["all as-of dates", "after the disclosure", "days left 16-30", "days left 1-15", "days left 0 (quarter over)",
        "19 days left (as now)"]
cmp = cal[cal["subset"].isin(keep) & ~cal["version"].str.contains("inflation k")]
cmp.pivot(index="subset", columns="version", values=["in_50", "in_80", "mean_pit"]).loc[keep].round(2)"""),
    md("## Spot trading volume\n\n"
       "Consumer and total spot volume = share x exchange volume, each log share a Kalman local level with quarter noise, "
       "noise sizes by maximum likelihood. Legacy (pre-Q2'26) volume is converted to spot with the overlap-quarter "
       "legacy/spot ratio, drawn with its uncertainty. Covariates were tested point-in-time and kept only if they lowered "
       "out-of-sample log error: the quarter-on-quarter change in exchange volume was kept for both, BTC volatility for "
       "neither. Both shares use the revenue nowcast's exchange-volume draws, and their errors are linked by a Gaussian "
       "copula (correlation of past one-quarter-ahead errors); institutional = total - consumer, draw by draw."),
    code("""display(Image(F / "fig14_spot_volume.png"))
display(pd.read_csv(D / "spot_volume_model_test.csv").round(4))
display(sv.drop(columns=["p25", "p75"]).round(3))
s = pd.read_csv(D / "spot_volume_backtest_summary.csv")
s[s["subset"].isin(["all as-of dates", "1-30 days left", "19 days left (as now)"])].round(3)"""),
    md("Implied take rates are on spot volume, while segment transaction revenue includes products spot volume does not "
       "count (consumer: prediction markets and derivatives from Q4'25; institutional: derivatives from Q3'25), so both "
       "rates are overstated from those dates. A Q4 P50 outside the 2021-Q3'26 range is flagged; neither is."),
    md("## Limitations\n\n"
       "- **Small samples.** 23 quarters of revenue, 12 disclosure windows, 6 past crash spikes; the A/C split during a "
       "spike is a fixed 50/50 because score-based weights rest on 5 episodes.\n"
       "- **The rate has leaned low.** Out of sample, actual rates have come in about 5% above the forecast on average; "
       "late in the quarter this has been offset by remaining volume leaning high.\n"
       "- **The rate is a reduced form.** Transaction revenue per dollar of Coinbase Exchange volume stands in for a mix "
       "of consumer, institutional, derivatives and prediction-market revenue that the exchange tape does not see. A shift "
       "in mix moves the rate without warning; the random walk only catches it after the fact.\n"
       "- **Analogs assume the past is a guide.** Rest-of-quarter volume and the FY2027 volume paths are resampled from "
       "history; regimes that have not happened are not in the sample. The FY2027 range is sensitive to which history "
       "window and regime is used (see the regime table).\n"
       "- **Lines are drawn independently** in the total and in FY2027 apart from what the bootstrap blocks carry; in a "
       "broad crypto rally or crash, transaction revenue, blockchain rewards and USDC supply would tend to move together.\n"
       "- **Fed funds** has no market-implied path here (no free futures data); it is flat with a +/-50 bp band.\n"
       "- **Definitions change.** The 2026 reclassification of part of stablecoin revenue, the legacy-to-spot volume "
       "splice and new products (derivatives, prediction markets) are handled as flagged in `data/README.md`.\n"
       "- **No consensus is stored.** `python scripts/q4_total.py --consensus <USD millions>` reports P(total > consensus) "
       "for a figure you supply."),
    md("## Reproduce\n\n"
       "```\n"
       "python scripts/refresh_coinbase_candles.py && python scripts/refresh_usdc.py && python scripts/refresh_fred.py\n"
       "SEC_USER_AGENT='name contact' python scripts/fetch_edgar.py\n"
       "python scripts/extract_filings.py && python scripts/build_reported_kpis.py && python scripts/build_quarterly.py\n"
       "cd scripts && python eda_step2.py && python eda_spike_decay.py && python kalman_rate.py && python nowcast_q4.py \\\n"
       "  && python ss_check.py && python q4_total.py && python spot_volume.py && python mc_fy2027.py && python backtest_nowcast.py \\\n"
       "  && python build_notebook.py\n"
       "```"),
]


def main():
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                                   "language": "python"}})
    OUT.parent.mkdir(exist_ok=True)
    ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(OUT.parent)}})
    nbf.write(nb, OUT)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
