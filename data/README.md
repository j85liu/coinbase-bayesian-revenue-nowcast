# Coinbase nowcast: starter data (pulled 2026-12-13)

All files are Parquet (open with `pd.read_parquet` or DuckDB). Dates are UTC calendar days.
The last complete day is 2026-12-12 (the partial 2026-12-13 day was dropped).

| File | Grain | Source | Notes |
|---|---|---|---|
| `coinbase_exchange_daily_candles.parquet` | product x day, 2019-01-01 to 2026-12-12 | Coinbase Exchange public API `/products/{id}/candles` (granularity 86400) | 763 products quoted in USD, USDC, USDT, EUR and GBP, **including 290 delisted** (keeps history, avoiding survivorship bias). `volume_base` is in the base asset; `volume_usd = volume_base x close x usd_per_quote` (EUR/GBP via FRED). `is_stable_base` flags stablecoin-vs-fiat pairs. |
| `coinbase_exchange_daily_volume.parquet` | day | Built from the candles | Total USD volume excluding stablecoin-base pairs, plus BTC/ETH/SOL/XRP volume, BTC/ETH/SOL closes, BTC 30-day realized vol (annualized). `products_traded` = products with volume > 0. |
| `usdc_circulating_daily.parquet` | day, 2018 onward | DefiLlama `stablecoins.llama.fi/stablecoin/2` | USDC circulating supply in USD, all chains. |
| `rates_fx_daily.parquet` | day | FRED: DFF, DTB3, SOFR, DEXUSEU, DEXUSUK | Business days only; forward-fill as needed. |

Caveats
- This is Coinbase **Exchange** (order book) volume only. It is not Coinbase's retail app volume or reported "consumer spot volume", which appear only in filings. The mapping between them is a latent variable to estimate.
- Pairs not quoted in USD, USDC, USDT, EUR or GBP (e.g. crypto-to-crypto such as ETH-BTC) are excluded; they are a small share of volume.
- Coinbase's reported KPIs (revenue lines, consumer/institutional volume, outlook and partial-quarter disclosures) are not included here. Build them from SEC filings, citing each figure.

## Built in this repo (small, sourced CSVs; tracked in git)

| File | Built by | Notes |
|---|---|---|
| `reported_kpis.csv` | `scripts/build_reported_kpis.py` | One row per quarter, Q1'21 to Q3'26, in USD. Revenue lines on the company's latest (restated) presentation, plus `*_first` columns as first reported. Total revenue is cross-checked against XBRL `us-gaap:Revenues` (all 23 quarters match). Legacy trading volumes, spot/derivatives/stablecoin volumes, average USDC held in Coinbase products, assets on platform. `definition_flags` lists the definition changes that apply to each quarter; `source_*` columns give the filing URLs. |
| `kpis_from_filings.csv` | `scripts/extract_filings.py` | Long format: quarter, metric, vintage (`first`/`latest`), value, source URL, filing date. Q4 = FY less 9M YTD of the same basis. |
| `disclosures.csv` | `scripts/extract_filings.py` | Partial-quarter transaction revenue and S&S outlooks: disclosure date, quarter, values, window, source URL, and `exact_text`, which the script requires to match the filing verbatim. |
| `quarterly_mapping.csv` | `scripts/build_quarterly.py` | Public daily data by quarter joined to the KPIs, with take rates and mapping ratios. |
| `partial_quarter_check.csv` | `scripts/eda_step2.py` | Transaction revenue per $ of exchange volume inside each partial-quarter window vs the full quarter. |
| `volume_spikes.csv` | `scripts/eda_spike_decay.py` | Past exchange-volume spikes and their decay. |
| `rate_state.csv` | `scripts/kalman_rate.py` | Per quarter: the transaction-revenue rate on exchange volume (bps), the window rate, and the Kalman prior / post-window / filtered moments (log bps). |
| `rate_backtest.csv` | `scripts/kalman_rate.py` | Out-of-sample forecasts of each quarter's rate from 2023Q1 (parameters re-estimated on data available at the time) and PIT values for calibration. Headline model: no window-bias term. |
| `rate_backtest_with_bias.csv` | `scripts/kalman_rate.py` | The same with the window-bias term (dropped; kept for comparison). |
| `nowcast_q4_2026_daily.csv` | `scripts/nowcast_q4.py` | One row per as-of date from Oct 1: model weights, observed exchange volume, rest-of-quarter volume and Q4 transaction revenue percentiles, rate percentiles, and the variance share of log revenue from the rate vs remaining volume. |
| `remaining_volume_alternatives.csv` | `scripts/nowcast_q4.py` | As of the last data date: the same outputs for the headline (A and C 50/50 while a crash spike is active), the score-weighted average (sensitivity, with weights), each rest-of-quarter volume model alone, the 7-day-block variant, and a rate-volume correlation of +/-0.2. |
| `rate_volume_dependence.csv` | `scripts/nowcast_q4.py` | Regression of rate surprises on volume surprises: quarterly (Kalman one-step) and inside the disclosure windows. |
| `q4_2026_total.csv` | `scripts/q4_total.py` | Q4'26 revenue by line (transaction, S&S posterior, other revenue) and total: P10/P25/P50/P75/P90 in $M, plus an other-revenue drift sensitivity. `--consensus` (USD millions, user-supplied) prints P(total > consensus); no consensus is stored. |
| `fy2027_mc.csv` | `scripts/mc_fy2027.py` | FY2027 Monte Carlo: P10/P50/P90 by line (transaction, stablecoin, S&S, other revenue, total) for each 2027 quarter and the year, $M. |
| `fy2027_layers.csv` | `scripts/mc_fy2027.py` | FY2027 total revenue P10/P50/P90 as each uncertainty layer is added, with the change in P50 and in the P10-P90 width. |
| `fy2027_btc_regimes.csv` | `scripts/mc_fy2027.py` | FY2027 total revenue: headline (unconditional year paths) and sensitivities with paths restricted by BTC price regime or volatility regime, or a longer history window. |
| `backtest_nowcast.csv` | `scripts/backtest_nowcast.py` | Point-in-time daily nowcast for each of the 12 past quarters with a disclosure window: percentiles, PIT, log error of P50, model weights, days left. |
| `backtest_calibration.csv` | `scripts/backtest_nowcast.py` | Coverage of the 50%/80% intervals, mean PIT, median error and interval width: overall, before/after the disclosure, by days left; for the headline, with point-in-time variance inflation, and for the previous version with the window-bias correction. |
| `backtest_inflation.csv` | `scripts/backtest_nowcast.py` | Point-in-time variance-inflation factor for the rest-of-quarter volume spread, by backtest quarter (estimated, not applied). |
| `spot_volume_q4_2026.csv` | `scripts/spot_volume.py` | Q4'26 consumer, institutional (= total - consumer, joint draws) and total spot trading volume (USD; P10/P25/P50/P75/P90, Q3'26 actual, Q/Q), shares of exchange volume, institutional share of total, implied consumer and institutional take rates on spot volume vs their 2021-2026 range (flag), the legacy/spot splice factors, and the consumer-total copula correlation. |
| `spot_volume_model_test.csv` | `scripts/spot_volume.py` | Point-in-time quarterly test (2023Q1+) of the consumer and total share models: log error of last-quarter share, trailing-4 share, and the local-level model with no covariate, volume change (dV), BTC realized volatility (rv), or both; `kept` marks the specification used. |
| `spot_volume_backtest.csv` | `scripts/spot_volume.py` | Daily point-in-time backtest of spot volume nowcasts, 2023Q1-2026Q3, by KPI (consumer, total, institutional) and method (model, last-quarter share, trailing-4 share): P50, PIT, log error, copula correlation used. |
| `spot_volume_backtest_summary.csv` | `scripts/spot_volume.py` | The backtest summarized by KPI, method and days left: mean and median absolute log error, RMSE, 50%/80% coverage. |
| `derived/` (ignored) | `scripts/nowcast_engine.py` and others | Caches and simulation draws (model log scores by data vintage; Q4'26 revenue, volume and rate draws). Rebuilt by the scripts. |
| `ss_check_q4_2026.csv` | `scripts/ss_check.py` | Q4'26 S&S revenue by line (stablecoin, blockchain rewards, interest and finance fees, other) and bottom-up total, the prior from past outlook surprises, and the posterior (plus a 2025-onward sensitivity): P10/P50/P90 in $M, Q3'26 actuals, P(above the outlook high end). |

`raw/` (gitignored) holds downloaded filings. Refresh scripts: `refresh_coinbase_candles.py`, `refresh_usdc.py`, `refresh_fred.py`, `fetch_edgar.py` (set `SEC_USER_AGENT` in the environment).

### Definitions and known gaps in the reported KPIs

- **Stablecoin revenue** is a separate line from Q3'22 on the restated basis; before that USDC income sat in interest income. First-reported Q3'22-Q1'23 interest income includes USDC.
- **2026 reclassification**: the 2026 10-Qs moved part of 2025 stablecoin revenue into corporate interest and other income. Q4'25 is restated from the Q1'26 deck's Financial Recap (S&S $694.5M, other income $104.0M); restated Q4'25 stablecoin revenue is derived as first-reported less the $32.9M S&S change.
- **Trading volume**: the legacy metric (spot plus stablecoin trading; rounded to $1B; Q4 = FY less 9M) was last reported for Q1'26. From Q2'26 only the decks' Crypto Spot Trading Volume (Q3'25 onward, $0.1B precision) is available. The analysis splices the two using their Q3'25-Q1'26 overlap (legacy/spot = 1.064 for consumer). For total spot volume the factor is 1.060 (legacy total / deck spot). `spot_volume.py` treats both factors as uncertain (log s.e. 0.019 consumer, 0.035 total, from the three overlap quarters) and propagates them.
- **Consumer transaction revenue** includes prediction markets (launched Dec 2025) and consumer derivatives, which are not in spot volume, so the consumer take rate on spot volume is overstated from Q4'25. Likewise institutional transaction revenue includes derivatives (Deribit, consolidated from 2025-08-14), so the institutional take rate on spot volume is overstated from Q3'25.
- **Assets on platform** were not reported for Q1-Q3'23. **Average USDC held in Coinbase products** is available from Q3'23 (deck chart, $1B precision).
- **Shareholder letters** for Q3'21, Q4'21, Q3'23, Q4'23 and Q1'24 were not retrieved by the first run of `fetch_edgar.py` (it picked an XBRL viewer page). The script now selects Ex. 99.1 by document type; re-running it fills the Q4'23 and Q1'24 partial-quarter and outlook disclosures. Revenue and volume for those quarters come from the 10-Q/10-K and are complete.

## Notes on specific data points

- **Fed funds, 2026-12-10 (3.89% -> 4.14%).** This is a policy move, not a technical effect: FRED's target range
  (DFEDTARL/DFEDTARU) moved from 3.75-4.00% to 4.00-4.25% and IORB from 3.90% to 4.15%, both effective 2026-12-10.
  The 3-month bill had already priced it (it rose from ~4.00% in late October to 4.26% by Dec 7). Month-end effects
  are visible separately and are small (SOFR 4.03% on Nov 30).
- **EUR/GBP FX** in `rates_fx_daily.parquet` ends 2026-12-04; candles after that use the last available rate.
  EUR and GBP pairs were 3.2% of exchange volume in Q3'26.
- `volume_spikes.csv` (built by `scripts/eda_spike_decay.py`): past exchange-volume spikes and their decay, used to
  calibrate the post-spike path in the Monte Carlo.
