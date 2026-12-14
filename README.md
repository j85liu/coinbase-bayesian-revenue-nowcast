# Coinbase revenue nowcast

**As of December 12, 2026, this model puts Coinbase's Q4 2026 total revenue at about $1.43 billion (80% range $1.31–1.61
billion), roughly 18% above Q3's $1.22 billion.** Most of the increase comes from transaction revenue: Coinbase
Exchange trading volume for the quarter is tracking about $157 billion against $127 billion in Q3, helped by the
crash-driven trading spike in early December. Transaction revenue per dollar of volume is also running a little higher
(about 49 basis points vs 46.5).

> **Not investment advice.** This is an independent statistical exercise built only from public data. It may contain
> errors, and nothing here is a recommendation to buy or sell any security.

![Q4'26 transaction revenue estimate by date](reports/figures/fig8_nowcast_q4.png)

*How the estimate narrowed through the quarter. Each day it is recomputed with only the information public that day.
The Oct 29 earnings release, which disclosed about $165 million of transaction revenue for Oct 1–25, pinned down the
revenue rate; since then the range has narrowed as more of the quarter's trading volume has been observed.*

| Q4'26, $ millions | P10 | P50 | P90 | Q3'26 actual |
|---|---|---|---|---|
| Transaction revenue | 658 | 770 | 946 | 590 |
| Subscription & services | 558 | 601 | 646 | 570 |
| Other revenue | 44 | 55 | 69 | 55 |
| **Total revenue** | **1,306** | **1,430** | **1,610** | **1,216** |
| Consumer spot trading volume, $ billions | 24.6 | 30.6 | 39.7 | 23.4 |
| Institutional spot trading volume, $ billions | 120.6 | 137.3 | 164.9 | 111.1 |
| Total spot trading volume, $ billions | 147.5 | 167.9 | 202.0 | 134.5 |

P10 and P90 bound the 80% range. Spot volume P50s are +31% on Q3'26 for consumer, +24% for institutional and
+25% for total; see [Spot trading volume](#spot-trading-volume). With a consensus figure of your own, `python scripts/q4_total.py --consensus <USD millions>`
prints the probability that total revenue beats it. The repo stores no consensus.

## How it works

1. **Company disclosures are the anchors.** Every reported revenue line, trading volume and outlook since 2021 is taken
   from Coinbase's SEC filings, with the source of each number recorded. The most useful disclosures are the
   partial-quarter ones, such as "about $165 million of transaction revenue through October 25".
2. **A hidden revenue rate.** Transaction revenue divided by Coinbase Exchange trading volume (public, daily) moves slowly.
   The model treats that rate as a hidden quantity that drifts from quarter to quarter. A Kalman filter updates it with
   each quarterly result and each partial-quarter disclosure.
3. **Daily exchange volume.** Volume to date is observed directly from Coinbase's public market-data API.
4. **The rest of the quarter is simulated.** Volume for the remaining days is resampled from comparable stretches of past
   volume, adjusted for weekends. Normally the comparables are any past period. During a crash-driven spike, half of the
   draws instead come from what happened after past crash spikes, adjusted for the time of year. Revenue = rate ×
   (observed + simulated volume).
5. **Subscription & services vs the outlook.** Stablecoin revenue is estimated as USDC supply × the fed funds rate ×
   Coinbase's share (about 45%). The other lines follow their recent levels. The result is combined with the company's
   record against its own outlook ranges.

## Validation

**The revenue rate, out of sample.** Each quarter from 2023 is forecast using only earlier data. Errors are in log
percent: a positive mean means the actual came in above the forecast.

| Method | Quarters | Mean error | RMSE | Mean abs. error |
|---|---|---|---|---|
| Trailing four-quarter rate | 15 | +8.6% | 18.7% | 13.3% |
| Last quarter's rate (= Kalman before any disclosure) | 15 | +4.5% | 12.2% | 9.2% |
| Partial-quarter disclosure rate alone | 12 | +4.6% | 9.8% | 7.9% |
| Kalman after the disclosure | 12 | +5.3% | 10.0% | 7.9% |

The partial-quarter disclosures carry the information. The filter does about as well as the raw disclosure rate, and both
beat the simple rules. All the methods have tended to come in low by about 5%.

**The daily nowcast, out of sample.** The full method was rerun on every day of the 12 past quarters with a partial-quarter
disclosure (2023Q1–2026Q3), using only what was public on each date. Days within a quarter are closely related, so this
is closer to 12 independent tests than to 1,095.

| As-of dates | Days | In 50% range | In 80% range | Mean PIT | Median abs. error of P50 |
|---|---|---|---|---|---|
| All | 1,095 | 68% | 88% | 0.54 | 9.9% |
| Before the disclosure | 423 | 74% | 93% | 0.55 | 16.8% |
| After the disclosure | 672 | 65% | 85% | 0.54 | 7.4% |
| 61–91 days left | 363 | 73% | 92% | 0.58 | 17.9% |
| 31–60 days left | 360 | 67% | 94% | 0.50 | 10.7% |
| 16–30 days left | 180 | 68% | 78% | 0.51 | 4.9% |
| 1–15 days left | 180 | 62% | 81% | 0.60 | 5.1% |
| Quarter over (volume known) | 12 | 42% | 83% | 0.66 | 6.9% |

PIT is the share of simulated outcomes below the actual; a well-calibrated model averages 0.5. The ranges are, if anything,
a little wide, except once the quarter is over. At that point only the rate is uncertain, and the actual has more often
come in above the median.

**A correction that was dropped.** Partial-quarter disclosures have run about 4% below the full quarter's rate. Correcting
for that was statistically significant in sample. But the point-in-time backtest showed it made late-quarter estimates too
high:

- With 19 days left, the median error was −8.8%, and only about a third of actuals fell inside the 50% range in the last
  30 days.
- Without the correction, the error at 19 days left is +1.4% and coverage is 62–68%.

The correction was removed. Two other options were tested and not adopted. Score-based weighting of the volume models gives
the same answer as the fixed 50/50 split. Widening the simulated volume spread was not needed: fitted point-in-time, the
factor came out below 1, so the data would narrow the ranges rather than widen them.

![Backtest calibration](reports/figures/fig13_backtest.png)

## Spot trading volume

Coinbase reports consumer and institutional spot trading volume each quarter ($23.4 billion and $111.1 billion in
Q3'26, $134.5 billion in total). The model estimates consumer and total spot volume as shares of Coinbase Exchange
volume; institutional is total minus consumer.

- **Volume = share × exchange volume.** Each share is treated like the revenue rate: a hidden level that drifts from
  quarter to quarter, plus quarter-specific noise, with both noise sizes estimated from the 2021–2026 history. The
  consumer share has fallen from 0.38 in early 2021 to about 0.18–0.20. Total spot volume runs slightly above exchange
  volume (share about 1.06) because it includes trading that the public exchange tape does not show.
- **Covariates tested point-in-time.** On 2023–2026 quarters, both shares rise when exchange volume rises against the
  previous quarter. Including that change cut the consumer share's out-of-sample log error from 12.3% to 9.3% (RMSE),
  and the total share's from 4.2% to 3.9%. The total-share gain is small, and it only matches last quarter's share
  (3.9%). Bitcoin's volatility regime made both worse and was left out.
- **Same volume draws as revenue.** Both shares multiply the exchange-volume draws behind the revenue estimate
  (observed Oct 1–Dec 12 plus the simulated rest of the quarter), so all the Q4 figures move together.
- **Consumer and total are drawn jointly.** Their share errors are correlated at 0.39: that is the correlation of the
  two models' past one-quarter-ahead errors. Institutional volume is total minus consumer in each draw, and it stays
  positive in every draw (P50 82% of total spot, 82.6% in Q3'26).

Daily backtest on 2023–2026 quarters, using only what was public on each date (15 quarters). Error is the log error of
the P50.

| 19 days left (as now) | Median error | Inside 50% range | Inside 80% range |
|---|---|---|---|
| **Consumer, model** | **7.7%** | **60%** | **100%** |
| Consumer, last quarter's share | 9.6% | 40% | 60% |
| Consumer, trailing four-quarter share | 11.3% | 13% | 47% |
| **Total, model** | **6.2%** | **60%** | **87%** |
| Total, last quarter's share | 6.7% | 60% | 80% |
| Total, trailing four-quarter share | 7.7% | 47% | 73% |
| **Institutional, model** | **6.1%** | **67%** | **93%** |
| Institutional, last quarter's share | 5.9% | 53% | 73% |
| Institutional, trailing four-quarter share | 8.3% | 40% | 73% |

Across all dates with 1–30 days left, the 50% and 80% ranges held the outcome:

- consumer: 61% and 98% (the 80% range is too wide)
- total: 58% and 83%
- institutional: 63% and 87%

For consumer volume the model is more accurate late in the quarter than either simple ratio. For total and
institutional volume it is about as accurate as last quarter's share; its gain there is an honest range. Simple ratios
carry only the volume uncertainty, so their ranges are too narrow. Early in the quarter the error comes mostly from
volume not yet traded, and no method does much better than another.

**Check against revenue.** Segment transaction revenue divided by segment spot volume gives an implied take rate:

| Q4'26 implied take rate, bps | P10 | P50 | P90 | Q3'26 | 2021–Q3'26 range |
|---|---|---|---|---|---|
| Consumer | 157 | 193 | 236 | 192 | 117–239 |
| Institutional | 6.3 | 8.7 | 12.0 | 8.2 | 1.1–8.9 |

Neither P50 is outside its history, so neither is flagged. Both sit at the top of their ranges, and the institutional
P90 is above it. Spot volume does not count some of the revenue in either segment:

- consumer revenue includes prediction markets and derivatives (from Q4'25)
- institutional revenue includes derivatives (Deribit, from Q3'25)

So the rate on spot volume is overstated from those dates, and a reading above the old range is not by itself a sign of
an error.

**Caveats.**

- *Definition change (flagged).* Before Q2'26 Coinbase reported a broader trading volume (spot plus stablecoin trading,
  rounded to $1 billion). Those quarters are converted to spot using the average legacy-to-spot ratio in the three
  quarters both were reported:
  - consumer: 1.064 (1.028, 1.099, 1.065)
  - total: 1.060 (1.002, 1.132, 1.049)

  Each factor is drawn with its uncertainty (80% ranges 1.038–1.090 and 1.013–1.109) and carried through the model.
  Because the last five quarters are reported on the spot basis, setting either factor to its P10 or P90 moves the Q4
  P50 by less than $0.1 billion for consumer and about $0.5 billion for total.
- Only 15 quarters back the backtest. The shares can also shift with product launches and with institutional activity
  that the exchange tape does not see.

![Spot trading volume](reports/figures/fig14_spot_volume.png)

## FY2027

FY2027 total revenue: **P50 about $5.9 billion, 80% range $4.3–9.9 billion**. FY2025 was $7.2 billion; 2026 is
tracking about $5.3 billion. Each quarter of 2027 is simulated from the Q4'26 estimate:

- Exchange volume follows a randomly drawn year of past quarterly changes (2021 onward).
- The revenue rate drifts as a random walk.
- USDC supply growth is drawn from 2023 onward.
- The fed funds rate is held flat with a ±0.5 percentage-point band. No free futures-implied path is available; the
  three-month Treasury bill is consistent with flat.

| FY2027 total revenue, $ billions | Year paths | P10 | P50 | P90 |
|---|---|---|---|---|
| **Headline (all year paths since 2021)** | 19 | 4.3 | 5.9 | 9.9 |
| BTC bear year (BTC down more than 30%) | 6 | 4.0 | 5.2 | 6.7 |
| BTC flat year | 5 | 4.3 | 5.4 | 7.1 |
| BTC bull year (BTC up more than 30%) | 8 | 5.3 | 7.8 | 11.9 |
| Starting in high volatility (as now) | 10 | 4.1 | 5.4 | 7.1 |
| Starting in low volatility | 9 | 4.8 | 7.1 | 11.5 |

*Caution:* the history holds only a few distinct crypto cycles. The scenario rows rest on 5–10 overlapping year paths, and
the high-volatility row is mostly a replay of 2022. The range is wide because 2027 trading volume is genuinely uncertain,
and these figures describe that uncertainty rather than predict a number. Exchange volume is by far the largest driver;
the fed funds band barely matters.

![FY2027](reports/figures/fig12_fy2027.png)

## Limitations

- **Small samples:** 23 quarters of revenue, 12 partial-quarter disclosures, 6 past crash spikes.
- **The revenue rate is a stand-in.** Coinbase's transaction revenue includes consumer, institutional, derivatives and
  prediction-market activity that the public exchange tape does not show. A shift in that mix moves the rate without
  warning; the model only sees it after the fact.
- **Volume is assumed to behave like its past.** Conditions that have not happened before are not in the simulation.
- **Revenue lines are simulated independently.** In a broad rally or crash, trading revenue, staking rewards and USDC
  supply would tend to move together, so the total's range may be too narrow at the extremes.
- **Definitions change.** The 2026 reclassification of part of stablecoin revenue, the switch from total to spot trading
  volume, and new products are flagged in `data/README.md`.

## Reproduce

Python 3.11. SEC EDGAR requires a contact in the User-Agent; the fetch script reads it from the `SEC_USER_AGENT`
environment variable and never stores it.

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
export SEC_USER_AGENT="<your name or org> <contact email>"
.venv/bin/python scripts/refresh_coinbase_candles.py
.venv/bin/python scripts/refresh_usdc.py
.venv/bin/python scripts/refresh_fred.py
.venv/bin/python scripts/fetch_edgar.py
.venv/bin/python scripts/extract_filings.py
.venv/bin/python scripts/build_reported_kpis.py
.venv/bin/python scripts/build_quarterly.py
cd scripts
../.venv/bin/python eda_step2.py && ../.venv/bin/python eda_spike_decay.py
../.venv/bin/python kalman_rate.py        # Step 3: revenue rate
../.venv/bin/python nowcast_q4.py         # Step 4: daily Q4 nowcast
../.venv/bin/python ss_check.py           # Step 5: subscription & services
../.venv/bin/python q4_total.py           # Q4 total (add --consensus <USD millions> if you have one)
../.venv/bin/python spot_volume.py        # Q4 consumer, institutional and total spot volume; backtest
../.venv/bin/python mc_fy2027.py          # Step 6: FY2027
../.venv/bin/python backtest_nowcast.py   # Step 7: backtest
../.venv/bin/python build_notebook.py     # Step 8: notebooks/coinbase_revenue_nowcast.ipynb
```

The notebook `notebooks/coinbase_revenue_nowcast.ipynb` walks through every step with the tables and charts.
`data/README.md` documents each data file.

## Data sources and credits

- Coinbase Exchange public market-data API (daily candles), https://api.exchange.coinbase.com
- DefiLlama stablecoins API (USDC circulating supply), https://stablecoins.llama.fi
- FRED, Federal Reserve Bank of St. Louis (effective fed funds, 3-month Treasury bill, SOFR, EUR and GBP exchange rates),
  https://fred.stlouisfed.org
- SEC EDGAR (Coinbase Global, Inc., CIK 1679788: shareholder letters, 10-Q, 10-K, XBRL company facts),
  https://www.sec.gov/edgar
- The score-weighted model average shown as a sensitivity uses pseudo-BMA+ (Yao, Vehtari, Simpson and Gelman, 2018).

Independent work; not affiliated with or endorsed by Coinbase or any data provider. **Not investment advice.**
