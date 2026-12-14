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

P10 and P90 bound the 80% range. Consumer spot volume P50 is +31% on Q3'26 (80% range +5% to +70%); see
[Consumer spot volume](#consumer-spot-volume). With a consensus figure of your own, `python scripts/q4_total.py --consensus <USD millions>`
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

## Consumer spot volume

Coinbase reports consumer spot trading volume each quarter ($23.4 billion in Q3'26). The model estimates it as a share
of Coinbase Exchange volume:

- **Consumer volume = share × exchange volume.** The share (about 0.18–0.20 recently, 0.38 in early 2021) is treated
  like the revenue rate: a hidden level that drifts from quarter to quarter, plus quarter-specific noise, with both
  noise sizes estimated from the 2021–2026 history.
- **One covariate earned its place.** Tested point-in-time on 2023–2026 quarters, the share rises when exchange volume
  rises against the previous quarter: including that change cut the out-of-sample log error from 12.3% to 9.3% (RMSE).
  Bitcoin's volatility regime made it worse (14.7%) and was left out.
- **Same volume draws as revenue.** Q4 consumer volume = share × the exchange-volume draws behind the revenue estimate
  (observed Oct 1–Dec 12 plus the simulated rest of the quarter), so the two estimates move together.
- **Share P50 0.194** (80% range 0.164–0.229) against 0.184 in Q3'26. Exchange volume is running above Q3's pace, which
  lifts both the volume and, through the covariate, the share.

Daily backtest on 2023–2026 quarters, using only what was public on each date (15 quarters; error is the log error of the
P50):

| Method | Median error, 19 days left | Inside 50% range | Inside 80% range | Median error, all dates |
|---|---|---|---|---|
| **Model (drifting share)** | **7.9%** | **60%** | **100%** | **14.3%** |
| Last quarter's share | 9.6% | 40% | 60% | 13.8% |
| Trailing four-quarter share | 11.3% | 13% | 47% | 16.1% |

Late in the quarter the model is more accurate than either simple ratio, and its ranges are honest-to-wide: across all
dates with 1–30 days left, 64% of outcomes fell inside the 50% range and 98% inside the 80% range. Early in the quarter
the error is dominated by unknown volume, and no method does much better than another.

**Check against revenue.** Consumer transaction revenue divided by consumer spot volume implies a Q4 consumer take rate
of 193 bps (80% range 157–236), the same as Q3'26 (192 bps) and inside its 2021–2026 range of 117–239 bps. No flag.
The rate on spot volume has risen since Q4'25 partly because consumer revenue now includes prediction markets and
derivatives, which spot volume does not count.

**Caveats.**

- *Definition change (flagged).* Before Q2'26 Coinbase reported a broader consumer volume (spot plus stablecoin
  trading, rounded to $1 billion). Those quarters are converted to spot by dividing by 1.064, the average ratio in the
  three quarters both were reported (1.028, 1.099, 1.065). The factor is drawn with its uncertainty (80% range
  1.038–1.090) and carried through the model; because the last five quarters are reported on the spot basis, it moves
  the Q4 estimate by less than $0.1 billion.
- Only 15 quarters back the backtest, and the share can shift with product launches that the exchange tape does not see.

![Consumer spot volume](reports/figures/fig14_consumer_volume.png)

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
../.venv/bin/python consumer_volume.py     # Q4 consumer spot volume and its backtest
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
