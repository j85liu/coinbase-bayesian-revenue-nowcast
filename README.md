# Coinbase Bayesian revenue nowcast

Independent research estimating Coinbase's Q4 2026 revenue, and the range of outcomes for 2027. The prior comes from
the company's own disclosures; it is updated with free daily market data, and crypto-market randomness is
simulated rather than assumed away.

> **Not investment advice.** This is an independent statistical exercise built only from public data. It may
> contain errors, and nothing here is a recommendation to buy or sell any security.

## Status

- [x] Data refresh scripts (Coinbase Exchange, DefiLlama, FRED, SEC EDGAR)
- [x] Step 1: reported KPIs and disclosures from SEC filings (`data/reported_kpis.csv`, `data/disclosures.csv`)
- [x] Step 2: EDA and mappings (`reports/figures/`), including the post-spike volume decay analysis
- [x] Step 3: latent transaction-revenue rate on exchange volume (Kalman filter on quarters and partial-quarter windows), with an out-of-sample comparison against simple rules (`scripts/kalman_rate.py`)
- [x] Step 4: daily nowcast of Q4'26 transaction revenue: rate posterior x (observed + resampled rest-of-quarter exchange volume), by as-of date (`scripts/nowcast_q4.py`)
- [x] Step 5 (simple check): Q4'26 subscription & services revenue (USDC x fed funds x share, other lines by random walk) vs the company outlook (`scripts/ss_check.py`)
- [x] Step 6: FY2027 Monte Carlo (quarterly; block bootstrap of volume and USDC changes, rate random walk, fed funds band), layer-by-layer attribution and regime sensitivity (`scripts/mc_fy2027.py`)
- [x] Step 7: point-in-time backtest of the daily nowcast on the 12 past quarters with disclosures: PIT histogram and 50/80% coverage (`scripts/backtest_nowcast.py`)
- [ ] Step 8: notebook and README

## Reproduce

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
export SEC_USER_AGENT="<your name or org> <contact email>"   # SEC requires a contact identifier
.venv/bin/python scripts/fetch_edgar.py
.venv/bin/python scripts/extract_filings.py
.venv/bin/python scripts/build_reported_kpis.py
.venv/bin/python scripts/build_quarterly.py
.venv/bin/python scripts/eda_step2.py
.venv/bin/python scripts/eda_spike_decay.py
```

## Data sources

- Coinbase Exchange public market-data API (daily candles), https://api.exchange.coinbase.com
- DefiLlama stablecoins API (USDC circulating supply), https://stablecoins.llama.fi
- FRED, Federal Reserve Bank of St. Louis (DFF, DTB3, SOFR, DEXUSEU, DEXUSUK), https://fred.stlouisfed.org
- SEC EDGAR (Coinbase Global, Inc., CIK 1679788: 8-K Ex. 99.1 shareholder letters, 10-Q, 10-K, XBRL company facts), https://www.sec.gov/edgar

See `data/README.md` for the details of each file.
