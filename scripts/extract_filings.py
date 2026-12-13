"""Extract reported KPIs from the filings downloaded by fetch_edgar.py -> data/kpis_from_filings.csv.

Sources (all under data/raw/edgar/, listed with their URLs in index.csv):
  - 10-Q / 10-K revenue disaggregation note ("disaggregated by revenue source", $ thousands)
  - 10-Q / 10-K MD&A Trading Volume table ($ billions, rounded to $1B by the company)
  - Earnings decks from 2026 (Ex. 99.1): "Supplemental Trading Volume Information" and the
    "Average USDC Held in Coinbase Products" chart

Every value is kept with the filing it came from and a vintage:
  first   - the current-period column of the first filing that reports the period
  latest  - the most recent filing that reports the period (prior-year comparative columns), which
            carries the company's restatements and definition changes (e.g. stablecoin revenue split out
            of interest income in 2023; "Retail" renamed "Consumer")
Q4 values are derived as full year (10-K) minus nine months (Q3 10-Q) of the same vintage.
"""
import re
import warnings
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "edgar"

REVENUE_LABELS = [  # (regex on row label, canonical metric); first match wins
    (r"^(retail|consumer), net", "txn_consumer"),
    (r"^institutional(, net)?$", "txn_institutional"),
    (r"^other transaction revenue", "txn_other"),
    (r"^total transaction revenue", "transaction_revenue"),
    (r"^stablecoin revenue", "stablecoin_revenue"),
    (r"^(blockchain rewards|staking revenue)$", "blockchain_rewards_revenue"),
    (r"^interest (and finance fee )?income", "interest_and_finance_fee_revenue"),
    (r"^custodial fee revenue", "custodial_fee_revenue"),
    (r"^earn campaign revenue", "earn_campaign_revenue"),
    (r"^other subscription and services revenue", "other_ss_reported"),
    (r"^total subscription and services revenue", "subscription_services_revenue"),
    (r"^total net revenue", "net_revenue"),
    (r"^total other revenue", "other_revenue"),
    (r"^other revenue$", "other_revenue"),
    (r"^total revenue", "total_revenue"),
]
VOLUME_LABELS = [
    (r"^(trading volume - )?(retail|consumer)$", "consumer_trading_volume"),
    (r"^(trading volume - )?institutional$", "institutional_trading_volume"),
    (r"^(total trading volume|total)$", "total_trading_volume"),
]
NUM = re.compile(r"^\(?-?[\d,]+(\.\d+)?\)?$|^—$")


def rows(path):
    """Table rows of an HTML filing as (label, [numbers]) with blank and '$' cells dropped."""
    soup = BeautifulSoup(path.read_bytes(), "lxml")
    out = []
    for el in soup.find_all(["tr", "p", "div"]):
        if el.name != "tr":
            if el.find(["tr", "p", "div", "table"]) is None:
                out.append((el.get_text(" ", strip=True), None))  # paragraph: text, no numbers
            continue
        cells = [c.get_text(" ", strip=True) for c in el.find_all(["td", "th"])]
        cells = [c for c in cells if c and c not in ("$", "%")]
        if not cells:
            continue
        nums = []
        for c in cells[1:]:
            c = c.replace("$", "").strip()
            if NUM.match(c):
                nums.append(0.0 if c == "—" else float(c.replace(",", "").replace("(", "-").replace(")", "")))
        out.append((cells[0], nums))
    return out


def canonical(label, table):
    label = re.sub(r"\s*\(\d\)\s*$", "", label.strip()).lower()
    for pat, name in table:
        if re.search(pat, label):
            return name
    return None


def find_block(rs, start_pat, end_metric, table, max_rows=40):
    """Rows after the first TEXT/row matching start_pat, up to the row mapping to end_metric."""
    for i, (lab, _) in enumerate(rs):
        if re.search(start_pat, lab, re.I):  # try each occurrence until one is followed by the table
            block = {}
            for lab2, nums in rs[i + 1:i + 1 + max_rows]:
                m = canonical(lab2, table) if nums is not None else None
                if m and nums and m not in block:
                    block[m] = nums
                if m == end_metric and nums:
                    return block
    return {}


def column_periods(form, report_date, n):
    """Map value columns to (period label, kind) for a filing's comparison table."""
    end = pd.Timestamp(report_date)
    q = end.to_period("Q")
    if form == "10-K":
        return [(str(end.year - k), "FY") for k in range(n)]
    cols = [(str(q), "Q"), (str(q - 4), "Q")]
    if n >= 4:
        cols += [(str(q), "YTD"), (str(q - 4), "YTD")]
    return cols[:n]


def parse_financials(idx):
    recs = []
    for _, f in idx[idx["kind"].isin(["10-q", "10-k"])].iterrows():
        rs = rows(RAW / f["local_file"])
        form = f["form"]
        rev = find_block(rs, r"revenue disaggregated by|disaggregated by revenue source", "total_revenue", REVENUE_LABELS)
        vol = find_block(rs, r"^Trading Volume( \(\d\))? \(in billions\)|^Trading Volume - Retail & Institutional",
                         "total_trading_volume", VOLUME_LABELS, max_rows=6)
        for block, scale in [(rev, 1e3), (vol, 1e9)]:
            for metric, nums in block.items():
                if block is vol:  # volume tables interleave % change columns: keep the $ columns
                    nums = [nums[i] for i in ([0, 1, 3, 4] if len(nums) >= 6 else [0, 1])] if form != "10-K" else nums[:2]
                for (period, kind), v in zip(column_periods(form, f["reportDate"], len(nums)), nums):
                    recs.append(dict(period=period, kind=kind, metric=metric, value=v * scale,
                                     filing_date=f["filingDate"], form=form, source_url=f["url"]))
    return pd.DataFrame(recs)


def quarterly(fin):
    """Quarter values in two vintages.

    Q1-Q3: 'first' = earliest filing reporting the quarter, 'latest' = most recent one.
    Q4 = FY - 9M, where the 9M figure is the latest one filed on or before the FY filing, so both
    sides share one basis ('first' uses the earliest 10-K reporting the year, 'latest' the most recent).
    """
    fin = fin.sort_values("filing_date")
    out = []
    for vintage, pick in [("first", "first"), ("latest", "last")]:
        q = (fin[fin["kind"] == "Q"].groupby(["period", "metric"])
             .agg(value=("value", pick), source_url=("source_url", pick), filing_date=("filing_date", pick))
             .reset_index())
        f = fin[fin["kind"] == "FY"]
        f = f[f["filing_date"].str[:4].astype(int) <= f["period"].astype(int) + 2]  # FY from 10-Ks within 2 years
        fy = f.groupby(["period", "metric"]).agg(
            value=("value", pick), source_url=("source_url", pick), filing_date=("filing_date", pick))
        ytd = fin[(fin["kind"] == "YTD") & fin["period"].str.endswith("Q3")]
        q4 = []
        for (year, metric), r in fy.iterrows():
            nine = ytd[(ytd["period"] == f"{year}Q3") & (ytd["metric"] == metric) & (ytd["filing_date"] <= r["filing_date"])]
            if len(nine):
                n = nine.iloc[-1]
                q4.append(dict(period=f"{year}Q4", metric=metric, value=r["value"] - n["value"],
                               source_url=f"{r['source_url']} (FY) less {n['source_url']} (9M)",
                               filing_date=r["filing_date"]))
        q = pd.concat([q, pd.DataFrame(q4)], ignore_index=True)
        q["vintage"] = vintage
        out.append(q[q["period"] >= "2021Q1"])
    return pd.concat(out, ignore_index=True)



# ---------------------------------------------------------------- assets on platform, USDC, deck volumes

def text_of(path, sep=""):
    soup = BeautifulSoup(path.read_bytes(), "lxml")
    for t in soup(["script", "style"]):
        t.decompose()
    return re.sub(r"\s+", " ", soup.get_text(sep))


def parse_aop(idx):
    """Assets on Platform at period end ($): table row in most 10-Q/10-Ks, a sentence in later ones."""
    recs = []
    for _, f in idx[idx["kind"].isin(["10-q", "10-k"])].iterrows():
        end = pd.Timestamp(f["reportDate"])
        prior = end - pd.DateOffset(years=1)
        rs = rows(RAW / f["local_file"])
        hit = next(((lab, n) for lab, n in rs if n and re.match(r"^Assets on Platform", lab)), None)
        if hit:
            scale = 1e9 if "billion" in hit[0] else 1e6
            vals = [(end, hit[1][0]), (prior, hit[1][1])]
        else:
            m = re.search(r"Assets on Platform \(“AOP”\) were \$([\d.,]+) billion and \$([\d.,]+) billion", text_of(RAW / f["local_file"], " "))
            if not m:
                continue
            scale, vals = 1e9, [(end, float(m.group(1))), (prior, float(m.group(2)))]
        for d, v in vals:
            recs.append(dict(period=str(pd.Timestamp(d).to_period("Q")), kind="Q", metric="assets_on_platform",
                             value=v * scale, filing_date=f["filingDate"], form=f["form"], source_url=f["url"]))
    return pd.DataFrame(recs)


def parse_deck_q326(idx):
    """Q3'26 earnings deck: supplemental trading volume table and the average USDC chart."""
    f = idx[(idx["kind"] == "letter") & (idx["filingDate"] == "2026-10-29")].iloc[0]
    t = text_of(RAW / f["local_file"], " ")
    recs = []
    quarters = ["2025Q3", "2025Q4", "2026Q1", "2026Q2", "2026Q3"]
    sup = t[t.index("Supplemental Trading Volume Information"):][:1200]
    for label, metric in [("Consumer", "consumer_spot_volume"), ("Institutional", "institutional_spot_volume"),
                          ("Crypto Spot Trading Volume1", "spot_trading_volume"),
                          ("Crypto Derivatives Trading Volume1", "crypto_derivatives_volume"),
                          ("Other Derivatives Trading Volume1", "other_derivatives_volume"),
                          ("Stablecoin Trading Volume1", "stablecoin_trading_volume"),
                          ("Coinbase Total Trading Volume1", "coinbase_total_trading_volume")]:
        m = re.search(re.escape(label) + r" ([\d,.]+) ([\d,.]+) ([\d,.]+) ([\d,.]+) ([\d,.]+)", sup)
        for qtr, v in zip(quarters, m.groups()):
            recs.append(dict(period=qtr, metric=metric, value=float(v.replace(",", "")) * 1e9))
    m = re.search(r"((?:\$\d+ ){26})Average USDC Held in Coinbase Products \(\$B\)", t)
    nums = [float(x) for x in re.findall(r"\$(\d+)", m.group(1))]
    qs = [str(p) for p in pd.period_range("2023Q3", "2026Q3", freq="Q")]
    # The chart's slide text states "$22B Average USDC Held in Coinbase Products in Q3, or ~30% of average USDC
    # Market Cap", so the second run of 13 values is USDC held in products and the first is USDC market cap.
    assert len(nums) == 26 and nums[25] == 22
    for qtr, v in zip(qs, nums[13:]):
        recs.append(dict(period=qtr, metric="avg_usdc_in_products", value=v * 1e9))
    out = pd.DataFrame(recs)
    out["source_url"] = f["url"]
    out["filing_date"] = f["filingDate"]
    return out


# ---------------------------------------------------------------- partial-quarter and outlook disclosures
# Each entry: (letter filing date, regex that must match the filing text verbatim, text mode, fields).
# mode "prose": text joined without separators (true sentence text); "table": cells joined by spaces.
# quarter = the quarter the disclosure is about; for partial-quarter revenue, period_start..period_end.
D = []


def d(date, pattern, mode, quarter, dtype, metric, low=None, high=None, start=None, end=None, note=""):
    D.append(dict(filing_date=date, pattern=pattern, mode=mode, quarter_referenced=quarter, type=dtype,
                  metric=metric, value_low_usd=low, value_high_usd=high, period_start=start, period_end=end, note=note))


TXN, SS = "transaction_revenue", "subscription_services_revenue"
PQ, OUT, QUAL = "partial_quarter_actual", "outlook_range", "outlook_qualitative"
d("2022-05-10", r"We anticipate subscription and services revenue will be similar to modestly lower in Q2 compared to Q1", "prose", "2022Q2", QUAL, SS, note="qualitative: similar to modestly lower Q/Q")
d("2022-08-09", r"We expect Subscription and services revenue to be modestly higher in Q3 compared to Q2, primarily driven by increases in Interest Income\.", "prose", "2022Q3", QUAL, SS, note="qualitative: modestly higher Q/Q")
d("2023-02-21", r"We generated \$120 million of transaction revenue in January 2023\.", "prose", "2023Q1", PQ, TXN, 120e6, 120e6, "2023-01-01", "2023-01-31")
d("2023-02-21", r"Subscription and Services Revenue Transaction Expenses Technology and Development \+ General and Administrative Expenses Sales and Marketing Expenses Restructuring Expenses \$300 million - \$325 million", "table", "2023Q1", OUT, SS, 300e6, 325e6, note="Q1 2023 Outlook table; first value column is S&S")
d("2023-05-04", r"These market dynamics are reflected in our transaction business as we generated approximately \$110 million of total transaction revenue in April\.", "prose", "2023Q2", PQ, TXN, 110e6, 110e6, "2023-04-01", "2023-04-30")
d("2023-05-04", r"Coinbase Q2 2023 Outlook Metric Subscription and Services Revenue Transaction Expenses Technology and Development \+ General and Administrative Expenses Sales and Marketing Expenses Around \$300 million", "table", "2023Q2", OUT, SS, 300e6, 300e6, note="'Around $300 million'")
d("2023-08-03", r"We generated approximately \$110 million of total transaction revenue in July, though we continue to urge caution in extrapolating these results\.", "prose", "2023Q3", PQ, TXN, 110e6, 110e6, "2023-07-01", "2023-07-31")
d("2023-08-03", r"We expect Q3 subscription and services revenue to be at least \$300 million and Q3 transaction expenses as a percentage of net revenue to be in the mid teens\.", "prose", "2023Q3", OUT, SS, 300e6, None, note="lower bound only ('at least')")
d("2024-08-01", r"In July, we generated approximately \$210 million of total transaction revenue and expect Q3 subscription and services revenue to be within a range of \$530-\$600 million\.", "prose", "2024Q3", PQ, TXN, 210e6, 210e6, "2024-07-01", "2024-07-31")
d("2024-08-01", r"In July, we generated approximately \$210 million of total transaction revenue and expect Q3 subscription and services revenue to be within a range of \$530-\$600 million\.", "prose", "2024Q3", OUT, SS, 530e6, 600e6)
d("2024-08-01", r"COINBASE Q2 OUTLOOK \(May 2024\) Q2 ACTUALS Subscription and Services Revenue \$525 – \$600 million \$599 million", "table", "2024Q2", OUT, SS, 525e6, 600e6, note="Q2'24 outlook (May 2024) as restated in the Q2'24 letter's outlook-vs-actuals table; the Q1'24 letter itself is not in data/raw")
d("2024-10-30", r"In October, we generated approximately \$190 million of total transaction revenue, and we expect Q4 subscription and services revenue to be within a range of \$505-\$580 million\.", "prose", "2024Q4", PQ, TXN, 190e6, 190e6, "2024-10-01", "2024-10-31")
d("2024-10-30", r"In October, we generated approximately \$190 million of total transaction revenue, and we expect Q4 subscription and services revenue to be within a range of \$505-\$580 million\.", "prose", "2024Q4", OUT, SS, 505e6, 580e6)
d("2025-02-13", r"Through February 11, we have generated approximately \$750 million of transaction revenue, and we expect Q1 subscription and services revenue to be within a range of \$685-\$765 million\.", "prose", "2025Q1", PQ, TXN, 750e6, 750e6, "2025-01-01", "2025-02-11")
d("2025-02-13", r"Through February 11, we have generated approximately \$750 million of transaction revenue, and we expect Q1 subscription and services revenue to be within a range of \$685-\$765 million\.", "prose", "2025Q1", OUT, SS, 685e6, 765e6)
d("2025-05-08", r"In April, we generated approximately \$240 million of total transaction revenue\.", "prose", "2025Q2", PQ, TXN, 240e6, 240e6, "2025-04-01", "2025-04-30")
d("2025-05-08", r"We expect Q2 subscription and services revenue to be within \$600-\$680 million, as we anticipate Q/Q growth in stablecoin revenue to be more than offset by a decline in blockchain rewards revenue due to lower asset prices\.", "prose", "2025Q2", OUT, SS, 600e6, 680e6)
d("2025-07-31", r"We anticipate July transaction revenue to be approximately \$360 million\.", "prose", "2025Q3", PQ, TXN, 360e6, 360e6, "2025-07-01", "2025-07-31", note="'anticipate': July not yet closed at filing")
d("2025-07-31", r"We expect Q3 subscription and services revenue to be within \$665-\$745 million\.", "prose", "2025Q3", OUT, SS, 665e6, 745e6)
d("2025-10-30", r"We expect October transaction revenue to be approximately \$385 million\.", "prose", "2025Q4", PQ, TXN, 385e6, 385e6, "2025-10-01", "2025-10-31", note="'expect': October not yet closed at filing")
d("2025-10-30", r"We expect Q4 subscription and services revenue to be within \$710-\$790 million\.", "prose", "2025Q4", OUT, SS, 710e6, 790e6)
d("2026-02-12", r"In Q1’26, through February 10 2026, we have generated approximately \$420 million of transaction revenue\.", "prose", "2026Q1", PQ, TXN, 420e6, 420e6, "2026-01-01", "2026-02-10")
d("2026-02-12", r"We expect Q1 subscription and services revenue to be within \$550-\$630 million\.", "prose", "2026Q1", OUT, SS, 550e6, 630e6)
d("2026-05-07", r"Transaction Revenue S&S Revenue Transaction Expenses T&D \+ G&A Expenses S&M Expenses Stock-based Compensation ~\$215 million QTD Through May 5 \$565-\$645 million", "table", "2026Q2", PQ, TXN, 215e6, 215e6, "2026-04-01", "2026-05-05", note="deck outlook table; first value column is transaction revenue")
d("2026-05-07", r"Transaction Revenue S&S Revenue Transaction Expenses T&D \+ G&A Expenses S&M Expenses Stock-based Compensation ~\$215 million QTD Through May 5 \$565-\$645 million", "table", "2026Q2", OUT, SS, 565e6, 645e6, note="deck outlook table; second value column is S&S")
d("2026-07-30", r"Transaction Revenue S&S Revenue Transaction Expenses Adjusted Expenses Stock-based Compensation ~\$130M QTD Through July 26 \$500-\$580 million", "table", "2026Q3", PQ, TXN, 130e6, 130e6, "2026-07-01", "2026-07-26", note="deck outlook table; first value column is transaction revenue")
d("2026-07-30", r"Transaction Revenue S&S Revenue Transaction Expenses Adjusted Expenses Stock-based Compensation ~\$130M QTD Through July 26 \$500-\$580 million", "table", "2026Q3", OUT, SS, 500e6, 580e6, note="deck outlook table; second value column is S&S")
d("2026-10-29", r"Transaction Revenue S&S Revenue Transaction Expenses Adjusted Expenses1 Stock-based Compensation ~\$165 million QTD Through October 25 \$550-\$630 million", "table", "2026Q4", PQ, TXN, 165e6, 165e6, "2026-10-01", "2026-10-25", note="verified: Q3'26 deck outlook table; first value column is transaction revenue")
d("2026-10-29", r"Transaction Revenue S&S Revenue Transaction Expenses Adjusted Expenses1 Stock-based Compensation ~\$165 million QTD Through October 25 \$550-\$630 million", "table", "2026Q4", OUT, SS, 550e6, 630e6, note="deck outlook table; second value column is S&S")


def disclosures(idx):
    letters = idx[idx["kind"] == "letter"].set_index("filingDate")
    cache, out, missing = {}, [], []
    for e in D:
        f = letters.loc[e["filing_date"]]
        key = (f["local_file"], e["mode"])
        if key not in cache:
            cache[key] = text_of(RAW / f["local_file"], "" if e["mode"] == "prose" else " ")
        m = re.search(e["pattern"], cache[key])
        if not m:
            missing.append((e["filing_date"], e["pattern"][:60]))
            continue
        row = {k: v for k, v in e.items() if k not in ("pattern", "mode")}
        row.update(disclosure_date=e["filing_date"], source_url=f["url"], exact_text=m.group(0),
                   text_kind="sentence" if e["mode"] == "prose" else "table cells (space-joined)")
        out.append(row)
    if missing:
        raise SystemExit(f"patterns not found verbatim: {missing}")
    cols = ["disclosure_date", "quarter_referenced", "type", "metric", "value_low_usd", "value_high_usd",
            "period_start", "period_end", "source_url", "exact_text", "text_kind", "note"]
    return pd.DataFrame(out)[cols]


def build(idx):
    fin = parse_financials(idx)
    q = quarterly(fin)
    a = parse_aop(idx)
    aop = a.sort_values("filing_date").groupby("period").agg(value=("value", "last"), source_url=("source_url", "last"),
                                                            filing_date=("filing_date", "last")).reset_index()
    aop["metric"], aop["vintage"] = "assets_on_platform", "latest"
    deck = parse_deck_q326(idx)
    deck["vintage"] = "latest"
    long = pd.concat([q, aop, deck], ignore_index=True)
    long = long[long["period"].between("2021Q1", "2026Q3")]
    return long[["period", "metric", "vintage", "value", "source_url", "filing_date"]].rename(columns={"period": "quarter"})


if __name__ == "__main__":
    idx = pd.read_csv(RAW / "index.csv")
    long = build(idx)
    long.sort_values(["quarter", "metric", "vintage"]).to_csv(ROOT / "data" / "kpis_from_filings.csv", index=False)
    dis = disclosures(idx)
    dis.to_csv(ROOT / "data" / "disclosures.csv", index=False)
    print(f"kpis_from_filings.csv: {len(long)} rows; disclosures.csv: {len(dis)} rows")
