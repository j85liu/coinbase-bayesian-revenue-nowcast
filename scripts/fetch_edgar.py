"""Download Coinbase (CIK 1679788) earnings filings from SEC EDGAR.

For each quarter since Q1'21 this saves:
  - the 8-K (Item 2.02) shareholder letter, Exhibit 99.1
  - the 10-Q / 10-K primary document
into data/raw/edgar/ (gitignored), plus an index CSV with the source URL of each file.

SEC asks automated clients to identify themselves and to stay under 10 requests/second.
Set SEC_USER_AGENT to your own identifier; the default is a generic client name.
"""
import json
import os
import re
import time
from pathlib import Path

import pandas as pd
import requests

CIK = "1679788"
UA = os.environ.get("SEC_USER_AGENT", "coinbase-bayesian-revenue-nowcast research-script")
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "edgar"
S = requests.Session()
S.headers.update({"User-Agent": UA, "Accept-Encoding": "gzip, deflate"})


def get(url):
    time.sleep(0.15)
    r = S.get(url, timeout=60)
    r.raise_for_status()
    return r


def filings():
    base = f"https://data.sec.gov/submissions/CIK{int(CIK):010d}.json"
    d = get(base).json()
    frames = [pd.DataFrame(d["filings"]["recent"])]
    for f in d["filings"].get("files", []):
        frames.append(pd.DataFrame(get(f"https://data.sec.gov/submissions/{f['name']}").json()))
    df = pd.concat(frames, ignore_index=True)
    is_earn = df["form"].isin(["10-Q", "10-K"]) | (
        (df["form"] == "8-K") & df["items"].fillna("").str.contains("2.02") & df["items"].str.contains("9.01")
    )
    df = df[is_earn & (df["filingDate"] >= "2021-05-01")]
    return df[["accessionNumber", "filingDate", "reportDate", "form", "primaryDocument"]]


def folder_url(acc):
    return f"https://www.sec.gov/Archives/edgar/data/{CIK}/{acc.replace('-', '')}/"


def exhibit_991(acc):
    """Name of the EX-99.1 document in an 8-K, read from the filing index page's Type column."""
    html = get(folder_url(acc) + f"{acc}-index.htm").text
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", html, re.S | re.I):
        cells = [re.sub(r"<[^>]+>", "", c).strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S | re.I)]
        if len(cells) >= 4 and cells[3].upper() == "EX-99.1" and cells[2].lower().endswith((".htm", ".html")):
            return cells[2].split()[0]
    return None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for _, f in filings().iterrows():
        acc = f["accessionNumber"]
        doc = exhibit_991(acc) if f["form"] == "8-K" else f["primaryDocument"]
        if doc is None:
            print("no exhibit found", acc)
            continue
        url = folder_url(acc) + doc
        kind = "letter" if f["form"] == "8-K" else f["form"].lower()
        path = OUT / f"{f['filingDate']}_{kind}_{doc}"
        if not path.exists():
            path.write_bytes(get(url).content)
        rows.append({**f.to_dict(), "kind": kind, "document": doc, "url": url, "local_file": path.name})
        print(f["filingDate"], kind, url)
    pd.DataFrame(rows).to_csv(OUT / "index.csv", index=False)


if __name__ == "__main__":
    main()
