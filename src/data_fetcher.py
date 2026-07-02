"""
data_fetcher.py
---------------
Fetches earnings call 8-K filings from SEC EDGAR Full-Text Search API
and downloads corresponding stock price data via yfinance.

Usage:
    python src/data_fetcher.py

Output:
    data/raw/filings.json      - raw SEC filing metadata
    data/raw/transcripts/      - individual transcript text files
"""

import os
import json
import time
import logging
import requests
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

RAW_DIR = Path("data/raw")
TRANSCRIPT_DIR = RAW_DIR / "transcripts"
RAW_DIR.mkdir(parents=True, exist_ok=True)
TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)

# SEC EDGAR endpoints - no API key required
EDGAR_SEARCH = "https://efts.sec.gov/LATEST/search-index"
EDGAR_FILING = "https://www.sec.gov/Archives/edgar/"

# S&P 500 sample tickers for data collection
SAMPLE_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META",
    "NVDA", "TSLA", "JPM", "JNJ", "V",
    "WMT", "PG", "MA", "UNH", "HD",
    "DIS", "NFLX", "PYPL", "INTC", "AMD",
    "CRM", "ORCL", "IBM", "QCOM", "TXN",
]

HEADERS = {
    "User-Agent": "EarningsSentimentResearch research@example.com",
    "Accept-Encoding": "gzip, deflate",
}


def search_8k_filings(ticker: str, start_date: str, end_date: str) -> list[dict]:
    """
    Query SEC EDGAR for 8-K filings (earnings releases) for a given ticker.
    Returns list of filing metadata dicts.
    """
    params = {
        "q": f'"{ticker}" "earnings" "results of operations"',
        "dateRange": "custom",
        "startdt": start_date,
        "enddt": end_date,
        "forms": "8-K",
        "_source": "period_of_report,entity_name,file_date,form_type",
    }

    try:
        resp = requests.get(EDGAR_SEARCH, params=params, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        hits = data.get("hits", {}).get("hits", [])
        log.info(f"  {ticker}: found {len(hits)} 8-K filings")
        return hits
    except Exception as e:
        log.warning(f"  {ticker}: EDGAR search failed — {e}")
        return []


def fetch_filing_text(accession_no: str, cik: str) -> str:
    """
    Fetch the text content of a specific SEC filing.
    """
    # Normalize accession number to path format
    acc_path = accession_no.replace("-", "")
    url = f"{EDGAR_FILING}{cik}/{acc_path}/{accession_no}.txt"

    try:
        resp = requests.get(url, headers=HEADERS, timeout=20)
        resp.raise_for_status()
        return resp.text[:50000]  # cap at 50k chars per filing
    except Exception:
        return ""


def fetch_stock_return(ticker: str, filing_date: str, days: int = 30) -> float | None:
    """
    Calculate N-day stock return following a filing date using yfinance.
    Returns percentage return, or None if data unavailable.
    """
    try:
        import yfinance as yf

        start = pd.to_datetime(filing_date)
        end = start + timedelta(days=days + 10)  # buffer for weekends

        df = yf.download(ticker, start=start.strftime("%Y-%m-%d"),
                         end=end.strftime("%Y-%m-%d"), progress=False)

        if df.empty or len(df) < 2:
            return None

        price_open = df["Close"].iloc[0]
        # Get price ~N trading days later
        idx = min(days, len(df) - 1)
        price_close = df["Close"].iloc[idx]

        pct_return = float((price_close - price_open) / price_open * 100)
        return round(pct_return, 4)

    except Exception as e:
        log.warning(f"  yfinance error for {ticker}: {e}")
        return None


def collect_all(
    tickers: list[str] = SAMPLE_TICKERS,
    start_date: str = "2022-01-01",
    end_date: str = "2024-06-01",
) -> pd.DataFrame:
    """
    Main collection loop. For each ticker, fetches filings and stock returns.
    Returns a DataFrame ready for feature engineering.
    """
    records = []

    for ticker in tickers:
        log.info(f"Processing {ticker}...")
        filings = search_8k_filings(ticker, start_date, end_date)

        for hit in filings[:4]:  # limit to 4 filings per ticker
            source = hit.get("_source", {})
            filing_date = source.get("file_date", "")
            entity = source.get("entity_name", ticker)

            if not filing_date:
                continue

            # Fetch filing text
            accession = hit.get("_id", "").replace(":", "-")
            cik = accession.split("-")[0] if "-" in accession else ""
            text = fetch_filing_text(accession, cik)

            # Fetch 30-day stock return
            ret_30 = fetch_stock_return(ticker, filing_date, days=30)
            ret_5 = fetch_stock_return(ticker, filing_date, days=5)

            if ret_30 is None:
                continue

            records.append({
                "ticker": ticker,
                "company": entity,
                "filing_date": filing_date,
                "transcript_text": text,
                "return_30d": ret_30,
                "return_5d": ret_5,
            })

            # Polite delay — SEC rate limit is 10 req/sec
            time.sleep(0.15)

        time.sleep(0.5)

    df = pd.DataFrame(records)
    log.info(f"Collected {len(df)} filing records across {df['ticker'].nunique()} tickers")
    return df


if __name__ == "__main__":
    df = collect_all()
    out_path = RAW_DIR / "filings_raw.csv"
    df.to_csv(out_path, index=False)
    log.info(f"Saved raw data → {out_path}")
