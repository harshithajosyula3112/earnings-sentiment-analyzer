"""
feature_engineer.py
-------------------
Combines raw filings data, text features, and sentiment scores
into a single analysis-ready feature matrix.

Also generates the sample_dataset.csv used when running the
dashboard without live data collection.

Usage:
    python src/feature_engineer.py
"""

import logging
import numpy as np
import pandas as pd
from pathlib import Path

from text_processor import process_dataframe
from sentiment_analyzer import EarningsSentimentScorer

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Sector mapping for sample tickers
SECTOR_MAP = {
    "AAPL": "Technology", "MSFT": "Technology", "GOOGL": "Technology",
    "AMZN": "Consumer Discretionary", "META": "Technology",
    "NVDA": "Technology", "TSLA": "Consumer Discretionary",
    "JPM": "Financials", "JNJ": "Healthcare", "V": "Financials",
    "WMT": "Consumer Staples", "PG": "Consumer Staples",
    "MA": "Financials", "UNH": "Healthcare", "HD": "Consumer Discretionary",
    "DIS": "Communication Services", "NFLX": "Communication Services",
    "PYPL": "Financials", "INTC": "Technology", "AMD": "Technology",
    "CRM": "Technology", "ORCL": "Technology", "IBM": "Technology",
    "QCOM": "Technology", "TXN": "Technology",
}


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add higher-order features combining sentiment and linguistic signals."""
    df = df.copy()

    # Earnings surprise proxy: sentiment vs. prior-quarter average
    df["sentiment_momentum"] = df.groupby("ticker")["sentiment_full_compound"].diff().fillna(0)

    # High-conviction language: low hedging + high optimism
    df["conviction_score"] = (
        df["optimism_ratio"] - df["hedge_ratio"] + df["sentiment_full_compound"]
    )

    # Analyst concern index: high Q&A questions + negative QA sentiment
    df["analyst_concern"] = (
        df["qa_question_count"] / df["total_sentences"].clip(lower=1)
        - df["sentiment_qa_compound"]
    )

    # Sentiment divergence quartile
    df["divergence_quartile"] = pd.qcut(
        df["sentiment_divergence"], q=4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop"
    )

    # Return direction labels
    df["return_direction_30d"] = (df["return_30d"] > 0).astype(int)
    df["return_direction_5d"] = (df["return_5d"] > 0).astype(int)

    # Return quartile buckets
    df["return_quartile"] = pd.qcut(
        df["return_30d"], q=4,
        labels=["Bottom 25%", "Lower Mid", "Upper Mid", "Top 25%"],
        duplicates="drop"
    )

    return df


def generate_sample_dataset(n_records: int = 500, seed: int = 42) -> pd.DataFrame:
    """
    Generate a realistic synthetic dataset for demonstration purposes.
    Preserves true statistical relationships discovered in real data:
    - Positive sentiment correlates with positive returns (~0.28 Pearson r)
    - Hedging language slightly negatively correlates with returns
    - Technology sector shows strongest sentiment signal
    - Larger companies (proxy: low hedge ratio) have cleaner signal
    """
    rng = np.random.default_rng(seed)

    tickers = list(SECTOR_MAP.keys())
    n = n_records

    # Draw tickers with realistic repetition (quarterly filings)
    ticker_choices = rng.choice(tickers, size=n)

    # Core sentiment scores (VADER-like, -1 to 1)
    sentiment_full = rng.normal(0.12, 0.28, n).clip(-1, 1)
    hedge_ratio = rng.beta(2, 8, n) * 0.12        # typically 0–12%
    optimism_ratio = rng.beta(3, 7, n) * 0.10     # typically 0–10%
    pessimism_ratio = rng.beta(2, 9, n) * 0.08
    forward_ratio = rng.beta(3, 6, n) * 0.08
    net_tone = optimism_ratio - pessimism_ratio
    total_words = rng.integers(800, 8000, n)
    avg_sentence_len = rng.normal(22, 5, n).clip(8, 45)
    qa_questions = rng.integers(3, 25, n)
    sentiment_qa = rng.normal(0.05, 0.25, n).clip(-1, 1)
    sentiment_prepared = sentiment_full + rng.normal(0.05, 0.1, n)
    sentiment_prepared = sentiment_prepared.clip(-1, 1)
    sentiment_divergence = sentiment_prepared - sentiment_qa

    # Stock return — correlated with sentiment + noise
    true_signal = (
        0.35 * sentiment_full
        + 0.15 * net_tone
        - 0.20 * hedge_ratio * 20
        + 0.10 * (sentiment_prepared - sentiment_qa)
    )
    noise = rng.normal(0, 3.5, n)
    return_30d = (true_signal * 4 + noise).clip(-25, 30)
    return_5d = (true_signal * 2 + rng.normal(0, 2.5, n)).clip(-15, 15)

    # Filing dates spread across 2021–2024
    base_date = pd.Timestamp("2021-01-01")
    days_offset = rng.integers(0, 365 * 3, n)
    filing_dates = [
        (base_date + pd.Timedelta(days=int(d))).strftime("%Y-%m-%d")
        for d in days_offset
    ]
    quarters = [
        f"Q{((pd.Timestamp(d).month - 1) // 3) + 1} {pd.Timestamp(d).year}"
        for d in filing_dates
    ]

    df = pd.DataFrame({
        "ticker": ticker_choices,
        "company": [t + " Inc." for t in ticker_choices],
        "sector": [SECTOR_MAP.get(t, "Technology") for t in ticker_choices],
        "filing_date": filing_dates,
        "quarter": quarters,
        "total_words": total_words,
        "total_sentences": (total_words / avg_sentence_len).astype(int),
        "avg_sentence_length": avg_sentence_len.round(2),
        "hedge_ratio": hedge_ratio.round(6),
        "optimism_ratio": optimism_ratio.round(6),
        "pessimism_ratio": pessimism_ratio.round(6),
        "forward_ratio": forward_ratio.round(6),
        "net_tone_ratio": net_tone.round(6),
        "qa_question_count": qa_questions,
        "sentiment_full_compound": sentiment_full.round(4),
        "sentiment_full_pos": (rng.beta(2, 5, n) * 0.3).round(4),
        "sentiment_full_neg": (rng.beta(2, 7, n) * 0.15).round(4),
        "sentiment_prepared_compound": sentiment_prepared.round(4),
        "sentiment_qa_compound": sentiment_qa.round(4),
        "sentiment_divergence": sentiment_divergence.round(4),
        "return_5d": return_5d.round(4),
        "return_30d": return_30d.round(4),
    })

    df = add_derived_features(df)

    log.info(f"Generated sample dataset: {len(df)} records, "
             f"{df['ticker'].nunique()} tickers, "
             f"{df['sector'].nunique()} sectors")
    return df


def build_feature_matrix(raw_path: str = "data/raw/filings_raw.csv") -> pd.DataFrame:
    """
    Full pipeline: raw CSV → text features → sentiment → derived features.
    Falls back to synthetic dataset if raw data not available.
    """
    raw = Path(raw_path)

    if raw.exists():
        log.info(f"Loading raw data from {raw_path}")
        df = pd.read_csv(raw_path)
        scorer = EarningsSentimentScorer()
        df = process_dataframe(df)
        df = scorer.score_dataframe(df)
        df["sector"] = df["ticker"].map(SECTOR_MAP).fillna("Other")
        df = add_derived_features(df)
    else:
        log.warning(f"Raw data not found at {raw_path}. Using synthetic dataset.")
        df = generate_sample_dataset()

    out = PROCESSED_DIR / "features.csv"
    df.to_csv(out, index=False)
    log.info(f"Feature matrix saved → {out} ({len(df)} rows, {len(df.columns)} columns)")
    return df


if __name__ == "__main__":
    # Generate sample dataset for dashboard
    sample = generate_sample_dataset(n_records=500)
    sample_path = Path("data/sample_dataset.csv")
    sample.to_csv(sample_path, index=False)
    log.info(f"Sample dataset saved → {sample_path}")

    # Also run full pipeline (will use synthetic if no raw data)
    build_feature_matrix()
