"""
text_processor.py
-----------------
Cleans raw earnings call text and extracts linguistic features:
  - Word counts, sentence counts
  - Hedging / uncertainty language ratio
  - Forward-looking statement ratio
  - Executive optimism / pessimism word counts
  - Readability proxy (avg sentence length)
  - Question density (analyst Q&A section)
"""

import re
import string
import logging
import numpy as np
import pandas as pd
from pathlib import Path

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Vocabulary lists (domain-specific financial language)
# ---------------------------------------------------------------------------

HEDGE_WORDS = {
    "approximately", "estimate", "expect", "believe", "anticipate",
    "intend", "plan", "may", "might", "could", "should", "would",
    "potentially", "likely", "unlikely", "uncertain", "uncertainty",
    "possible", "possibly", "assume", "assumption", "projection",
    "projected", "forecast", "forecasted", "guidance", "outlook",
    "subject to", "risk", "risks", "challenge", "challenges",
}

OPTIMISM_WORDS = {
    "growth", "strong", "record", "exceed", "outperform", "momentum",
    "accelerate", "expand", "opportunity", "confident", "optimistic",
    "robust", "solid", "outstanding", "exceptional", "breakthrough",
    "innovation", "leadership", "advantage", "increase", "gain",
    "improved", "improvement", "positive", "success", "succeed",
}

PESSIMISM_WORDS = {
    "decline", "decrease", "loss", "losses", "weak", "difficult",
    "headwind", "headwinds", "pressure", "pressures", "disappoint",
    "disappointing", "concern", "concerns", "challenging", "adverse",
    "slower", "slowdown", "softness", "uncertainty", "volatile",
    "volatility", "risk", "miss", "below", "shortfall",
}

FORWARD_WORDS = {
    "will", "expect", "anticipate", "plan", "intend", "next quarter",
    "next year", "going forward", "future", "upcoming", "pipeline",
    "outlook", "guidance", "target", "goal", "objective",
}


def clean_text(text: str) -> str:
    """Remove HTML, special chars, normalize whitespace."""
    if not isinstance(text, str) or not text.strip():
        return ""

    # Strip XML/HTML tags
    text = re.sub(r"<[^>]+>", " ", text)
    # Remove SEC EDGAR header boilerplate
    text = re.sub(r"SECURITIES AND EXCHANGE COMMISSION.*?FORM 8-K", " ", text, flags=re.DOTALL | re.IGNORECASE)
    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()
    # Remove non-printable characters
    text = "".join(ch for ch in text if ch.isprintable())
    return text


def tokenize(text: str) -> list[str]:
    """Lowercase word tokenization, removing punctuation."""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text.split()


def extract_qa_section(text: str) -> str:
    """
    Isolate the Q&A portion of an earnings call (analyst questions
    signal market concern — separate from management prepared remarks).
    """
    patterns = [
        r"(?i)question[- ]and[- ]answer",
        r"(?i)q&a",
        r"(?i)open.*?for questions",
        r"(?i)we will now take questions",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return text[match.start():]
    return ""


def compute_features(text: str) -> dict:
    """
    Given a cleaned transcript string, return a feature dict.
    All features are ratio-based (robust to transcript length variation).
    """
    if not text or len(text) < 20:
        return _empty_features()

    tokens = tokenize(text)
    total_words = len(tokens)

    if total_words == 0:
        return _empty_features()

    token_set = set(tokens)
    sentences = re.split(r"[.!?]+", text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
    total_sentences = max(len(sentences), 1)

    # Word-category ratios
    hedge_count = sum(1 for t in tokens if t in HEDGE_WORDS)
    optimism_count = sum(1 for t in tokens if t in OPTIMISM_WORDS)
    pessimism_count = sum(1 for t in tokens if t in PESSIMISM_WORDS)
    forward_count = sum(1 for t in tokens if t in FORWARD_WORDS)

    # Q&A density — questions signal analyst skepticism
    qa_section = extract_qa_section(text)
    question_count = text.count("?")
    qa_question_count = qa_section.count("?") if qa_section else 0

    # Readability proxy
    avg_sentence_len = total_words / total_sentences
    avg_word_len = np.mean([len(t) for t in tokens]) if tokens else 0

    # Net sentiment ratio (optimism minus pessimism, normalized)
    net_tone = (optimism_count - pessimism_count) / total_words

    return {
        "total_words": total_words,
        "total_sentences": total_sentences,
        "hedge_ratio": round(hedge_count / total_words, 6),
        "optimism_ratio": round(optimism_count / total_words, 6),
        "pessimism_ratio": round(pessimism_count / total_words, 6),
        "forward_ratio": round(forward_count / total_words, 6),
        "net_tone_ratio": round(net_tone, 6),
        "question_count": question_count,
        "qa_question_count": qa_question_count,
        "avg_sentence_length": round(avg_sentence_len, 2),
        "avg_word_length": round(avg_word_len, 2),
        "unique_word_ratio": round(len(token_set) / total_words, 4),
    }


def _empty_features() -> dict:
    return {
        "total_words": 0, "total_sentences": 0,
        "hedge_ratio": 0.0, "optimism_ratio": 0.0,
        "pessimism_ratio": 0.0, "forward_ratio": 0.0,
        "net_tone_ratio": 0.0, "question_count": 0,
        "qa_question_count": 0, "avg_sentence_length": 0.0,
        "avg_word_length": 0.0, "unique_word_ratio": 0.0,
    }


def process_dataframe(df: pd.DataFrame, text_col: str = "transcript_text") -> pd.DataFrame:
    """
    Apply text cleaning + feature extraction to every row in a DataFrame.
    Adds feature columns alongside original data.
    """
    log.info(f"Extracting text features from {len(df)} rows...")

    df = df.copy()
    df[text_col] = df[text_col].fillna("").apply(clean_text)

    features = df[text_col].apply(compute_features).apply(pd.Series)
    df = pd.concat([df, features], axis=1)

    log.info(f"Feature extraction complete. Columns: {list(features.columns)}")
    return df


if __name__ == "__main__":
    # Smoke test
    sample = """
    We are pleased to report record revenue for the quarter. Our growth momentum
    continues to accelerate across all business segments. We anticipate strong
    performance in the next quarter, although we acknowledge some uncertainty
    in the macroeconomic environment. Guidance for full year remains approximately
    $4.2 billion, subject to market conditions. We expect to expand our margins
    going forward, though headwinds from input costs may pressure results.
    """
    feats = compute_features(clean_text(sample))
    for k, v in feats.items():
        print(f"  {k}: {v}")
