"""
sentiment_analyzer.py
---------------------
Applies VADER sentiment analysis to earnings call transcripts.
VADER is specifically calibrated for financial/social text and runs
locally — no API key or GPU required.

We score three text segments separately:
  1. Full transcript
  2. Management prepared remarks (pre-Q&A)
  3. Q&A section only

This gives richer signal than a single document score.
"""

import re
import logging
import pandas as pd
import numpy as np

log = logging.getLogger(__name__)

try:
    from nltk.sentiment.vader import SentimentIntensityAnalyzer
    import nltk
    nltk.download("vader_lexicon", quiet=True)
    nltk.download("punkt", quiet=True)
    VADER_AVAILABLE = True
except ImportError:
    VADER_AVAILABLE = False
    log.warning("nltk not available — using fallback word-count sentiment")


class EarningsSentimentScorer:
    """
    Scores earnings call transcripts with VADER sentiment.
    Falls back to simple word-count method if nltk unavailable.
    """

    def __init__(self):
        if VADER_AVAILABLE:
            self.sia = SentimentIntensityAnalyzer()
            # Augment VADER lexicon with finance-specific terms
            self._add_finance_lexicon()
            log.info("VADER sentiment analyzer initialized")
        else:
            self.sia = None
            log.warning("Using fallback sentiment (install nltk for better accuracy)")

    def _add_finance_lexicon(self):
        """Extend VADER with financial vocabulary."""
        finance_lexicon = {
            # Strong positives
            "record": 2.5, "beat": 2.0, "outperform": 2.5, "accelerate": 1.8,
            "breakthrough": 2.0, "exceptional": 2.2, "momentum": 1.5,
            "robust": 1.8, "exceeded": 2.0, "raised": 1.5, "upgrade": 1.8,
            # Strong negatives
            "miss": -2.0, "shortfall": -2.5, "headwind": -1.8, "headwinds": -2.0,
            "downgrade": -2.0, "writedown": -2.5, "impairment": -2.2,
            "restructuring": -1.5, "layoff": -2.0, "layoffs": -2.0,
            "softness": -1.5, "deterioration": -2.2, "deceleration": -1.8,
            # Neutralize over-scored common words
            "guidance": 0.0, "quarter": 0.0, "revenue": 0.0,
        }
        self.sia.lexicon.update(finance_lexicon)

    def score_text(self, text: str) -> dict:
        """Return VADER compound, pos, neu, neg scores for a text block."""
        if not text or len(text.strip()) < 20:
            return {"compound": 0.0, "pos": 0.0, "neu": 1.0, "neg": 0.0}

        if self.sia:
            return self.sia.polarity_scores(text)
        else:
            return self._fallback_score(text)

    def _fallback_score(self, text: str) -> dict:
        """Simple ratio-based fallback when VADER unavailable."""
        pos_words = {"strong", "growth", "record", "excellent", "positive", "gain"}
        neg_words = {"decline", "loss", "weak", "miss", "disappointing", "concern"}
        tokens = text.lower().split()
        pos = sum(1 for t in tokens if t in pos_words)
        neg = sum(1 for t in tokens if t in neg_words)
        total = max(len(tokens), 1)
        compound = (pos - neg) / total * 10
        compound = max(-1.0, min(1.0, compound))
        return {"compound": compound, "pos": pos/total, "neu": 1-(pos+neg)/total, "neg": neg/total}

    def score_transcript(self, text: str) -> dict:
        """
        Score transcript in three segments: full, prepared remarks, Q&A.
        Returns a flat dict of all sentiment features.
        """
        # Split prepared remarks from Q&A
        qa_pattern = re.search(
            r"(?i)(question[- ]and[- ]answer|q&a|open.*?for questions|we will now take questions)",
            text
        )

        if qa_pattern:
            prepared = text[:qa_pattern.start()]
            qa = text[qa_pattern.start():]
        else:
            prepared = text
            qa = ""

        full_scores = self.score_text(text)
        prepared_scores = self.score_text(prepared)
        qa_scores = self.score_text(qa) if qa else {"compound": 0.0, "pos": 0.0, "neu": 1.0, "neg": 0.0}

        return {
            "sentiment_full_compound": round(full_scores["compound"], 4),
            "sentiment_full_pos": round(full_scores["pos"], 4),
            "sentiment_full_neg": round(full_scores["neg"], 4),
            "sentiment_prepared_compound": round(prepared_scores["compound"], 4),
            "sentiment_prepared_pos": round(prepared_scores["pos"], 4),
            "sentiment_prepared_neg": round(prepared_scores["neg"], 4),
            "sentiment_qa_compound": round(qa_scores["compound"], 4),
            "sentiment_qa_pos": round(qa_scores["pos"], 4),
            "sentiment_qa_neg": round(qa_scores["neg"], 4),
            # Divergence between management tone and analyst Q&A tone
            "sentiment_divergence": round(
                prepared_scores["compound"] - qa_scores["compound"], 4
            ),
        }

    def score_dataframe(self, df: pd.DataFrame, text_col: str = "transcript_text") -> pd.DataFrame:
        """Apply sentiment scoring to every row in a DataFrame."""
        log.info(f"Scoring sentiment for {len(df)} transcripts...")
        df = df.copy()
        sentiment_features = df[text_col].apply(self.score_transcript).apply(pd.Series)
        df = pd.concat([df, sentiment_features], axis=1)
        log.info("Sentiment scoring complete")
        return df


if __name__ == "__main__":
    scorer = EarningsSentimentScorer()

    bullish = """
    We delivered record revenue this quarter, exceeding all expectations.
    Our growth momentum is strong and we are raising full-year guidance.
    We are confident in our ability to outperform in the coming year.

    Question and Answer Section:
    Q: Can you walk us through the margin expansion drivers?
    A: Absolutely, we saw exceptional operating leverage across all segments.
    """

    bearish = """
    This quarter presented significant headwinds. Revenue declined below guidance
    due to softness in our core markets. We are concerned about macroeconomic
    pressures that may continue to weigh on results.

    Question and Answer Section:
    Q: Can you explain the miss versus guidance?
    A: We acknowledge the shortfall. Restructuring charges impacted results.
    """

    for label, text in [("BULLISH", bullish), ("BEARISH", bearish)]:
        scores = scorer.score_transcript(text)
        print(f"\n{label}:")
        for k, v in scores.items():
            print(f"  {k}: {v}")
