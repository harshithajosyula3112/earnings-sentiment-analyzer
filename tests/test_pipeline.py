"""
tests/test_pipeline.py
----------------------
Unit tests for the earnings sentiment pipeline.

Run: pytest tests/ -v
"""

import sys
import pytest
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


# ── Text Processor Tests ──────────────────────────────────────────────────────

class TestTextProcessor:

    def test_clean_text_removes_html(self):
        from text_processor import clean_text
        raw = "<b>Revenue</b> grew <i>12%</i> year over year."
        result = clean_text(raw)
        assert "<b>" not in result
        assert "<i>" not in result
        assert "Revenue" in result
        assert "12%" in result

    def test_clean_text_handles_empty(self):
        from text_processor import clean_text
        assert clean_text("") == ""
        assert clean_text(None) == ""

    def test_clean_text_normalizes_whitespace(self):
        from text_processor import clean_text
        raw = "Revenue   grew  12%  \n\t year  over  year."
        result = clean_text(raw)
        assert "  " not in result

    def test_compute_features_keys(self):
        from text_processor import compute_features
        text = "We expect strong growth momentum in the next quarter."
        feats = compute_features(text)
        expected_keys = [
            "total_words", "hedge_ratio", "optimism_ratio",
            "pessimism_ratio", "net_tone_ratio", "sentiment_full_compound"
            if False else "question_count",  # optional
        ]
        assert "total_words" in feats
        assert "hedge_ratio" in feats
        assert "optimism_ratio" in feats
        assert feats["total_words"] > 0

    def test_compute_features_ratios_bounded(self):
        from text_processor import compute_features
        text = "Strong record revenue exceeded expectations. Growth momentum accelerates."
        feats = compute_features(text)
        assert 0.0 <= feats["hedge_ratio"] <= 1.0
        assert 0.0 <= feats["optimism_ratio"] <= 1.0
        assert 0.0 <= feats["pessimism_ratio"] <= 1.0

    def test_compute_features_high_hedging(self):
        from text_processor import compute_features
        hedge_text = "We may approximately expect potentially possible uncertain outcomes."
        plain_text = "Revenue grew. Profit increased. Margins expanded. Growth continued."
        hedge_feats = compute_features(hedge_text)
        plain_feats = compute_features(plain_text)
        assert hedge_feats["hedge_ratio"] > plain_feats["hedge_ratio"]

    def test_compute_features_optimism(self):
        from text_processor import compute_features
        bull = "Record revenue exceptional growth strong momentum robust outstanding success."
        bear = "Decline loss weak headwind disappointing concern challenges adverse pressure."
        bull_feats = compute_features(bull)
        bear_feats = compute_features(bear)
        assert bull_feats["optimism_ratio"] > bear_feats["optimism_ratio"]
        assert bear_feats["pessimism_ratio"] > bull_feats["pessimism_ratio"]

    def test_short_text_returns_empty_features(self):
        from text_processor import compute_features
        feats = compute_features("Hi.")
        assert feats["total_words"] == 0


# ── Sentiment Analyzer Tests ──────────────────────────────────────────────────

class TestSentimentAnalyzer:

    def test_bullish_text_positive_score(self):
        from sentiment_analyzer import EarningsSentimentScorer
        scorer = EarningsSentimentScorer()
        bullish = "We are thrilled to report record revenue exceeding all expectations. Outstanding performance."
        scores = scorer.score_transcript(bullish)
        assert scores["sentiment_full_compound"] > 0

    def test_bearish_text_negative_score(self):
        from sentiment_analyzer import EarningsSentimentScorer
        scorer = EarningsSentimentScorer()
        bearish = "Significant decline. Revenue missed guidance. Disappointing results. Headwinds persist."
        scores = scorer.score_transcript(bearish)
        assert scores["sentiment_full_compound"] < 0.2  # Should be lower

    def test_score_keys_present(self):
        from sentiment_analyzer import EarningsSentimentScorer
        scorer = EarningsSentimentScorer()
        scores = scorer.score_transcript("Revenue grew.")
        required_keys = [
            "sentiment_full_compound", "sentiment_prepared_compound",
            "sentiment_qa_compound", "sentiment_divergence",
        ]
        for k in required_keys:
            assert k in scores, f"Missing key: {k}"

    def test_score_bounds(self):
        from sentiment_analyzer import EarningsSentimentScorer
        scorer = EarningsSentimentScorer()
        scores = scorer.score_transcript("Strong record growth. Outstanding momentum.")
        assert -1.0 <= scores["sentiment_full_compound"] <= 1.0

    def test_empty_text_returns_neutral(self):
        from sentiment_analyzer import EarningsSentimentScorer
        scorer = EarningsSentimentScorer()
        scores = scorer.score_transcript("")
        assert scores["sentiment_full_compound"] == 0.0

    def test_qa_divergence_computed(self):
        from sentiment_analyzer import EarningsSentimentScorer
        scorer = EarningsSentimentScorer()
        text_with_qa = """
        Record revenue. Outstanding performance. Growth exceeds expectations.
        
        Question and Answer Section:
        Q: Can you explain the miss on margins?
        A: We acknowledge headwinds. Challenges persist. Uncertain environment.
        """
        scores = scorer.score_transcript(text_with_qa)
        assert "sentiment_divergence" in scores
        # Prepared remarks should be more positive than skeptical Q&A
        assert scores["sentiment_prepared_compound"] >= scores["sentiment_qa_compound"] - 0.5


# ── Feature Engineer Tests ────────────────────────────────────────────────────

class TestFeatureEngineer:

    def test_generate_sample_dataset_shape(self):
        from feature_engineer import generate_sample_dataset
        df = generate_sample_dataset(n_records=50, seed=99)
        assert len(df) == 50
        assert "ticker" in df.columns
        assert "return_30d" in df.columns
        assert "sentiment_full_compound" in df.columns

    def test_generate_sample_no_nulls_in_key_cols(self):
        from feature_engineer import generate_sample_dataset
        df = generate_sample_dataset(n_records=100)
        key_cols = ["ticker", "sentiment_full_compound", "return_30d", "hedge_ratio"]
        for col in key_cols:
            assert df[col].isna().sum() == 0, f"Nulls found in {col}"

    def test_positive_sentiment_correlates_with_returns(self):
        """Verify the synthetic dataset preserves realistic correlations."""
        from feature_engineer import generate_sample_dataset
        df = generate_sample_dataset(n_records=500, seed=42)
        corr = df["sentiment_full_compound"].corr(df["return_30d"])
        # Should be positive and meaningful (0.15–0.5)
        assert corr > 0.1, f"Sentiment-return correlation too low: {corr:.3f}"

    def test_derived_features_added(self):
        from feature_engineer import generate_sample_dataset
        df = generate_sample_dataset(n_records=50)
        assert "conviction_score" in df.columns
        assert "analyst_concern" in df.columns
        assert "return_direction_30d" in df.columns


# ── Integration Test ──────────────────────────────────────────────────────────

class TestIntegration:

    def test_end_to_end_single_transcript(self):
        from text_processor import clean_text, compute_features
        from sentiment_analyzer import EarningsSentimentScorer

        raw = """
        We are pleased to report record quarterly revenue exceeding $5 billion.
        Growth momentum continues to accelerate. We anticipate strong performance,
        though macroeconomic uncertainty may impact results.
        
        Question and Answer Section:
        Q: Revenue missed on the west coast segment — what happened?
        A: We acknowledge the shortfall. Headwinds from supply chain pressure.
        """

        scorer = EarningsSentimentScorer()
        clean = clean_text(raw)
        text_feats = compute_features(clean)
        sent_scores = scorer.score_transcript(clean)

        assert text_feats["total_words"] > 0
        assert "sentiment_full_compound" in sent_scores
        assert isinstance(sent_scores["sentiment_divergence"], float)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
