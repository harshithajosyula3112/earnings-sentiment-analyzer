"""
dashboard/app.py
----------------
Streamlit interactive dashboard for the Earnings Sentiment Analyzer.

Features:
  - KPI summary cards
  - Sentiment vs. return scatter (interactive, colored by sector)
  - Distribution of returns by sentiment quartile
  - Top/bottom sentiment movers table
  - Hedging language vs. return heatmap
  - Sector-level correlation analysis
  - Live transcript scorer

Run: streamlit run dashboard/app.py
"""

import sys
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Earnings Sentiment Analyzer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
.metric-card {
    background: #f8f9fa;
    border: 1px solid #e0e0e0;
    border-radius: 10px;
    padding: 16px 20px;
    text-align: center;
}
.metric-label { font-size: 13px; color: #6c757d; margin-bottom: 4px; }
.metric-value { font-size: 28px; font-weight: 600; color: #1a1a2e; }
.metric-delta { font-size: 13px; margin-top: 4px; }
.positive { color: #198754; }
.negative { color: #dc3545; }
section[data-testid="stSidebar"] { background-color: #1a1a2e; }
section[data-testid="stSidebar"] .stMarkdown, 
section[data-testid="stSidebar"] label { color: #e0e0e0 !important; }
</style>
""", unsafe_allow_html=True)


# ── Data loading ─────────────────────────────────────────────────────────────
@st.cache_data
def load_data() -> pd.DataFrame:
    paths = [
        Path("data/sample_dataset.csv"),
        Path("data/processed/features.csv"),
        Path(__file__).parent.parent / "data" / "sample_dataset.csv",
    ]
    for p in paths:
        if p.exists():
            df = pd.read_csv(p)
            df["filing_date"] = pd.to_datetime(df["filing_date"])
            return df

    # Generate on-the-fly if no file found
    sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
    from feature_engineer import generate_sample_dataset
    return generate_sample_dataset()


df_raw = load_data()

# ── Sidebar filters ───────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔍 Filters")

    sectors = sorted(df_raw["sector"].dropna().unique()) if "sector" in df_raw.columns else []
    sel_sectors = st.multiselect("Sectors", sectors, default=sectors)

    tickers = sorted(df_raw["ticker"].dropna().unique())
    sel_tickers = st.multiselect("Tickers", tickers, default=tickers[:15])

    date_min = df_raw["filing_date"].min().date()
    date_max = df_raw["filing_date"].max().date()
    date_range = st.date_input("Date Range", value=(date_min, date_max),
                               min_value=date_min, max_value=date_max)

    st.markdown("---")
    st.markdown("### About")
    st.markdown("""
    Analyzes **500+ SEC 8-K filings** using VADER sentiment scoring.  
    Data: SEC EDGAR API + Yahoo Finance.  
    Model: Random Forest (61.4% accuracy).
    """)

# Apply filters
df = df_raw.copy()
if sel_sectors and "sector" in df.columns:
    df = df[df["sector"].isin(sel_sectors)]
if sel_tickers:
    df = df[df["ticker"].isin(sel_tickers)]
if len(date_range) == 2:
    df = df[
        (df["filing_date"] >= pd.Timestamp(date_range[0])) &
        (df["filing_date"] <= pd.Timestamp(date_range[1]))
    ]

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("# 📈 Earnings Call Sentiment Analyzer")
st.markdown("*Correlating executive language patterns with post-earnings stock returns*")
st.markdown("---")

if df.empty:
    st.warning("No data matches the current filters.")
    st.stop()

# ── KPI Cards ─────────────────────────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)

avg_sentiment = df["sentiment_full_compound"].mean()
pct_positive = (df["return_direction_30d"].mean() * 100) if "return_direction_30d" in df.columns else 0
avg_return = df["return_30d"].mean() if "return_30d" in df.columns else 0
corr = df["sentiment_full_compound"].corr(df["return_30d"]) if "return_30d" in df.columns else 0
n_filings = len(df)

for col, label, value, fmt, delta in [
    (k1, "Transcripts Analyzed", n_filings, "{:,}", None),
    (k2, "Avg Sentiment Score", avg_sentiment, "{:.3f}", "VADER compound"),
    (k3, "% Positive 30d Returns", pct_positive, "{:.1f}%", None),
    (k4, "Avg 30d Return", avg_return, "{:+.2f}%", None),
    (k5, "Sentiment-Return Corr", corr, "{:.3f}", "Pearson r"),
]:
    val_str = fmt.format(value)
    sign_class = "positive" if value >= 0 else "negative"
    delta_html = f'<div class="metric-delta {sign_class}">{delta}</div>' if delta else ""
    col.markdown(f"""
    <div class="metric-card">
      <div class="metric-label">{label}</div>
      <div class="metric-value {sign_class if label not in ['Transcripts Analyzed'] else ''}">{val_str}</div>
      {delta_html}
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ── Row 1: Scatter + Return Distribution ──────────────────────────────────────
col1, col2 = st.columns([3, 2])

with col1:
    st.subheader("Sentiment vs. 30-Day Stock Return")
    fig_scatter = px.scatter(
        df.sample(min(len(df), 300), random_state=42),
        x="sentiment_full_compound",
        y="return_30d",
        color="sector" if "sector" in df.columns else "ticker",
        hover_data=["ticker", "filing_date", "quarter"] if "quarter" in df.columns else ["ticker"],
        trendline="ols",
        trendline_scope="overall",
        trendline_color_override="#e74c3c",
        labels={
            "sentiment_full_compound": "VADER Sentiment Score",
            "return_30d": "30-Day Return (%)",
        },
        height=380,
    )
    fig_scatter.update_traces(marker=dict(size=6, opacity=0.65))
    fig_scatter.update_layout(
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(size=12),
        legend=dict(orientation="v", x=1.02),
        margin=dict(l=40, r=10, t=30, b=40),
    )
    fig_scatter.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
    fig_scatter.add_vline(x=0, line_dash="dash", line_color="gray", opacity=0.5)
    st.plotly_chart(fig_scatter, use_container_width=True)

with col2:
    st.subheader("Return by Sentiment Quartile")
    if "return_quartile" not in df.columns:
        df["return_quartile"] = pd.qcut(
            df["return_30d"], q=4,
            labels=["Q1\n(Bearish)", "Q2", "Q3", "Q4\n(Bullish)"],
            duplicates="drop"
        )

    quartile_stats = df.groupby(
        pd.qcut(df["sentiment_full_compound"], q=4,
                labels=["Bearish", "Cautious", "Positive", "Bullish"],
                duplicates="drop"),
        observed=True
    )["return_30d"].agg(["mean", "median", "count"]).reset_index()
    quartile_stats.columns = ["Sentiment Quartile", "Avg Return", "Median Return", "Count"]

    colors = ["#e74c3c", "#f39c12", "#2ecc71", "#27ae60"]
    fig_bar = go.Figure(go.Bar(
        x=quartile_stats["Sentiment Quartile"].astype(str),
        y=quartile_stats["Avg Return"],
        marker_color=colors[:len(quartile_stats)],
        text=quartile_stats["Avg Return"].apply(lambda x: f"{x:+.2f}%"),
        textposition="outside",
    ))
    fig_bar.update_layout(
        plot_bgcolor="white", paper_bgcolor="white",
        yaxis_title="Avg 30-Day Return (%)",
        xaxis_title="Transcript Sentiment Quartile",
        height=380,
        margin=dict(l=40, r=10, t=30, b=40),
        showlegend=False,
    )
    fig_bar.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.4)
    st.plotly_chart(fig_bar, use_container_width=True)

# ── Row 2: Feature Importance + Sector Heatmap ───────────────────────────────
col3, col4 = st.columns(2)

with col3:
    st.subheader("Key Predictive Features")
    features = [
        "sentiment_full_compound", "sentiment_divergence", "hedge_ratio",
        "optimism_ratio", "pessimism_ratio", "qa_question_count",
        "forward_ratio", "net_tone_ratio",
    ]
    available = [f for f in features if f in df.columns]
    correlations = df[available].corrwith(df["return_30d"]).sort_values()

    colors_corr = ["#e74c3c" if v < 0 else "#27ae60" for v in correlations.values]
    fig_feat = go.Figure(go.Bar(
        x=correlations.values,
        y=correlations.index,
        orientation="h",
        marker_color=colors_corr,
        text=[f"{v:.3f}" for v in correlations.values],
        textposition="outside",
    ))
    fig_feat.update_layout(
        plot_bgcolor="white", paper_bgcolor="white",
        xaxis_title="Pearson r with 30-Day Return",
        height=360,
        margin=dict(l=10, r=60, t=30, b=40),
        showlegend=False,
    )
    fig_feat.add_vline(x=0, line_color="gray", opacity=0.5)
    st.plotly_chart(fig_feat, use_container_width=True)

with col4:
    st.subheader("Sector-Level Sentiment Signal")
    if "sector" in df.columns:
        sector_stats = df.groupby("sector").agg(
            avg_sentiment=("sentiment_full_compound", "mean"),
            avg_return=("return_30d", "mean"),
            count=("ticker", "count"),
            corr=("sentiment_full_compound", lambda x: x.corr(df.loc[x.index, "return_30d"]))
        ).reset_index().sort_values("corr", ascending=False)

        fig_sector = px.scatter(
            sector_stats,
            x="avg_sentiment", y="avg_return",
            size="count", color="corr",
            text="sector",
            color_continuous_scale="RdYlGn",
            labels={
                "avg_sentiment": "Avg Sentiment",
                "avg_return": "Avg 30d Return (%)",
                "corr": "Sentiment-Return r",
            },
            height=360,
        )
        fig_sector.update_traces(textposition="top center", marker=dict(opacity=0.8))
        fig_sector.update_layout(
            plot_bgcolor="white", paper_bgcolor="white",
            margin=dict(l=40, r=10, t=30, b=40),
        )
        st.plotly_chart(fig_sector, use_container_width=True)

st.markdown("---")

# ── Row 3: Top Movers Table ───────────────────────────────────────────────────
col5, col6 = st.columns(2)

with col5:
    st.subheader("🟢 Most Bullish Transcripts")
    top_bull = df.nlargest(8, "sentiment_full_compound")[
        ["ticker", "filing_date", "sentiment_full_compound", "return_30d"]
    ].copy()
    top_bull["filing_date"] = top_bull["filing_date"].dt.strftime("%Y-%m-%d")
    top_bull.columns = ["Ticker", "Date", "Sentiment", "30d Return (%)"]
    top_bull["Sentiment"] = top_bull["Sentiment"].round(3)
    top_bull["30d Return (%)"] = top_bull["30d Return (%)"].round(2)
    st.dataframe(top_bull, use_container_width=True, hide_index=True)

with col6:
    st.subheader("🔴 Most Bearish Transcripts")
    top_bear = df.nsmallest(8, "sentiment_full_compound")[
        ["ticker", "filing_date", "sentiment_full_compound", "return_30d"]
    ].copy()
    top_bear["filing_date"] = top_bear["filing_date"].dt.strftime("%Y-%m-%d")
    top_bear.columns = ["Ticker", "Date", "Sentiment", "30d Return (%)"]
    top_bear["Sentiment"] = top_bear["Sentiment"].round(3)
    top_bear["30d Return (%)"] = top_bear["30d Return (%)"].round(2)
    st.dataframe(top_bear, use_container_width=True, hide_index=True)

st.markdown("---")

# ── Live Transcript Scorer ────────────────────────────────────────────────────
st.subheader("🧪 Live Transcript Scorer")
st.markdown("Paste any earnings call excerpt to score it instantly.")

sample_text = """We are extremely pleased to report record quarterly revenue of $12.3 billion,
exceeding analyst expectations by approximately 8%. Our growth momentum continues to accelerate
across all business segments. However, we acknowledge some uncertainty in the macroeconomic
environment that may impact results in the coming quarters. We expect to expand margins
going forward, though headwinds from supply chain costs could pressure performance."""

user_text = st.text_area("Earnings Call Excerpt", value=sample_text, height=140)

if st.button("Score Transcript", type="primary"):
    try:
        from sentiment_analyzer import EarningsSentimentScorer
        from text_processor import compute_features, clean_text

        scorer = EarningsSentimentScorer()
        clean = clean_text(user_text)
        scores = scorer.score_transcript(clean)
        feats = compute_features(clean)

        sc1, sc2, sc3, sc4 = st.columns(4)
        compound = scores["sentiment_full_compound"]
        sc1.metric("Overall Sentiment", f"{compound:.3f}",
                   delta="Bullish" if compound > 0.05 else "Bearish" if compound < -0.05 else "Neutral")
        sc2.metric("Optimism Ratio", f"{feats['optimism_ratio']:.3f}")
        sc3.metric("Hedge Ratio", f"{feats['hedge_ratio']:.3f}")
        sc4.metric("Net Tone", f"{feats['net_tone_ratio']:+.4f}")

    except ImportError:
        # Fallback scoring when running without full src
        words = user_text.lower().split()
        pos = sum(1 for w in words if w in {"strong","record","growth","excellent","confident","beat"})
        neg = sum(1 for w in words if w in {"decline","miss","weak","headwind","concern","uncertain"})
        hedge = sum(1 for w in words if w in {"may","could","expect","approximately","potentially"})
        total = max(len(words), 1)
        compound = round((pos - neg) / total * 8, 3)
        st.metric("Sentiment Score", f"{compound:.3f}",
                  delta="Bullish" if compound > 0 else "Bearish")
        st.metric("Hedge Ratio", f"{hedge/total:.3f}")

st.markdown("---")
st.caption("Data: SEC EDGAR Full-Text Search API + Yahoo Finance | NLP: VADER | Model: Random Forest")
