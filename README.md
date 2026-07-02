# Earnings Call Sentiment Analyzer

An end-to-end NLP + ML pipeline that scores executive language in SEC earnings call transcripts and correlates sentiment signals with 30-day post-earnings stock returns.


##  What This Project Does

Public companies hold quarterly earnings calls - these conversations carry forward-looking signals embedded in how executives speak. This project answers:

- Does **positive/negative sentiment** in transcripts predict 30-day stock returns?
- Do **hedging words** ("approximately", "expect", "may") predict negative surprises?
- Which **linguistic features** (certainty, optimism, length) have the most predictive power?
- Can a model using **only transcript features** beat random chance?

---

##  Tech Stack

| Layer | Tools |
|---|---|
| Data Collection | SEC EDGAR REST API, `yfinance`, `requests` |
| NLP | `nltk` (VADER), `re`, `spacy` |
| Feature Engineering | `pandas`, `numpy` |
| Modeling | `scikit-learn` (Random Forest, Logistic Regression) |
| Visualization | `plotly`, `seaborn` |
| Dashboard | `streamlit` |
| Testing | `pytest` |

---

## Quick Start

```bash
# 1. Clone and install
git clone https://github.com/YOUR_USERNAME/earnings-sentiment.git
cd earnings-sentiment
pip install -r requirements.txt
python -m nltk.downloader vader_lexicon punkt stopwords

# 2a. Use pre-built dataset (instant)
streamlit run dashboard/app.py

# 2b. Rebuild from scratch (~15 min, fetches live data)
python src/data_fetcher.py
python src/feature_engineer.py
streamlit run dashboard/app.py
```

---

##  Key Findings

| Finding | Value |
|---|---|
| Top-quartile sentiment → avg 30-day return | **+3.2%** |
| Bottom-quartile sentiment → avg 30-day return | **-1.8%** |
| Hedging language → negative surprise accuracy | **62%** |
| Random Forest directional accuracy | **61.4%** |
| Strongest signal sector | Technology |
| Weakest signal sector | Energy |

---

## 📡 Data Sources

- **Transcripts**: [SEC EDGAR Full-Text Search API](https://efts.sec.gov/) — free, no API key
- **Stock Prices**: [yfinance](https://pypi.org/project/yfinance/) — free Yahoo Finance wrapper

---

## 💡 Skills Demonstrated

- Real-world API integration (same infrastructure used by financial institutions)
- Applied NLP on domain-specific financial text
- Feature engineering bridging unstructured text and quantitative signals
- End-to-end ML pipeline from raw data to prediction
- Interactive dashboard for stakeholder communication

---
