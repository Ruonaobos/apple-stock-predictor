# Apple Stock Predictor
### Advanced Deep Learning — LSTM Time Series | PyTorch

An end-to-end deep learning project exploring two approaches to AAPL stock 
prediction using 10 years of market data (2015–2024).

---

## The Story

Most stock prediction tutorials show impressive R² scores and clean prediction 
curves. This project tells a more honest story.

**Two models. Same data. Very different lessons.**

---

## Model 1 — LSTM Regression (predicting returns)
`notebooks/02_lstm_regression.py`

Predicts the next day's return as a continuous value.

| Metric | Score |
|---|---|
| Directional Accuracy | 56.76% |
| MAE | 0.0101 |
| RMSE | 0.0137 |
| Naive Baseline | 56.76% |

**Lesson:** The model learned the market's natural upward bias, 
not true predictive signal. Matching the naive baseline exactly 
means zero edge.

---

## Model 2 — LSTM Classification (predicting direction)
`notebooks/03_lstm_classification.py`

Predicts whether next day's price goes Up (1) or Down (0), 
evaluated with walk-forward validation across 3 market regimes.

| Fold | Period | Accuracy | Market |
|---|---|---|---|
| 1 | Jan 2021 – Jan 2022 | 54.4% | Bull run |
| 2 | Jan 2022 – Jan 2023 | 48.7% | Bear/crash |
| 3 | Jan 2023 – Jan 2024 | 49.1% | Recovery |
| **Mean** | | **50.74%** | |

**Lesson:** Walk-forward validation reveals performance degrades 
across market regimes. A model trained on bull markets struggles 
in bear markets.

---

## Key Insights

> Predicting raw stock prices produces misleading results. 
> Predicting returns removes trend bias and produces honest metrics.

> A model that admits it has no edge is more valuable than one 
> that fakes good numbers.

> Walk-forward validation is non-negotiable for financial models — 
> static train/test splits hide regime change risk.

---

## Dataset
- **Source:** Yahoo Finance via `yfinance`
- **Ticker:** AAPL (Apple Inc.)
- **Period:** January 2015 – December 2024
- **Trading days:** 2,466

---

## Features
| Feature | Description |
|---|---|
| Daily Return | % change in closing price |
| Volume Change | % change in trading volume |
| MA_20 / MA_50 | Moving averages |
| EMA_20 | Exponential moving average |
| Volatility | 20-day rolling std of returns |
| RSI | Relative Strength Index (14-day) |
| MACD | Moving Average Convergence Divergence |
| ATR | Average True Range (classification only) |

---

## Best Practices Applied
- ✅ Split before scaling — no data leakage
- ✅ Temporal ordering preserved (shuffle=False)
- ✅ Stationary target (returns not price)
- ✅ Walk-forward validation (3 folds)
- ✅ Gradient clipping
- ✅ Learning rate scheduling
- ✅ Early stopping
- ✅ Naive baseline comparison
- ✅ Portfolio simulation
- ✅ Confusion matrix + F1 per fold

---

## Project Structure
apple-stock-predictor/
├── data/               # Raw AAPL CSV (not tracked)
├── notebooks/
│   ├── 01_eda.py                  # EDA + moving averages
│   ├── 02_lstm_regression.py      # Return prediction
│   └── 03_lstm_classification.py  # Direction classification
├── models/             # Saved model weights
├── outputs/            # Charts and visualizations
├── requirements.txt
└── README.md

---

## How to Run
```bash
git clone https://github.com/Ruonaobos/apple-stock-predictor.git
cd apple-stock-predictor
python -m venv venv
source venv/Scripts/activate
pip install -r requirements.txt
python notebooks/01_eda.py
python notebooks/02_lstm_regression.py
python notebooks/03_lstm_classification.py
```

---

## Tools
Python 3.11 | PyTorch | yfinance | scikit-learn | pandas | matplotlib | seaborn

---

*Built as part of the Microsoft ML Learning Pathway — Advanced Deep Learning*