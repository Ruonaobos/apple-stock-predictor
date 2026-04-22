import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import yfinance as yf

# ── Reproducibility ───────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ── Download AAPL data ────────────────────────────────
print("Downloading AAPL data...")
raw = yf.download("AAPL", start="2015-01-01", end="2024-12-31", auto_adjust=True)

# Flatten multi-level columns from yfinance
raw.columns = raw.columns.get_level_values(0)
df = raw.copy()
df.to_csv("data/aapl_raw.csv")
print(f"Downloaded {len(df)} trading days")
print(df.tail())

# ── Basic stats ───────────────────────────────────────
print("\nDataset Info:")
print(df.describe())
print(f"\nDate range: {df.index[0].date()} to {df.index[-1].date()}")
print(f"Missing values: {df.isnull().sum().sum()}")

# ── Daily returns ─────────────────────────────────────
df["Daily_Return"] = df["Close"].pct_change()

# ── Plot 1: Price + Volume + Returns ──────────────────
fig, axes = plt.subplots(3, 1, figsize=(14, 12))

axes[0].plot(df.index, df["Close"].values, color="#378ADD", linewidth=1)
axes[0].set_title("AAPL Closing Price (2015–2024)")
axes[0].set_ylabel("Price (USD)")
axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
axes[0].grid(True, alpha=0.3)

axes[1].bar(df.index, df["Volume"].values, color="#7F77DD", alpha=0.6, width=1)
axes[1].set_title("Trading Volume")
axes[1].set_ylabel("Volume")
axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
axes[1].grid(True, alpha=0.3)

axes[2].hist(df["Daily_Return"].dropna().values, bins=100, color="#1D9E75", edgecolor="none")
axes[2].set_title("Daily Returns Distribution")
axes[2].set_xlabel("Daily Return")
axes[2].set_ylabel("Frequency")
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("outputs/aapl_eda.png", dpi=150)
plt.show()
print("Saved: outputs/aapl_eda.png")

# ── Plot 2: Correlation heatmap ───────────────────────
corr = df[["Open", "High", "Low", "Close", "Volume"]].corr()
plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="Blues", square=True)
plt.title("Feature Correlation Matrix")
plt.tight_layout()
plt.savefig("outputs/aapl_correlation.png", dpi=150)
plt.show()
print("Saved: outputs/aapl_correlation.png")

# ── Feature engineering ───────────────────────────────
df["MA_20"]      = df["Close"].rolling(20).mean()
df["MA_50"]      = df["Close"].rolling(50).mean()
df["MA_200"]     = df["Close"].rolling(200).mean()
df["Volatility"] = df["Daily_Return"].rolling(20).std()

# ── Plot 3: Moving averages ───────────────────────────
plt.figure(figsize=(14, 6))
plt.plot(df.index, df["Close"].values,  color="#378ADD", linewidth=1,   label="Close")
plt.plot(df.index, df["MA_20"].values,  color="#D85A30", linewidth=1.2, label="MA 20")
plt.plot(df.index, df["MA_50"].values,  color="#1D9E75", linewidth=1.2, label="MA 50")
plt.plot(df.index, df["MA_200"].values, color="#7F77DD", linewidth=1.5, label="MA 200")
plt.title("AAPL Price with Moving Averages")
plt.ylabel("Price (USD)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/aapl_moving_averages.png", dpi=150)
plt.show()
print("Saved: outputs/aapl_moving_averages.png")

print("\nEDA complete. Data saved to data/aapl_raw.csv")