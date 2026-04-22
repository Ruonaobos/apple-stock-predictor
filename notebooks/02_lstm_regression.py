import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

# ── Reproducibility ───────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ── Config ────────────────────────────────────────────
SEQ_LEN    = 30
BATCH_SIZE = 32
EPOCHS     = 100
LR         = 0.001
HIDDEN     = 64
LAYERS     = 2
DROPOUT    = 0.3
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# ── Load & engineer features ──────────────────────────
df = pd.read_csv("data/aapl_raw.csv", index_col="Date", parse_dates=True)
print(f"Loaded {len(df)} trading days")

df["Daily_Return"]  = df["Close"].pct_change()
df["MA_20"]         = df["Close"].rolling(20).mean()
df["MA_50"]         = df["Close"].rolling(50).mean()
df["EMA_20"]        = df["Close"].ewm(span=20).mean()
df["Volatility"]    = df["Daily_Return"].rolling(20).std()
df["Volume_Change"] = df["Volume"].pct_change()

delta     = df["Close"].diff()
gain      = delta.clip(lower=0).rolling(14).mean()
loss_     = (-delta.clip(upper=0)).rolling(14).mean()
df["RSI"] = 100 - (100 / (1 + gain / loss_))

ema12      = df["Close"].ewm(span=12).mean()
ema26      = df["Close"].ewm(span=26).mean()
df["MACD"] = ema12 - ema26

# Target: next day return (stationary)
df["Target"] = df["Daily_Return"].shift(-1)

df = df.dropna().copy()
print(f"After feature engineering: {len(df)} rows")

FEATURES = ["Daily_Return", "Volume_Change", "MA_20", "MA_50", "EMA_20",
            "Volatility", "RSI", "MACD"]

# ── Split FIRST ───────────────────────────────────────
n         = len(df)
train_end = int(n * 0.70)
val_end   = int(n * 0.85)

train_df = df.iloc[:train_end]
val_df   = df.iloc[train_end:val_end]
test_df  = df.iloc[val_end:]

print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

# ── Scale features only — target is already returns ───
feature_scaler = MinMaxScaler()
feature_scaler.fit(train_df[FEATURES].values)

X_train_sc = feature_scaler.transform(train_df[FEATURES].values)
X_val_sc   = feature_scaler.transform(val_df[FEATURES].values)
X_test_sc  = feature_scaler.transform(test_df[FEATURES].values)

y_train_raw = train_df["Target"].values.reshape(-1, 1)
y_val_raw   = val_df["Target"].values.reshape(-1, 1)
y_test_raw  = test_df["Target"].values.reshape(-1, 1)

# ── Build sequences ───────────────────────────────────
def build_sequences(X, y, seq_len):
    Xs, ys = [], []
    for i in range(seq_len, len(X)):
        Xs.append(X[i-seq_len:i])
        ys.append(y[i])
    return np.array(Xs), np.array(ys)

X_tr, y_tr = build_sequences(X_train_sc, y_train_raw, SEQ_LEN)
X_vl, y_vl = build_sequences(X_val_sc,   y_val_raw,   SEQ_LEN)
X_te, y_te = build_sequences(X_test_sc,  y_test_raw,  SEQ_LEN)

print(f"Sequences — Train: {len(X_tr)} | Val: {len(X_vl)} | Test: {len(X_te)}")

test_dates  = df.index[val_end + SEQ_LEN:]
test_prices = df["Close"].iloc[val_end + SEQ_LEN:].values

# ── Dataset ───────────────────────────────────────────
class StockDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i]

train_loader = DataLoader(StockDataset(X_tr, y_tr), batch_size=BATCH_SIZE, shuffle=False)
val_loader   = DataLoader(StockDataset(X_vl, y_vl), batch_size=BATCH_SIZE, shuffle=False)
test_loader  = DataLoader(StockDataset(X_te, y_te), batch_size=BATCH_SIZE, shuffle=False)

# ── LSTM Model ────────────────────────────────────────
class StockLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size,
                            num_layers=num_layers, dropout=dropout, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(32, 1)
        )
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

model     = StockLSTM(len(FEATURES), HIDDEN, LAYERS, DROPOUT).to(DEVICE)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=LR)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

# ── Training ──────────────────────────────────────────
train_losses, val_losses = [], []
best_val_loss  = float('inf')
patience_count = 0
PATIENCE       = 15

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0
    for Xb, yb in train_loader:
        Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(Xb), yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        running_loss += loss.item()
    train_losses.append(running_loss / len(train_loader))

    model.eval()
    val_loss = 0
    with torch.no_grad():
        for Xb, yb in val_loader:
            Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
            val_loss += criterion(model(Xb), yb).item()
    val_losses.append(val_loss / len(val_loader))
    scheduler.step(val_losses[-1])

    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1}/{EPOCHS} | Train: {train_losses[-1]:.6f} | "
              f"Val: {val_losses[-1]:.6f} | LR: {optimizer.param_groups[0]['lr']:.6f}")

    if val_losses[-1] < best_val_loss:
        best_val_loss  = val_losses[-1]
        patience_count = 0
        torch.save(model.state_dict(), "models/lstm_best.pth")
    else:
        patience_count += 1
        if patience_count >= PATIENCE:
            print(f"Early stopping at epoch {epoch+1}")
            break

print("Best model saved.")

# ── Evaluation ────────────────────────────────────────
model.load_state_dict(torch.load("models/lstm_best.pth", weights_only=True))
model.eval()

preds_list, actuals_list = [], []
with torch.no_grad():
    for Xb, yb in test_loader:
        preds_list.extend(model(Xb.to(DEVICE)).cpu().numpy())
        actuals_list.extend(yb.numpy())

preds_returns   = np.array(preds_list).flatten()
actuals_returns = np.array(actuals_list).flatten()

# Directional accuracy — the key metric for return prediction
dir_acc = np.mean((actuals_returns > 0) == (preds_returns > 0))
mae     = mean_absolute_error(actuals_returns, preds_returns)
rmse    = np.sqrt(mean_squared_error(actuals_returns, preds_returns))

# Naive baseline: predict 0 return every day
naive_dir_acc = np.mean(actuals_returns > 0)
naive_dir_acc = max(naive_dir_acc, 1 - naive_dir_acc)

print(f"\nTest Metrics (predicting daily returns):")
print(f"MAE:  {mae:.6f}")
print(f"RMSE: {rmse:.6f}")
print(f"Directional Accuracy: {dir_acc:.2%}")
print(f"Naive Directional Baseline: {naive_dir_acc:.2%}")

# ── Plot 1: Training curves ───────────────────────────
plt.figure(figsize=(12, 4))
plt.plot(train_losses, label="Train", color="#378ADD")
plt.plot(val_losses,   label="Val",   color="#D85A30")
plt.title("LSTM Training Loss (predicting returns)")
plt.xlabel("Epoch"); plt.ylabel("MSE Loss")
plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
plt.savefig("outputs/lstm_training.png", dpi=150); plt.show()
print("Saved: outputs/lstm_training.png")

# ── Plot 2: Predicted vs actual returns ───────────────
plt.figure(figsize=(14, 5))
plt.plot(test_dates, actuals_returns, label="Actual Return",    color="#378ADD", linewidth=1)
plt.plot(test_dates, preds_returns,   label="Predicted Return", color="#D85A30", linewidth=1, alpha=0.8)
plt.axhline(0, color="gray", linewidth=0.8, linestyle="--")
plt.title(f"AAPL Daily Returns — LSTM Predictions vs Actual\n"
          f"Directional Accuracy: {dir_acc:.2%} | MAE: {mae:.5f}")
plt.ylabel("Daily Return"); plt.xlabel("Date")
plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
plt.savefig("outputs/lstm_predictions.png", dpi=150); plt.show()
print("Saved: outputs/lstm_predictions.png")

# ── Plot 3: Simulated portfolio ───────────────────────
# Go long when model predicts positive return, stay flat otherwise
strategy_returns = np.where(preds_returns > 0, actuals_returns, 0)
cumulative_strategy = np.cumprod(1 + strategy_returns)
cumulative_buyhold  = np.cumprod(1 + actuals_returns)

plt.figure(figsize=(14, 6))
plt.plot(test_dates, cumulative_buyhold,  label="Buy & Hold", color="#378ADD", linewidth=1.5)
plt.plot(test_dates, cumulative_strategy, label="LSTM Strategy", color="#1D9E75", linewidth=1.5)
plt.title("Portfolio Simulation — LSTM Strategy vs Buy & Hold")
plt.ylabel("Cumulative Return (starting at 1.0)")
plt.xlabel("Date")
plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
plt.savefig("outputs/lstm_portfolio.png", dpi=150); plt.show()
print("Saved: outputs/lstm_portfolio.png")

# ── Plot 4: Direction accuracy vs naive ──────────────
plt.figure(figsize=(7, 5))
bars = plt.bar(["LSTM Model", "Naive Baseline"],
               [dir_acc * 100, naive_dir_acc * 100],
               color=["#378ADD", "#B4B2A9"], width=0.4)
plt.axhline(50, color="#D85A30", linewidth=1, linestyle="--", label="Random (50%)")
plt.title("Directional Accuracy — LSTM vs Naive")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)
for bar, val in zip(bars, [dir_acc * 100, naive_dir_acc * 100]):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
             f"{val:.1f}%", ha="center", fontsize=12, fontweight="500")
plt.legend(); plt.grid(True, alpha=0.3, axis="y"); plt.tight_layout()
plt.savefig("outputs/lstm_direction.png", dpi=150); plt.show()
print("Saved: outputs/lstm_direction.png")

print("\nAll done!")