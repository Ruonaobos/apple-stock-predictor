import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, confusion_matrix,
                             classification_report)
import matplotlib.pyplot as plt
import seaborn as sns

# ── Reproducibility ───────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ── Config ────────────────────────────────────────────
SEQ_LEN    = 20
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

# RSI
delta     = df["Close"].diff()
gain      = delta.clip(lower=0).rolling(14).mean()
loss_     = (-delta.clip(upper=0)).rolling(14).mean()
df["RSI"] = 100 - (100 / (1 + gain / loss_))

# MACD
ema12      = df["Close"].ewm(span=12).mean()
ema26      = df["Close"].ewm(span=26).mean()
df["MACD"] = ema12 - ema26

# ATR (Average True Range)
df["TR"]  = np.maximum(df["High"] - df["Low"],
            np.maximum(abs(df["High"] - df["Close"].shift(1)),
                       abs(df["Low"]  - df["Close"].shift(1))))
df["ATR"] = df["TR"].rolling(14).mean()

# Target: 1 if next day return > 0, else 0
df["Target"] = (df["Daily_Return"].shift(-1) > 0).astype(int)

df = df.dropna().copy()
print(f"After feature engineering: {len(df)} rows")
print(f"Class balance — Up: {df['Target'].mean():.2%} | Down: {(1-df['Target'].mean()):.2%}")

FEATURES = ["Daily_Return", "Volume_Change", "MA_20", "MA_50", "EMA_20",
            "Volatility", "RSI", "MACD", "ATR"]

# ── Walk-forward validation setup ─────────────────────
# Initial train: first 60% | then expand window by 5% each fold
INITIAL_TRAIN = 0.60
FOLD_SIZE     = 0.10
N_FOLDS       = 3

n = len(df)
initial_end = int(n * INITIAL_TRAIN)

fold_results = []
all_fold_preds   = []
all_fold_actuals = []
all_fold_dates   = []

print(f"\nWalk-Forward Validation — {N_FOLDS} folds")
print(f"Initial train size: {initial_end} rows\n")

for fold in range(N_FOLDS):
    fold_start = initial_end + fold * int(n * FOLD_SIZE)
    fold_end   = fold_start + int(n * FOLD_SIZE)
    if fold_end > n:
        fold_end = n

    train_df = df.iloc[:fold_start]
    test_df  = df.iloc[fold_start:fold_end]

    print(f"Fold {fold+1}: Train={len(train_df)} | Test={len(test_df)} | "
          f"Test period: {test_df.index[0].date()} to {test_df.index[-1].date()}")

    # Scale
    scaler = MinMaxScaler()
    scaler.fit(train_df[FEATURES].values)
    X_train_sc = scaler.transform(train_df[FEATURES].values)
    X_test_sc  = scaler.transform(test_df[FEATURES].values)

    y_train = train_df["Target"].values
    y_test  = test_df["Target"].values

    # Build sequences
    def build_sequences(X, y, seq_len):
        Xs, ys = [], []
        for i in range(seq_len, len(X)):
            Xs.append(X[i-seq_len:i])
            ys.append(y[i])
        return np.array(Xs), np.array(ys)

    X_tr, y_tr = build_sequences(X_train_sc, y_train, SEQ_LEN)
    X_te, y_te = build_sequences(X_test_sc,  y_test,  SEQ_LEN)

    if len(X_te) == 0:
        print(f"  Skipping fold {fold+1} — not enough test data")
        continue

    test_dates_fold = test_df.index[SEQ_LEN:]

    # Dataset
    class StockDataset(Dataset):
        def __init__(self, X, y):
            self.X = torch.FloatTensor(X)
            self.y = torch.LongTensor(y.astype(int))
        def __len__(self): return len(self.X)
        def __getitem__(self, i): return self.X[i], self.y[i]

    train_loader = DataLoader(StockDataset(X_tr, y_tr), batch_size=BATCH_SIZE, shuffle=False)
    test_loader  = DataLoader(StockDataset(X_te, y_te), batch_size=BATCH_SIZE, shuffle=False)

    # Model
    class StockLSTM(nn.Module):
        def __init__(self, input_size, hidden_size, num_layers, dropout):
            super().__init__()
            self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size,
                                num_layers=num_layers, dropout=dropout, batch_first=True)
            self.fc = nn.Sequential(
                nn.Linear(hidden_size, 32), nn.ReLU(),
                nn.Dropout(dropout), nn.Linear(32, 2)
            )
        def forward(self, x):
            out, _ = self.lstm(x)
            return self.fc(out[:, -1, :])

    model     = StockLSTM(len(FEATURES), HIDDEN, LAYERS, DROPOUT).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)

    # Train
    best_loss      = float('inf')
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

        epoch_loss = running_loss / len(train_loader)
        scheduler.step(epoch_loss)

        if epoch_loss < best_loss:
            best_loss      = epoch_loss
            patience_count = 0
            torch.save(model.state_dict(), f"models/lstm_cls_fold{fold+1}.pth")
        else:
            patience_count += 1
            if patience_count >= PATIENCE:
                print(f"  Early stopping at epoch {epoch+1}")
                break

    # Evaluate
    model.load_state_dict(torch.load(f"models/lstm_cls_fold{fold+1}.pth", weights_only=True))
    model.eval()

    preds_list, actuals_list = [], []
    with torch.no_grad():
        for Xb, yb in test_loader:
            logits = model(Xb.to(DEVICE))
            preds_list.extend(logits.argmax(1).cpu().numpy())
            actuals_list.extend(yb.numpy())

    preds   = np.array(preds_list)
    actuals = np.array(actuals_list)

    acc  = accuracy_score(actuals, preds)
    prec = precision_score(actuals, preds, zero_division=0)
    rec  = recall_score(actuals, preds, zero_division=0)
    f1   = f1_score(actuals, preds, zero_division=0)

    fold_results.append({"fold": fold+1, "accuracy": acc,
                         "precision": prec, "recall": rec, "f1": f1})
    all_fold_preds.extend(preds)
    all_fold_actuals.extend(actuals)
    all_fold_dates.extend(test_dates_fold)

    print(f"  Acc: {acc:.2%} | Precision: {prec:.2%} | Recall: {rec:.2%} | F1: {f1:.4f}\n")

# ── Overall results ───────────────────────────────────
results_df = pd.DataFrame(fold_results)
print("\nWalk-Forward Summary:")
print(results_df.to_string(index=False))
print(f"\nMean Accuracy:  {results_df['accuracy'].mean():.2%}")
print(f"Mean F1:        {results_df['f1'].mean():.4f}")
print(f"Mean Precision: {results_df['precision'].mean():.2%}")

# ── Plot 1: Fold accuracy comparison ──────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

folds  = [f"Fold {r['fold']}" for r in fold_results]
accs   = [r['accuracy'] * 100 for r in fold_results]
f1s    = [r['f1'] for r in fold_results]

axes[0].bar(folds, accs, color=["#378ADD", "#7F77DD", "#1D9E75"])
axes[0].axhline(50, color="#D85A30", linestyle="--", linewidth=1, label="Random (50%)")
axes[0].set_title("Directional Accuracy per Fold")
axes[0].set_ylabel("Accuracy (%)")
axes[0].set_ylim(0, 100)
axes[0].legend()
for i, v in enumerate(accs):
    axes[0].text(i, v + 1, f"{v:.1f}%", ha="center", fontweight="500")

axes[1].bar(folds, f1s, color=["#378ADD", "#7F77DD", "#1D9E75"])
axes[1].set_title("F1 Score per Fold")
axes[1].set_ylabel("F1 Score")
axes[1].set_ylim(0, 1)
for i, v in enumerate(f1s):
    axes[1].text(i, v + 0.01, f"{v:.3f}", ha="center", fontweight="500")

plt.suptitle("LSTM Classification — Walk-Forward Validation Results", fontsize=13)
plt.tight_layout()
plt.savefig("outputs/cls_fold_results.png", dpi=150)
plt.show()
print("Saved: outputs/cls_fold_results.png")

# ── Plot 2: Confusion matrix (all folds combined) ─────
cm = confusion_matrix(all_fold_actuals, all_fold_preds)
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Predicted Down", "Predicted Up"],
            yticklabels=["Actual Down", "Actual Up"])
plt.title("Confusion Matrix — All Folds Combined")
plt.tight_layout()
plt.savefig("outputs/cls_confusion_matrix.png", dpi=150)
plt.show()
print("Saved: outputs/cls_confusion_matrix.png")

# ── Plot 3: Model comparison summary ─────────────────
fig, ax = plt.subplots(figsize=(10, 5))
metrics  = ["Directional Accuracy", "Precision", "Recall", "F1"]
reg_vals = [56.76, 56.76, 56.76, 56.76]
cls_vals = [results_df["accuracy"].mean()  * 100,
            results_df["precision"].mean() * 100,
            results_df["recall"].mean()    * 100,
            results_df["f1"].mean()        * 100]

x     = np.arange(len(metrics))
width = 0.35
ax.bar(x - width/2, reg_vals, width, label="LSTM Regression", color="#B5D4F4")
ax.bar(x + width/2, cls_vals, width, label="LSTM Classification", color="#378ADD")
ax.axhline(50, color="#D85A30", linestyle="--", linewidth=1, label="Random baseline (50%)")
ax.set_title("LSTM Regression vs Classification — Head to Head")
ax.set_ylabel("Score (%)")
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.set_ylim(0, 100)
ax.legend()
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig("outputs/model_comparison.png", dpi=150)
plt.show()
print("Saved: outputs/model_comparison.png")

print("\nAll done!")