"""
S&P 500 Stock Price Prediction
================================
Compare XGBoost vs Random Forest on predicting next-day S&P 500 close price.
- Data: yfinance ^GSPC, 2021-01-01 ~ 2025-12-31
- Train: 2021-01-01 ~ 2024-12-31  |  Test: 2025-01-01 ~ 2025-12-31
- Metric: MSE (Mean Squared Error)
"""

import warnings
warnings.filterwarnings("ignore")

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

# ──────────────────────────────────────────────
# 1. Data Fetching
# ──────────────────────────────────────────────
print("=" * 60)
print("1. 下載 S&P 500 (^GSPC) 資料 ...")
print("=" * 60)

df = yf.download("^GSPC", start="2021-01-01", end="2025-12-31")

# Flatten multi-level columns if present (yfinance >= 0.2.31)
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

print(f"   下載筆數: {len(df)}")
print(f"   資料區間: {df.index.min().date()} ~ {df.index.max().date()}")
print(df.head())
print()

# ──────────────────────────────────────────────
# 2. Feature Engineering (no look-ahead bias)
# ──────────────────────────────────────────────
print("=" * 60)
print("2. 特徵工程 ...")
print("=" * 60)

# Lag features
for lag in [1, 2, 3, 5]:
    df[f"Close_lag{lag}"] = df["Close"].shift(lag)

# Simple Moving Averages
for window in [5, 10, 20]:
    df[f"SMA_{window}"] = df["Close"].rolling(window=window).mean()

# Daily return
df["daily_return"] = df["Close"].pct_change()

# Volatility (5-day rolling std of daily return)
df["volatility_5d"] = df["daily_return"].rolling(window=5).std()

# Volume change
df["volume_change"] = df["Volume"].pct_change()

# Target: next-day Close price
df["target"] = df["Close"].shift(-1)

# Replace inf/-inf with NaN (pct_change can produce inf when denominator is 0)
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# Drop NaN rows
df.dropna(inplace=True)

print(f"   特徵工程後筆數: {len(df)}")
print(f"   特徵欄位: {[c for c in df.columns if c not in ['Open','High','Low','Close','Adj Close','Volume','target']]}")
print()

# ──────────────────────────────────────────────
# 3. Chronological Train / Test Split
# ──────────────────────────────────────────────
print("=" * 60)
print("3. 時間序列切分 (無 random shuffle) ...")
print("=" * 60)

feature_cols = [
    "Close_lag1", "Close_lag2", "Close_lag3", "Close_lag5",
    "SMA_5", "SMA_10", "SMA_20",
    "daily_return", "volatility_5d", "volume_change",
]

train_mask = df.index < "2025-01-01"
test_mask  = df.index >= "2025-01-01"

X_train = df.loc[train_mask, feature_cols]
y_train = df.loc[train_mask, "target"]
X_test  = df.loc[test_mask, feature_cols]
y_test  = df.loc[test_mask, "target"]

print(f"   訓練集: {X_train.index.min().date()} ~ {X_train.index.max().date()} ({len(X_train)} 筆)")
print(f"   測試集: {X_test.index.min().date()} ~ {X_test.index.max().date()} ({len(X_test)} 筆)")
print()

# ──────────────────────────────────────────────
# 4. Model Training
# ──────────────────────────────────────────────
print("=" * 60)
print("4. 模型訓練 ...")
print("=" * 60)

# --- XGBoost ---
xgb_model = XGBRegressor(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    random_state=42,
    verbosity=0,
)
xgb_model.fit(X_train, y_train)
y_pred_xgb = xgb_model.predict(X_test)
print("   [OK] XGBoost 訓練完成")

# --- Random Forest ---
rf_model = RandomForestRegressor(
    n_estimators=500,
    max_depth=12,
    random_state=42,
    n_jobs=-1,
)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)
print("   [OK] Random Forest 訓練完成")
print()

# ──────────────────────────────────────────────
# 5. Evaluation (MSE)
# ──────────────────────────────────────────────
print("=" * 60)
print("5. 模型評估 (MSE) ...")
print("=" * 60)

mse_xgb = mean_squared_error(y_test, y_pred_xgb)
mse_rf  = mean_squared_error(y_test, y_pred_rf)

print(f"   XGBoost       MSE: {mse_xgb:,.4f}")
print(f"   Random Forest MSE: {mse_rf:,.4f}")
print()

if mse_xgb < mse_rf:
    print(f"   >> XGBoost 表現較佳 (MSE 低 {mse_rf - mse_xgb:,.4f})")
else:
    print(f"   >> Random Forest 表現較佳 (MSE 低 {mse_xgb - mse_rf:,.4f})")
print()

# ──────────────────────────────────────────────
# 6. Visualization — Actual vs. Predicted
# ──────────────────────────────────────────────
print("=" * 60)
print("6. 繪製 Actual vs. Predicted 圖表 ...")
print("=" * 60)

test_dates = X_test.index

fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

# --- Plot 1: XGBoost ---
axes[0].plot(test_dates, y_test.values, color="#2563EB", linewidth=1.8, label="Actual Close")
axes[0].plot(test_dates, y_pred_xgb, color="#EF4444", linewidth=1.8, linestyle="--", label="Predicted Close")
axes[0].set_title(f"XGBoost — Actual vs. Predicted  (MSE = {mse_xgb:,.2f})", fontsize=14, fontweight="bold")
axes[0].set_ylabel("S&P 500 Close Price", fontsize=12)
axes[0].legend(fontsize=11)
axes[0].grid(True, alpha=0.3)
axes[0].fill_between(test_dates, y_test.values, y_pred_xgb, alpha=0.10, color="#EF4444")

# --- Plot 2: Random Forest ---
axes[1].plot(test_dates, y_test.values, color="#2563EB", linewidth=1.8, label="Actual Close")
axes[1].plot(test_dates, y_pred_rf, color="#10B981", linewidth=1.8, linestyle="--", label="Predicted Close")
axes[1].set_title(f"Random Forest — Actual vs. Predicted  (MSE = {mse_rf:,.2f})", fontsize=14, fontweight="bold")
axes[1].set_ylabel("S&P 500 Close Price", fontsize=12)
axes[1].set_xlabel("Date", fontsize=12)
axes[1].legend(fontsize=11)
axes[1].grid(True, alpha=0.3)
axes[1].fill_between(test_dates, y_test.values, y_pred_rf, alpha=0.10, color="#10B981")

# Format x-axis dates
axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
axes[1].xaxis.set_major_locator(mdates.MonthLocator())
plt.xticks(rotation=45)

plt.suptitle("S&P 500 Next-Day Close Price Prediction (Test: 2025)", fontsize=16, fontweight="bold", y=1.01)
plt.tight_layout()

output_path = "sp500_prediction_results.png"
plt.savefig(output_path, dpi=150, bbox_inches="tight")
print(f"   [OK] 圖表已儲存: {output_path}")
plt.show()

print()
print("=" * 60)
print("Done!")
print("=" * 60)
