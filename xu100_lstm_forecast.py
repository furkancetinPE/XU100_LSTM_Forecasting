# =============================================================================
# XU100.IS — LSTM Time-Series Forecasting Pipeline
# =============================================================================
# Forecasts the XU100 Istanbul Stock Exchange index 5 trading days ahead
# using a 60-day rolling window LSTM, with Diebold-Mariano statistical
# validation against a naive baseline.
# =============================================================================

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib
matplotlib.use("Agg")          # non-interactive backend — saves to file only
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from scipy import stats

# Reproducibility
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ─── CONFIGURATION ───────────────────────────────────────────────────────────
TICKER = "XU100.IS"
TRAIN_START = "2013-01-01"
TRAIN_END = "2022-12-31"
TEST_START = "2023-01-01"
TEST_END = "2023-12-31"
WINDOW_SIZE = 60          # 60-day look-back
FORECAST_HORIZON = 5      # predict 5 trading days ahead

# ═════════════════════════════════════════════════════════════════════════════
# 1.  DATA DOWNLOAD
# ═════════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("1 · DOWNLOADING DATA")
print("=" * 70)

# Fetch enough history to cover the 60-day look-back before 2023-01-01
df = yf.download(TICKER, start="2012-01-01", end="2024-01-01", auto_adjust=True)

# yfinance may return multi-level columns; flatten if needed
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

# Use the 'Close' price as the target series
df = df[["Close"]].dropna()
df.index = pd.to_datetime(df.index)

print(f"  Total rows downloaded : {len(df)}")
print(f"  Date range            : {df.index.min().date()} → {df.index.max().date()}")

# ═════════════════════════════════════════════════════════════════════════════
# 2.  TRAIN / TEST SPLIT (before scaling)
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("2 · TRAIN / TEST SPLIT")
print("=" * 70)

# We split on calendar dates; the 60-day look-back for the first test
# sample will reach back into 2022, which is fine — those prices are
# still part of the training distribution.
train_df = df.loc[TRAIN_START:TRAIN_END]
test_df = df.loc[TEST_START:TEST_END]

print(f"  Train rows : {len(train_df)}  ({train_df.index.min().date()} → {train_df.index.max().date()})")
print(f"  Test rows  : {len(test_df)}   ({test_df.index.min().date()} → {test_df.index.max().date()})")

# ═════════════════════════════════════════════════════════════════════════════
# 3.  SCALING
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("3 · MIN-MAX SCALING (fit on training data only)")
print("=" * 70)

scaler = MinMaxScaler(feature_range=(0, 1))
scaler.fit(train_df.values)  # fit ONLY on train

# Transform the entire series so we can build rolling windows that span
# the train/test boundary
all_scaled = scaler.transform(df.values)
# Shape: (N, 1)  — each row is a single scaled 'Close' price
print(f"  Scaled array shape : {all_scaled.shape}")

# ═════════════════════════════════════════════════════════════════════════════
# 4.  ROLLING-WINDOW FEATURE ENGINEERING
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("4 · 60-DAY ROLLING WINDOW + 5-DAY AHEAD TARGET")
print("=" * 70)


def create_sequences(data, window_size, horizon):
    """
    Build (X, y) pairs from a 1-D price array.

    For each valid index i:
        X[i] = data[i : i + window_size]          → shape (window_size, 1)
        y[i] = data[i + window_size + horizon - 1] → scalar (the price
                `horizon` days after the last day of the window)

    Parameters
    ----------
    data    : np.ndarray, shape (N, 1)
    window_size : int – look-back length (60)
    horizon     : int – forecast offset (5)

    Returns
    -------
    X : np.ndarray, shape (n_samples, window_size, 1)
    y : np.ndarray, shape (n_samples,)
    """
    X, y = [], []
    for i in range(len(data) - window_size - horizon + 1):
        # --- Feature window ---
        # 60 consecutive days: indices [i, i+1, ..., i+59]
        window = data[i : i + window_size]
        # window shape: (60, 1)

        # --- Target ---
        # The price 5 trading days AFTER the last day of the window.
        # Last window day = index  i + window_size - 1  (= i + 59)
        # Target day      = index  i + window_size - 1 + horizon  (= i + 64)
        target = data[i + window_size + horizon - 1, 0]

        X.append(window)
        y.append(target)

    X = np.array(X)
    y = np.array(y)
    return X, y


# Determine integer positions for train/test boundaries within df
train_end_pos = df.index.get_loc(train_df.index[-1])  # last training row
test_start_pos = df.index.get_loc(test_df.index[0])   # first test row

# ----- Training sequences -----
# We use all scaled data from 2012 onward (to have a richer window pool)
# but only keep sequences whose TARGET falls within the training period.
X_all, y_all = create_sequences(all_scaled, WINDOW_SIZE, FORECAST_HORIZON)

# For each sequence i, the *target* sits at position  i + WINDOW_SIZE + HORIZON - 1
# in the original df.  Mask to train/test based on that position.
target_positions = np.arange(len(X_all)) + WINDOW_SIZE + FORECAST_HORIZON - 1

# Training: target position <= train_end_pos
train_mask = target_positions <= train_end_pos
X_train = X_all[train_mask]
y_train = y_all[train_mask]

# Test: target position falls within the test period
test_mask = (target_positions >= test_start_pos) & (
    target_positions <= df.index.get_loc(test_df.index[-1])
)
X_test = X_all[test_mask]
y_test = y_all[test_mask]

print(f"  X_train shape : {X_train.shape}")
# (n_train_samples, 60, 1) — each sample is a 60-day window with 1 feature
print(f"  y_train shape : {y_train.shape}")
# (n_train_samples,) — each label is the scaled Close price 5 days ahead

print(f"  X_test  shape : {X_test.shape}")
# (n_test_samples, 60, 1)
print(f"  y_test  shape : {y_test.shape}")
# (n_test_samples,)

# ═════════════════════════════════════════════════════════════════════════════
# 5.  LSTM MODEL ARCHITECTURE
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("5 · BUILDING LSTM MODEL")
print("=" * 70)

model = Sequential([
    # First LSTM layer — returns full sequence so the next LSTM can read it
    LSTM(128, return_sequences=True,
         input_shape=(WINDOW_SIZE, 1)),
    Dropout(0.2),

    # Second LSTM layer — returns only the final hidden state
    LSTM(64, return_sequences=False),
    Dropout(0.2),

    # Fully connected head
    Dense(32, activation="relu"),
    Dropout(0.1),
    Dense(1),   # single output: predicted scaled price
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="mse",
)

model.summary()

# ═════════════════════════════════════════════════════════════════════════════
# 6.  TRAINING
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("6 · TRAINING")
print("=" * 70)

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True,
    verbose=1,
)

history = model.fit(
    X_train, y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.1,
    callbacks=[early_stop],
    verbose=1,
)

# ═════════════════════════════════════════════════════════════════════════════
# 7.  PREDICTION & INVERSE SCALING
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("7 · GENERATING PREDICTIONS ON 2023 TEST SET")
print("=" * 70)

y_pred_scaled = model.predict(X_test).flatten()

# Inverse-transform to original price scale
y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
y_pred_actual = scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()

print(f"  Predictions generated : {len(y_pred_actual)}")

# ═════════════════════════════════════════════════════════════════════════════
# 8.  EVALUATION METRICS (OUT-OF-SAMPLE, 2023)
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("8 · OUT-OF-SAMPLE EVALUATION METRICS (2023)")
print("=" * 70)


def mean_absolute_percentage_error(y_true, y_pred):
    """MAPE — expressed as a percentage."""
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100


mse = mean_squared_error(y_test_actual, y_pred_actual)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test_actual, y_pred_actual)
mape = mean_absolute_percentage_error(y_test_actual, y_pred_actual)
r2 = r2_score(y_test_actual, y_pred_actual)

print(f"  MSE     : {mse:,.2f}")
print(f"  RMSE    : {rmse:,.2f}")
print(f"  MAE     : {mae:,.2f}")
print(f"  MAPE    : {mape:.2f} %")
print(f"  R²      : {r2:.4f}")

# ═════════════════════════════════════════════════════════════════════════════
# 9.  NAIVE BASELINE + DIEBOLD-MARIANO TEST
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("9 · DIEBOLD-MARIANO TEST  (LSTM vs Naive Baseline)")
print("=" * 70)


# ── Naive forecast ──
# "Naive" = last observed value.  For each test sequence, the last
# observed day is at the end of the 60-day window.  In scaled space:
y_naive_scaled = np.array([X_test[i, -1, 0] for i in range(len(X_test))])
y_naive_actual = scaler.inverse_transform(y_naive_scaled.reshape(-1, 1)).flatten()

naive_mse = mean_squared_error(y_test_actual, y_naive_actual)
naive_rmse = np.sqrt(naive_mse)
naive_mae = mean_absolute_error(y_test_actual, y_naive_actual)
naive_mape = mean_absolute_percentage_error(y_test_actual, y_naive_actual)
naive_r2 = r2_score(y_test_actual, y_naive_actual)

print(f"\n  Naive Baseline Metrics:")
print(f"    MSE   : {naive_mse:,.2f}")
print(f"    RMSE  : {naive_rmse:,.2f}")
print(f"    MAE   : {naive_mae:,.2f}")
print(f"    MAPE  : {naive_mape:.2f} %")
print(f"    R²    : {naive_r2:.4f}")


# ── Diebold-Mariano Test ──
def diebold_mariano_test(actual, pred_1, pred_2, h=1, loss="squared"):
    """
    Diebold-Mariano test for equal predictive accuracy.

    H0 : E[d_t] = 0  (both models are equally accurate)
    H1 : E[d_t] ≠ 0  (one model is significantly better)

    Parameters
    ----------
    actual : array-like – true values
    pred_1 : array-like – forecasts from model 1 (LSTM)
    pred_2 : array-like – forecasts from model 2 (Naive)
    h      : int        – forecast horizon (used for Newey-West bandwidth)
    loss   : str        – 'squared' (MSE-type) or 'absolute' (MAE-type)

    Returns
    -------
    dm_stat  : float – DM test statistic
    p_value  : float – two-sided p-value
    """
    actual = np.asarray(actual)
    pred_1 = np.asarray(pred_1)
    pred_2 = np.asarray(pred_2)

    # Loss differentials
    if loss == "squared":
        e1 = (actual - pred_1) ** 2
        e2 = (actual - pred_2) ** 2
    elif loss == "absolute":
        e1 = np.abs(actual - pred_1)
        e2 = np.abs(actual - pred_2)
    else:
        raise ValueError("loss must be 'squared' or 'absolute'")

    d = e1 - e2   # d_t = L(e1_t) - L(e2_t)
    n = len(d)
    d_mean = np.mean(d)

    # ── Newey-West estimate of the long-run variance of d ──
    # Autocovariance at lag k
    def autocovariance(series, k):
        mean = np.mean(series)
        return np.sum(
            (series[k:] - mean) * (series[:-k] - mean)
        ) / len(series) if k > 0 else np.var(series, ddof=0)

    gamma_0 = autocovariance(d, 0)
    nw_sum = gamma_0
    for k in range(1, h):
        nw_sum += 2 * autocovariance(d, k)

    # Variance of d_mean
    var_d = nw_sum / n

    # Guard against degenerate case
    if var_d <= 0:
        return np.nan, np.nan

    # DM statistic ~ N(0,1) under H0
    dm_stat = d_mean / np.sqrt(var_d)

    # Two-sided p-value
    p_value = 2 * (1 - stats.norm.cdf(abs(dm_stat)))

    return dm_stat, p_value


dm_stat, dm_pvalue = diebold_mariano_test(
    y_test_actual, y_pred_actual, y_naive_actual,
    h=FORECAST_HORIZON, loss="squared"
)

print(f"\n  Diebold-Mariano Test (squared loss):")
print(f"    DM statistic : {dm_stat:.4f}")
print(f"    p-value      : {dm_pvalue:.6f}")

if dm_pvalue < 0.05:
    if dm_stat < 0:
        print("    ➜ Result: LSTM is SIGNIFICANTLY better than Naive (α = 0.05)")
    else:
        print("    ➜ Result: Naive is SIGNIFICANTLY better than LSTM (α = 0.05)")
else:
    print("    ➜ Result: No significant difference between LSTM and Naive (α = 0.05)")

# ═════════════════════════════════════════════════════════════════════════════
# 10.  VISUALISATION
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("10 · GENERATING PLOTS")
print("=" * 70)

# ── 10-A  Training loss curve ──
fig, axes = plt.subplots(1, 2, figsize=(16, 5))

axes[0].plot(history.history["loss"], label="Train Loss")
axes[0].plot(history.history["val_loss"], label="Val Loss")
axes[0].set_title("LSTM Training & Validation Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("MSE")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# ── 10-B  Actual vs Predicted (2023) ──
axes[1].plot(y_test_actual, label="Actual (2023)", linewidth=1.5)
axes[1].plot(y_pred_actual, label="LSTM Forecast", linewidth=1.5, alpha=0.85)
axes[1].plot(y_naive_actual, label="Naive Baseline", linewidth=1, linestyle="--", alpha=0.6)
axes[1].set_title("XU100.IS — 5-Day-Ahead Forecast (Out-of-Sample 2023)")
axes[1].set_xlabel("Test Sample Index")
axes[1].set_ylabel("Close Price (TRY)")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("xu100_lstm_results.png", dpi=150)
plt.show()

print("\n✅  Pipeline complete.  Plot saved to xu100_lstm_results.png")
