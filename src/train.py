"""
Train and evaluate traffic forecasters on the synthetic backbone traffic
matrix:
    1. Persistence baseline (naive: predict next = last observed value)
    2. Moving-average baseline
    3. Ridge regression on windowed features (classical ML baseline)
    4. GRU (from-scratch NumPy, this project's main contribution)

All models are evaluated on the same held-out test split, per link, using
MAE / RMSE / MAPE.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge

from data_utils import load_traffic, train_val_test_split, make_windows, Standardizer
from gru_scratch import GRUForecaster

WINDOW = 48   # 12 hours of 15-min history
HORIZON = 1   # predict next 15-min value
HIDDEN = 16
EPOCHS = 40
BATCH_SIZE = 64
LR = 5e-3

df = load_traffic("/home/claude/optical-traffic-prediction/data/traffic_matrix.csv")
train_df, val_df, test_df = train_val_test_split(df)
print(f"Train/Val/Test sizes: {len(train_df)}/{len(val_df)}/{len(test_df)}")

links = df.columns.tolist()

# ---- Build a pooled training set across all links (shared GRU) ----
def build_pooled(split_df, scalers=None, fit_scalers=False):
    Xs, ys, link_ids = [], [], []
    if fit_scalers:
        scalers = {}
    for link in links:
        series = split_df[link].values.astype(np.float64)
        if fit_scalers:
            sc = Standardizer().fit(series)
            scalers[link] = sc
        else:
            sc = scalers[link]
        norm = sc.transform(series)
        X, y = make_windows(norm, WINDOW, HORIZON)
        Xs.append(X)
        ys.append(y)
        link_ids.extend([link] * len(X))
    X_all = np.concatenate(Xs, axis=0)[..., None]   # (N, WINDOW, 1)
    y_all = np.concatenate(ys, axis=0)               # (N, HORIZON)
    return X_all, y_all, link_ids, scalers

X_train, y_train, _, scalers = build_pooled(train_df, fit_scalers=True)
X_val, y_val, _, _ = build_pooled(val_df, scalers=scalers)
X_test, y_test, test_link_ids, _ = build_pooled(test_df, scalers=scalers)

print(f"Pooled window shapes -> train {X_train.shape}, val {X_val.shape}, test {X_test.shape}")

# ---- Train GRU ----
model = GRUForecaster(input_size=1, hidden_size=HIDDEN, output_size=HORIZON, seed=7)

n_train = X_train.shape[0]
train_losses, val_losses = [], []
best_val_loss = np.inf
best_params = None
best_epoch = 0

for epoch in range(1, EPOCHS + 1):
    perm = np.random.permutation(n_train)
    epoch_loss = 0.0
    n_batches = 0
    for start in range(0, n_train, BATCH_SIZE):
        idx = perm[start:start + BATCH_SIZE]
        xb, yb = X_train[idx], y_train[idx]
        y_pred, cache = model.forward(xb)
        loss = 0.5 * np.mean((y_pred - yb) ** 2)
        grads = model.backward(yb, y_pred, cache)
        model.adam_step(grads, lr=LR)
        epoch_loss += loss
        n_batches += 1
    train_loss = epoch_loss / n_batches

    yv_pred, _ = model.forward(X_val)
    val_loss = 0.5 * np.mean((yv_pred - y_val) ** 2)

    train_losses.append(train_loss)
    val_losses.append(val_loss)
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_params = {k: v.copy() for k, v in model.params.items()}
        best_epoch = epoch
    if epoch % 5 == 0 or epoch == 1:
        print(f"Epoch {epoch:3d}  train_loss={train_loss:.5f}  val_loss={val_loss:.5f}")

print(f"\nRestoring best checkpoint from epoch {best_epoch} (val_loss={best_val_loss:.5f})")
model.params = best_params

# ---- Evaluate on test set (per link, in original traffic units) ----
def metrics(y_true, y_pred):
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-6))) * 100
    return mae, rmse, mape

results = {"persistence": {}, "moving_avg": {}, "ridge": {}, "gru_scratch": {}}

gru_pred_all, _ = model.forward(X_test)

# For persistence/MA/ridge we need per-link raw series (unstandardized).
per_link_test_preds = {}  # for plotting one link

offset = 0
for link in links:
    series = test_df[link].values.astype(np.float64)
    sc = scalers[link]
    norm = sc.transform(series)
    X_l, y_l = make_windows(norm, WINDOW, HORIZON)
    n_l = X_l.shape[0]

    y_true_raw = sc.inverse(y_l[:, 0])

    # persistence: predict last value in the window
    pers_pred_raw = sc.inverse(X_l[:, -1])

    # moving average of the window
    ma_pred_raw = sc.inverse(X_l.mean(axis=1))

    # GRU predictions for this link's slice
    gru_pred_raw = sc.inverse(gru_pred_all[offset:offset + n_l, 0])
    offset += n_l

    for name, pred in [("persistence", pers_pred_raw), ("moving_avg", ma_pred_raw), ("gru_scratch", gru_pred_raw)]:
        mae, rmse, mape = metrics(y_true_raw, pred)
        results[name][link] = (mae, rmse, mape)

    if link == "L4":
        per_link_test_preds["y_true"] = y_true_raw
        per_link_test_preds["persistence"] = pers_pred_raw
        per_link_test_preds["gru"] = gru_pred_raw

# ---- Ridge baseline trained properly (separate loop, pooled) ----
ridge_model = Ridge(alpha=1.0)
ridge_model.fit(X_train[:, :, 0], y_train[:, 0])
ridge_pred_all = ridge_model.predict(X_test[:, :, 0])
offset = 0
for link in links:
    series = test_df[link].values.astype(np.float64)
    sc = scalers[link]
    norm = sc.transform(series)
    X_l, y_l = make_windows(norm, WINDOW, HORIZON)
    n_l = X_l.shape[0]
    y_true_raw = sc.inverse(y_l[:, 0])
    ridge_pred_raw = sc.inverse(ridge_pred_all[offset:offset + n_l])
    offset += n_l
    mae, rmse, mape = metrics(y_true_raw, ridge_pred_raw)
    results["ridge"][link] = (mae, rmse, mape)
    if link == "L4":
        per_link_test_preds["ridge"] = ridge_pred_raw

# ---- Aggregate results table ----
rows = []
for model_name, per_link in results.items():
    maes = [v[0] for v in per_link.values()]
    rmses = [v[1] for v in per_link.values()]
    mapes = [v[2] for v in per_link.values()]
    rows.append({
        "model": model_name,
        "MAE": np.mean(maes),
        "RMSE": np.mean(rmses),
        "MAPE(%)": np.mean(mapes),
    })
results_df = pd.DataFrame(rows).set_index("model").sort_values("RMSE")
print("\n=== Test-set results (averaged across all 6 links) ===")
print(results_df.round(3))
results_df.round(3).to_csv("/home/claude/optical-traffic-prediction/results/metrics.csv")

# ---- Plots ----
plt.figure(figsize=(7, 4))
plt.plot(train_losses, label="train loss")
plt.plot(val_losses, label="val loss")
plt.xlabel("epoch")
plt.ylabel("MSE (standardized units)")
plt.title("GRU (from scratch) training curve")
plt.legend()
plt.tight_layout()
plt.savefig("/home/claude/optical-traffic-prediction/results/training_curve.png", dpi=140)
plt.close()

plt.figure(figsize=(11, 4))
n_show = 200
plt.plot(per_link_test_preds["y_true"][:n_show], label="actual", linewidth=1.8)
plt.plot(per_link_test_preds["persistence"][:n_show], label="persistence baseline", alpha=0.7)
plt.plot(per_link_test_preds["ridge"][:n_show], label="ridge regression", alpha=0.7)
plt.plot(per_link_test_preds["gru"][:n_show], label="GRU (from scratch)", alpha=0.9)
plt.xlabel("test timestep (15-min resolution)")
plt.ylabel("traffic (Gbps)")
plt.title("Link L4 — forecast vs actual (test set)")
plt.legend()
plt.tight_layout()
plt.savefig("/home/claude/optical-traffic-prediction/results/forecast_vs_actual.png", dpi=140)
plt.close()

plt.figure(figsize=(6, 4))
results_df["RMSE"].plot(kind="bar", color=["#888", "#aaa", "#4c72b0", "#c44e52"])
plt.ylabel("RMSE (Gbps)")
plt.title("Model comparison (lower is better)")
plt.tight_layout()
plt.savefig("/home/claude/optical-traffic-prediction/results/model_comparison.png", dpi=140)
plt.close()

# save model params + scalers summary for reproducibility notes
np.savez("/home/claude/optical-traffic-prediction/results/gru_weights.npz", **model.params)

print("\nSaved: results/metrics.csv, training_curve.png, forecast_vs_actual.png, model_comparison.png, gru_weights.npz")
