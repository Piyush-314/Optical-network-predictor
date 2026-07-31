"""
PyTorch reference implementation of the same GRU traffic forecaster.

This mirrors gru_scratch.py's architecture (single-layer GRU, hidden_size=16,
many-to-one linear readout) but uses torch.nn.GRU + autograd instead of the
hand-derived BPTT. Run this locally (not executed in this dev environment,
which has no internet access to install torch) to sanity-check that the
from-scratch model's results are consistent with the standard framework
implementation, and to get a version you can iterate on quickly.

    pip install torch

    python gru_pytorch_reference.py
"""

import numpy as np
import torch
import torch.nn as nn

from data_utils import load_traffic, train_val_test_split, make_windows, Standardizer

WINDOW = 48
HORIZON = 1
HIDDEN = 16
EPOCHS = 40
BATCH_SIZE = 64
LR = 5e-3


class GRUForecaster(nn.Module):
    def __init__(self, input_size=1, hidden_size=HIDDEN, output_size=HORIZON):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
        self.readout = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # x: (batch, T, input_size)
        _, h_n = self.gru(x)          # h_n: (1, batch, hidden_size)
        h_final = h_n.squeeze(0)      # (batch, hidden_size)
        return self.readout(h_final)


def build_pooled(split_df, links, scalers=None, fit_scalers=False):
    Xs, ys = [], []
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
    X_all = np.concatenate(Xs, axis=0)[..., None].astype(np.float32)
    y_all = np.concatenate(ys, axis=0).astype(np.float32)
    return X_all, y_all, scalers


def main():
    df = load_traffic("../data/traffic_matrix.csv")
    train_df, val_df, test_df = train_val_test_split(df)
    links = df.columns.tolist()

    X_train, y_train, scalers = build_pooled(train_df, links, fit_scalers=True)
    X_val, y_val, _ = build_pooled(val_df, links, scalers=scalers)
    X_test, y_test, _ = build_pooled(test_df, links, scalers=scalers)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = GRUForecaster().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()

    X_train_t = torch.from_numpy(X_train).to(device)
    y_train_t = torch.from_numpy(y_train).to(device)
    X_val_t = torch.from_numpy(X_val).to(device)
    y_val_t = torch.from_numpy(y_val).to(device)

    n_train = X_train_t.shape[0]
    best_val = float("inf")
    best_state = None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(n_train)
        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, n_train, BATCH_SIZE):
            idx = perm[start:start + BATCH_SIZE]
            xb, yb = X_train_t[idx], y_train_t[idx]
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            epoch_loss += loss.item()
            n_batches += 1

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(X_val_t), y_val_t).item()
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d}  train_loss={epoch_loss / n_batches:.5f}  val_loss={val_loss:.5f}")

    model.load_state_dict(best_state)
    model.eval()
    X_test_t = torch.from_numpy(X_test).to(device)
    y_test_t = torch.from_numpy(y_test).to(device)
    with torch.no_grad():
        test_pred = model(X_test_t)
        test_rmse = torch.sqrt(loss_fn(test_pred, y_test_t) * 2).item()  # loss_fn is MSE
    print(f"\nTest RMSE (standardized units): {test_rmse:.4f}")


if __name__ == "__main__":
    main()
