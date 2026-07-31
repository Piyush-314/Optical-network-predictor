"""Utilities for loading traffic data and building sliding-window
sequences for time-series forecasting."""

import numpy as np
import pandas as pd


def load_traffic(path):
    df = pd.read_csv(path, index_col="timestamp", parse_dates=True)
    return df


def train_val_test_split(df, val_frac=0.15, test_frac=0.15):
    n = len(df)
    n_test = int(n * test_frac)
    n_val = int(n * val_frac)
    n_train = n - n_val - n_test
    return df.iloc[:n_train], df.iloc[n_train:n_train + n_val], df.iloc[n_train + n_val:]


def make_windows(series, window, horizon=1):
    """Turn a 1D array into (X, y) sliding-window supervised pairs.
    X[i] = series[i : i+window], y[i] = series[i+window : i+window+horizon]
    """
    X, y = [], []
    for i in range(len(series) - window - horizon + 1):
        X.append(series[i:i + window])
        y.append(series[i + window:i + window + horizon])
    return np.array(X), np.array(y)


class Standardizer:
    """Fit on training data only, apply everywhere (avoids leakage)."""

    def fit(self, x):
        self.mean = np.mean(x)
        self.std = np.std(x) + 1e-8
        return self

    def transform(self, x):
        return (x - self.mean) / self.std

    def inverse(self, x):
        return x * self.std + self.mean
