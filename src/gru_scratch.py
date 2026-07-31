"""
A GRU (Gated Recurrent Unit) implemented from scratch using only NumPy —
forward pass and manually-derived backpropagation-through-time (BPTT).

Why GRU instead of vanilla RNN: vanilla RNNs suffer from vanishing
gradients over long sequences, which is exactly why gated architectures
(LSTM/GRU) are the standard choice for network traffic forecasting in
the literature. GRU is used here over LSTM for a leaner, less
bug-prone implementation while remaining a genuine gated recurrent deep
learning model (3 gates vs LSTM's 4, no separate cell state).

GRU equations (row-vector convention, x_t and h_t are (batch, dim)):
    z_t     = sigmoid(x_t @ Wz + h_{t-1} @ Uz + bz)   # update gate
    r_t     = sigmoid(x_t @ Wr + h_{t-1} @ Ur + br)   # reset gate
    hbar_t  = tanh(x_t @ Wh + (r_t * h_{t-1}) @ Uh + bh)  # candidate state
    h_t     = (1 - z_t) * h_{t-1} + z_t * hbar_t          # new hidden state

We use a many-to-one setup: run the GRU over a window of past traffic
samples, then apply a linear readout on the final hidden state to
forecast the next value(s).
"""

import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class GRUForecaster:
    def __init__(self, input_size, hidden_size, output_size, seed=0):
        rng = np.random.RandomState(seed)
        H, I, O = hidden_size, input_size, output_size

        def init(shape):
            # Xavier/Glorot init
            fan_in = shape[0]
            return rng.randn(*shape) * np.sqrt(1.0 / fan_in)

        self.params = {
            "Wz": init((I, H)), "Uz": init((H, H)), "bz": np.zeros(H),
            "Wr": init((I, H)), "Ur": init((H, H)), "br": np.zeros(H),
            "Wh": init((I, H)), "Uh": init((H, H)), "bh": np.zeros(H),
            "Wy": init((H, O)), "by": np.zeros(O),
        }
        self.H = H

        # Adam optimizer state
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.t = 0

    def forward(self, X):
        """X: (batch, T, input_size). Returns y_pred (batch, output_size)
        and a cache of every timestep needed for BPTT."""
        p = self.params
        batch, T, _ = X.shape
        h = np.zeros((batch, self.H))
        cache = []
        for step in range(T):
            x_t = X[:, step, :]
            z_t = sigmoid(x_t @ p["Wz"] + h @ p["Uz"] + p["bz"])
            r_t = sigmoid(x_t @ p["Wr"] + h @ p["Ur"] + p["br"])
            hbar_t = np.tanh(x_t @ p["Wh"] + (r_t * h) @ p["Uh"] + p["bh"])
            h_prev = h
            h = (1 - z_t) * h + z_t * hbar_t
            cache.append((x_t, h_prev, z_t, r_t, hbar_t))
        y_pred = h @ p["Wy"] + p["by"]
        return y_pred, (cache, h)


    def backward(self, y_true, y_pred, cache_bundle):
        p = self.params
        cache, h_T = cache_bundle
        batch = y_true.shape[0]

        grads = {k: np.zeros_like(v) for k, v in p.items()}

        dy = (y_pred - y_true) / batch          # MSE gradient, averaged
        grads["Wy"] = h_T.T @ dy
        grads["by"] = dy.sum(axis=0)
        dh = dy @ p["Wy"].T

        for x_t, h_prev, z_t, r_t, hbar_t in reversed(cache):
            dz = dh * (hbar_t - h_prev)
            dhbar = dh * z_t
            dh_prev = dh * (1 - z_t)

            dhbar_pre = dhbar * (1 - hbar_t ** 2)
            grads["Wh"] += x_t.T @ dhbar_pre
            grads["Uh"] += (r_t * h_prev).T @ dhbar_pre
            grads["bh"] += dhbar_pre.sum(axis=0)
            d_rh = dhbar_pre @ p["Uh"].T
            dr = d_rh * h_prev
            dh_prev += d_rh * r_t

            dz_pre = dz * z_t * (1 - z_t)
            grads["Wz"] += x_t.T @ dz_pre
            grads["Uz"] += h_prev.T @ dz_pre
            grads["bz"] += dz_pre.sum(axis=0)
            dh_prev += dz_pre @ p["Uz"].T

            dr_pre = dr * r_t * (1 - r_t)
            grads["Wr"] += x_t.T @ dr_pre
            grads["Ur"] += h_prev.T @ dr_pre
            grads["br"] += dr_pre.sum(axis=0)
            dh_prev += dr_pre @ p["Ur"].T

            dh = dh_prev

        return grads

    def adam_step(self, grads, lr=1e-2, beta1=0.9, beta2=0.999, eps=1e-8, clip=5.0):
        self.t += 1
        for k in self.params:
            g = np.clip(grads[k], -clip, clip)
            self.m[k] = beta1 * self.m[k] + (1 - beta1) * g
            self.v[k] = beta2 * self.v[k] + (1 - beta2) * (g ** 2)
            m_hat = self.m[k] / (1 - beta1 ** self.t)
            v_hat = self.v[k] / (1 - beta2 ** self.t)
            self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def predict(self, X):
        y_pred, _ = self.forward(X)
        return y_pred
