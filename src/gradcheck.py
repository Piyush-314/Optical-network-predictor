"""Numerical gradient check for the from-scratch GRU backward pass.
Compares analytical gradients (from BPTT) against finite-difference
approximations. This is standard practice before trusting a hand-derived
backward pass for training."""

import numpy as np
from gru_scratch import GRUForecaster

np.random.seed(0)

model = GRUForecaster(input_size=1, hidden_size=5, output_size=1, seed=1)
X = np.random.randn(3, 6, 1) * 0.5   # small batch, short window
y = np.random.randn(3, 1) * 0.5

y_pred, cache = model.forward(X)
loss = 0.5 * np.mean((y_pred - y) ** 2)
grads = model.backward(y, y_pred, cache)
# backward() divides dy by batch already for the "mean" MSE convention
# used in training; scale check accordingly by using loss = mean(0.5*sq_err)

eps = 1e-5
max_rel_err = 0.0
checked = 0
for name, param in model.params.items():
    it = np.nditer(param, flags=["multi_index"])
    n_checks = 0
    while not it.finished and n_checks < 5:  # sample a few entries per param
        idx = it.multi_index
        orig = param[idx]

        param[idx] = orig + eps
        yp, _ = model.forward(X)
        loss_plus = 0.5 * np.mean((yp - y) ** 2)

        param[idx] = orig - eps
        yp, _ = model.forward(X)
        loss_minus = 0.5 * np.mean((yp - y) ** 2)

        param[idx] = orig
        numerical = (loss_plus - loss_minus) / (2 * eps)
        analytical = grads[name][idx]

        rel_err = abs(numerical - analytical) / (abs(numerical) + abs(analytical) + 1e-8)
        max_rel_err = max(max_rel_err, rel_err)
        checked += 1
        n_checks += 1
        it.iternext()

print(f"Checked {checked} parameter entries across all gates.")
print(f"Max relative error: {max_rel_err:.2e}")
print("PASS (backward pass matches numerical gradient)" if max_rel_err < 1e-4 else "FAIL — check derivation")
