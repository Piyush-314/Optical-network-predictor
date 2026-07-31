"""
Downstream application: proactive vs reactive wavelength provisioning.

This connects the forecasting model to an actual Routing & Spectrum
Assignment (RSA)-style decision, which is the point of predicting
traffic in the first place — a forecast is only useful if it changes
what the network does.

Setup:
    - Each link is provisioned in discrete wavelength channels
      (e.g. 40 Gbps per wavelength, a common WDM channel rate).
    - A "congestion event" happens when actual traffic exceeds the
      currently provisioned capacity (utilization > 100%) — this is
      the packet-loss / blocking regime we want to avoid, since adding
      a wavelength takes lead time on real hardware.
    - REACTIVE policy: provision capacity based on the persistence
      baseline (assume next step ~ last observed step). This mimics
      how a purely threshold/reactive controller behaves.
    - PROACTIVE policy: provision capacity based on the GRU forecast.

We compare how often each policy leads to a congestion event, and how
much *idle* (wasted) capacity each policy provisions on average — the
classic under-provisioning vs over-provisioning trade-off in RSA.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_utils import load_traffic, train_val_test_split, make_windows, Standardizer
from gru_scratch import GRUForecaster

WAVELENGTH_CAPACITY = 40.0   # Gbps per wavelength channel
SAFETY_MARGIN = 1.15         # provision 15% headroom above the forecast/estimate
WINDOW = 48

df = load_traffic("/home/claude/optical-traffic-prediction/data/traffic_matrix.csv")
_, _, test_df = train_val_test_split(df)
links = df.columns.tolist()

weights = np.load("/home/claude/optical-traffic-prediction/results/gru_weights.npz")
model = GRUForecaster(input_size=1, hidden_size=16, output_size=1, seed=0)
for k in model.params:
    model.params[k] = weights[k]

# rebuild the same standardizers used at train time (fit on train split,
# not test — recompute here for a clean standalone script)
train_df, _, _ = train_val_test_split(df)
scalers = {link: Standardizer().fit(train_df[link].values.astype(np.float64)) for link in links}


def wavelengths_needed(demand_gbps):
    return np.ceil(np.maximum(demand_gbps, 0) * SAFETY_MARGIN / WAVELENGTH_CAPACITY)


summary_rows = []
for link in links:
    series = test_df[link].values.astype(np.float64)
    sc = scalers[link]
    norm = sc.transform(series)
    X_l, y_l = make_windows(norm, WINDOW, 1)
    y_true_raw = sc.inverse(y_l[:, 0])

    # reactive: provision based on last observed value (persistence)
    reactive_estimate = sc.inverse(X_l[:, -1])
    reactive_wl = wavelengths_needed(reactive_estimate)
    reactive_capacity = reactive_wl * WAVELENGTH_CAPACITY

    # proactive: provision based on GRU forecast
    gru_pred, _ = model.forward(X_l[..., None])
    proactive_estimate = sc.inverse(gru_pred[:, 0])
    proactive_wl = wavelengths_needed(proactive_estimate)
    proactive_capacity = proactive_wl * WAVELENGTH_CAPACITY

    reactive_congestion = np.mean(y_true_raw > reactive_capacity) * 100
    proactive_congestion = np.mean(y_true_raw > proactive_capacity) * 100

    reactive_idle = np.mean(reactive_capacity - y_true_raw)
    proactive_idle = np.mean(proactive_capacity - y_true_raw)

    summary_rows.append({
        "link": link,
        "reactive_congestion_%": reactive_congestion,
        "proactive_congestion_%": proactive_congestion,
        "reactive_avg_idle_Gbps": reactive_idle,
        "proactive_avg_idle_Gbps": proactive_idle,
    })

summary = pd.DataFrame(summary_rows).set_index("link")
print(summary.round(2))
summary.round(2).to_csv("/home/claude/optical-traffic-prediction/results/rsa_provisioning_summary.csv")

avg = summary.mean(numeric_only=True)
print("\n=== Averaged across all links ===")
print(avg.round(2))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
summary[["reactive_congestion_%", "proactive_congestion_%"]].plot(kind="bar", ax=ax[0])
ax[0].set_ylabel("% of timesteps with congestion (demand > provisioned)")
ax[0].set_title("Congestion rate: reactive vs proactive")
ax[0].tick_params(axis="x", rotation=45)

summary[["reactive_avg_idle_Gbps", "proactive_avg_idle_Gbps"]].plot(kind="bar", ax=ax[1])
ax[1].set_ylabel("avg idle provisioned capacity (Gbps)")
ax[1].set_title("Over-provisioning: reactive vs proactive")
ax[1].tick_params(axis="x", rotation=45)

plt.tight_layout()
plt.savefig("/home/claude/optical-traffic-prediction/results/rsa_provisioning_comparison.png", dpi=140)
plt.close()
print("\nSaved: results/rsa_provisioning_summary.csv, rsa_provisioning_comparison.png")
