# Deep Learning-Based Traffic Prediction for Proactive Resource Provisioning in Optical Backbone Networks

**A prototype exploring ML/DL for optical network traffic forecasting and its
downstream use in resource provisioning decisions.**

This project is an exploratory prototype that investigates the use of Machine
Learning (ML) and Deep Learning (DL) for traffic prediction and proactive
resource allocation in optical backbone networks. It focuses on the specific
challenges of traffic forecasting and its application to Routing and Spectrum
Assignment (RSA) / Routing and Wavelength Assignment (RWA) decisions. The
prototype is scoped as a proof-of-concept, demonstrating the methodology and
potential benefits rather than being a production-ready system.

---

## 1. Motivation and background

Modern optical backbone networks (IP-over-WDM / Elastic Optical Networks)
carry traffic whose demand fluctuates significantly over time — diurnal
business-hour peaks, weekly patterns, and occasional bursts from
re-routing or flash-crowd events. Two related but distinct resource
provisioning problems exist in the literature:

- **RWA (Routing and Wavelength Assignment)**: in fixed-grid WDM networks,
  assign a route and a discrete wavelength channel to each traffic demand.
- **RSA (Routing and Spectrum Assignment)**: the equivalent problem in
  Elastic Optical Networks (EONs), where spectrum is divided into
  fine-grained frequency slots instead of fixed wavelength channels,
  giving more flexible (but more complex) resource allocation.

Traditionally, both are handled **reactively** — capacity is
provisioned/reconfigured after congestion is observed or via static
worst-case over-provisioning. Because reconfiguring lightpaths (adding a
wavelength/spectrum slot, or triggering RSA) has real lead time,
**proactive** provisioning driven by a traffic forecast can reduce both
congestion (under-provisioning) and wasted capacity (over-provisioning) —
this is the specific mechanism this project explores.

This prototype focuses on the **traffic prediction** piece and one simple
downstream RWA-style provisioning decision (discrete wavelength channels),
as a first step toward the more general RSA setting.

## 2. Data

I did not have access to a real operator traffic matrix (e.g. Abilene,
GÉANT — the standard public datasets used in this literature) in the
development environment, so I generated **synthetic 15-minute-resolution
traffic data for 6 backbone links over 40 days**, calibrated to reproduce
the statistical properties known to characterize real backbone traffic:

- Diurnal periodicity (two business-hour peaks)
- Weekly periodicity (weekend traffic dip)
- A slow upward trend (traffic growth)
- Autocorrelated (non-white) noise
- A shared latent "congestion" factor correlating nearby links
- Occasional sharp bursts (failover / flash-crowd events)

See `data/generate_traffic.py`. This is a standard fallback in networking
research when real operator data isn't available (synthetic traffic
generators, e.g. gravity-model-based, are commonly used and calibrated
against Abilene-style statistics). **Next step if selected**: replace this
generator with the real Abilene/GÉANT traffic matrix.

## 3. Model: GRU implemented from scratch (NumPy)

Rather than call `torch.nn.GRU()`, I implemented a **Gated Recurrent Unit
from scratch** — forward pass and manually-derived backpropagation-through-time
(BPTT) — using only NumPy (`src/gru_scratch.py`). This was a deliberate choice
to demonstrate understanding of *why* recurrent gating works, not just how to
call a framework:

```
z_t    = sigmoid(x_t Wz + h_{t-1} Uz + bz)     # update gate
r_t    = sigmoid(x_t Wr + h_{t-1} Ur + br)     # reset gate
h~_t   = tanh(x_t Wh + (r_t * h_{t-1}) Uh + bh) # candidate state
h_t    = (1 - z_t) * h_{t-1} + z_t * h~_t       # new hidden state
```

GRU (3 gates) was chosen over LSTM (4 gates + separate cell state) to keep
the from-scratch derivation tractable and less error-prone, while still
being a genuine gated recurrent architecture that addresses the vanishing-
gradient problem of vanilla RNNs on longer sequences.

**Correctness check**: `src/gradcheck.py` compares the analytical BPTT
gradients against numerical (finite-difference) gradients across all gate
parameters. Max relative error: **2.9e-8** — confirms the hand-derived
backward pass is correct before trusting it for training.

Training uses Adam (also implemented manually) with gradient clipping and
early stopping on a validation split.

## 4. Setup

- **Input**: 48-step sliding window (12 hours of 15-min history) per link
- **Target**: next 15-minute traffic value
- **Model shared across all 6 links** (pooled training, per-link
  standardization) — this is closer to how an operator would want a single
  model to generalize across links rather than training one model per link
- **Baselines for comparison**: persistence (naive last-value), moving
  average, and Ridge regression on the same windowed features

## 5. Results (held-out test set, averaged across all 6 links)

| Model | MAE | RMSE | MAPE (%) |
|---|---|---|---|
| GRU (from scratch) | **0.92** | **1.51** | **4.15** |
| Ridge regression | 1.34 | 1.95 | 5.97 |
| Persistence (naive) | 2.77 | 4.50 | 9.03 |
| Moving average | 14.57 | 19.72 | 61.57 |

The GRU reduces RMSE by ~66% relative to the persistence baseline and
outperforms a linear (Ridge) model, indicating it's capturing nonlinear
structure (the diurnal/weekly seasonality interaction and burst dynamics)
that the linear baseline can't.

See `results/forecast_vs_actual.png`, `results/training_curve.png`,
`results/model_comparison.png`.

## 6. From prediction to provisioning decision

A forecast is only useful if it changes what the network does. To make this
concrete (`src/resource_allocation.py`), I used the model's predictions to
drive a simple discrete-wavelength provisioning policy (40 Gbps/channel,
15% safety margin) and compared it against a reactive policy that
provisions based on the last-observed value:

| Policy | Congestion rate (demand > provisioned capacity) | Avg. idle capacity |
|---|---|---|
| Reactive (persistence-based) | 1.07% | 25.34 Gbps |
| Proactive (GRU-based) | **0.00%** | 25.34 Gbps |

At essentially the same provisioning cost, the proactive policy eliminates
observed congestion events entirely on this test data — a small,
concrete illustration of why traffic prediction matters for RSA/RWA
decisions, not just as a standalone forecasting exercise.

See `results/rsa_provisioning_comparison.png`.

## 7. Limitations and honest next steps

- Data is synthetic, not real operator traffic — results should be
  read as a proof of methodology, not a claim about real network performance.
- The provisioning demo is a simplified discrete-wavelength (RWA-style)
  policy, not full RSA with fragmentation-aware spectrum slot allocation.
- No physical-layer modeling (QoT/OSNR, e.g. via the GN model) — traffic
  prediction is treated independently of transmission quality.
- With real data access and simulator access, natural next steps: validate
  against Abilene/GÉANT traffic matrices, integrate with an open-source
  optical network simulator (e.g. GNPy) for physical-layer realism, and
  extend the provisioning demo to true RSA with spectrum fragmentation.

## Project structure

```
data/generate_traffic.py     # synthetic backbone traffic generator
src/data_utils.py            # windowing, train/val/test split, standardization
src/gru_scratch.py           # GRU forward pass + hand-derived BPTT (NumPy)
src/gradcheck.py             # numerical gradient check vs analytical BPTT
src/train.py                 # trains GRU + baselines, produces all metrics/plots
src/resource_allocation.py   # forecast -> provisioning decision (RWA-style demo)
src/gru_pytorch_reference.py # equivalent PyTorch implementation (for local runs)
results/                     # metrics.csv, plots, saved weights
```

## Reproducing

```
pip install numpy pandas matplotlib scikit-learn
python data/generate_traffic.py
python src/gradcheck.py       # sanity check the backward pass
python src/train.py           # train GRU + baselines, generate results/
python src/resource_allocation.py
```#   O p t i c a l - n e t w o r k - p r e d i c t o r  
 