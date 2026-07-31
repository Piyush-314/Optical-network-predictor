"""
Synthetic backbone network traffic generator.

Real IP/optical backbone traffic (e.g. Abilene, GEANT traffic matrices) is
known from the networking literature to exhibit:
    1. Strong diurnal (24h) periodicity - business-hour peaks
    2. Weekly periodicity - lower weekend traffic
    3. A slow upward trend (traffic growth over time)
    4. Autocorrelated noise (traffic doesn't jump randomly tick to tick)
    5. Occasional congestion bursts (flash-crowd / re-routing events)
    6. Correlation between links that share physical routes

Lack of proper open source Abilene/GEANT traffic
matrices in this environment, so we generate synthetic traffic that
reproduces these known statistical properties. This is a standard and
defensible approach in networking research when real operator data is
not available (it's explicitly how synthetic traffic matrices are
motivated in papers using the gravity model / Abilene-calibrated
generators).
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N_LINKS = 6          # number of network links (node-pairs) being tracked
N_DAYS = 40           # total days of data
SAMPLES_PER_DAY = 96  # 15-minute granularity (standard for traffic matrices)
N = N_DAYS * SAMPLES_PER_DAY

LINK_NAMES = [f"L{i+1}" for i in range(N_LINKS)]

t = np.arange(N)
time_of_day = (t % SAMPLES_PER_DAY) / SAMPLES_PER_DAY          # 0..1
day_index = t // SAMPLES_PER_DAY
day_of_week = day_index % 7                                     # 0=Mon

# Shared "network mood" factor - correlates traffic across links that
# share physical fiber routes (a realistic effect: congestion on one
# link often coincides with congestion on adjacent links).
shared_latent = np.zeros(N)
shared_latent[0] = 0.0
phi = 0.98
for i in range(1, N):
    shared_latent[i] = phi * shared_latent[i - 1] + np.random.normal(0, 0.15)

traffic = {}
base_capacities = np.random.uniform(60, 100, N_LINKS)  # Gbps-scale baseline

for idx, link in enumerate(LINK_NAMES):
    base = base_capacities[idx]

    # diurnal pattern: two peaks (morning/evening business hours)
    diurnal = (
        0.5 * np.exp(-((time_of_day - 0.42) ** 2) / (2 * 0.03 ** 2))
        + 0.65 * np.exp(-((time_of_day - 0.78) ** 2) / (2 * 0.04 ** 2))
        + 0.15
    )

    # weekend dip
    weekend_factor = np.where(day_of_week >= 5, 0.55, 1.0)

    # slow upward trend (traffic growth over the 40-day window)
    trend = 1.0 + 0.004 * day_index

    # per-link phase/scale jitter so links aren't identical
    phase_shift = np.random.uniform(-0.02, 0.02)
    scale_jitter = np.random.uniform(0.85, 1.15)

    signal = base * diurnal * weekend_factor * trend * scale_jitter

    # link-specific AR(1) noise + shared latent congestion factor
    local_noise = np.zeros(N)
    for i in range(1, N):
        local_noise[i] = 0.85 * local_noise[i - 1] + np.random.normal(0, 0.6)

    congestion_boost = 1.0 + 0.25 * np.random.uniform(0.5, 1.5) * np.clip(shared_latent, 0, None)

    values = signal * congestion_boost + local_noise
    values = np.clip(values, 1.0, None)  # traffic can't go negative

    # rare sharp bursts (flash-crowd / failover reroute events)
    n_bursts = np.random.randint(3, 7)
    burst_locs = np.random.choice(N, n_bursts, replace=False)
    for loc in burst_locs:
        width = np.random.randint(2, 6)
        end = min(loc + width, N)
        values[loc:end] += np.random.uniform(20, 45)

    traffic[link] = values

timestamps = pd.date_range("2026-06-01", periods=N, freq="15min")
df = pd.DataFrame(traffic, index=timestamps)
df.index.name = "timestamp"
df.to_csv("/home/claude/optical-traffic-prediction/data/traffic_matrix.csv")

print(f"Generated {df.shape[0]} timesteps x {df.shape[1]} links")
print(df.describe().T[["mean", "std", "min", "max"]])