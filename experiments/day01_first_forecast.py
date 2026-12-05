
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from chronos import Chronos2Pipeline


# 1. Generate synthetic industrial energy data
rng = np.random.default_rng(42)

n = 14 * 24
t = np.arange(n)

energy = (
    100
    + 30 * np.sin(2 * np.pi * t / 24)
    + rng.normal(0, 5, n)
)

context_df = pd.DataFrame({
    "id": "steel_plant_01",
    "timestamp": pd.date_range(
        start="2026-01-01",
        periods=n,
        freq="h"
    ),
    "target": energy
})

print("Input shape:", context_df.shape)
print(context_df.head())


# 2. Load the pretrained model
device = "cuda" if torch.cuda.is_available() else "cpu"

print("\nLoading Chronos-2 on:", device)

start = time.perf_counter()

pipeline = Chronos2Pipeline.from_pretrained(
    "amazon/chronos-2",
    device_map=device
)

print("Model loading time:", time.perf_counter() - start)


# 3. Generate zero-shot forecasts
start = time.perf_counter()

pred_df = pipeline.predict_df(
    context_df,
    prediction_length=24,
    quantile_levels=[0.1, 0.5, 0.9],
    id_column="id",
    timestamp_column="timestamp",
    target="target"
)

if device == "cuda":
    torch.cuda.synchronize()

print("\nInference time:", time.perf_counter() - start)
print("Output shape:", pred_df.shape)
print("Output columns:", pred_df.columns.tolist())
print(pred_df.head())


# 4. Save forecast results
pred_df.to_csv(
    "results/day01_forecast.csv",
    index=False
)


# 5. Visualize the forecast
plt.figure(figsize=(12, 5))

plt.plot(
    context_df["timestamp"],
    context_df["target"],
    label="Historical data",
    color="steelblue"
)

plt.plot(
    pred_df["timestamp"],
    pred_df["0.5"],
    label="Median forecast",
    color="darkorange"
)

plt.fill_between(
    pred_df["timestamp"],
    pred_df["0.1"],
    pred_df["0.9"],
    alpha=0.2,
    color="darkorange",
    label="80% prediction interval"
)

plt.axvline(
    context_df["timestamp"].iloc[-1],
    linestyle="--",
    color="gray"
)

plt.title("Chronos-2 Zero-shot Energy Forecast")
plt.xlabel("Time")
plt.ylabel("Energy consumption (synthetic units)")
plt.legend()
plt.tight_layout()

plt.savefig(
    "results/day01_forecast.png",
    dpi=150
)

plt.show()
