
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from chronos import Chronos2Pipeline


# Generate the same historical data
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


# Load the model only once
device = "cuda" if torch.cuda.is_available() else "cpu"

start = time.perf_counter()

pipeline = Chronos2Pipeline.from_pretrained(
    "amazon/chronos-2",
    device_map=device
)

print("Model loading time:", time.perf_counter() - start)


# Define controlled experiments
experiments = {
    "A_reference": (336, 24),
    "B_long_horizon": (336, 168),
    "C_short_context": (12, 24)
}

summary = []

fig, axes = plt.subplots(3, 1, figsize=(13, 10))

for ax, (name, settings) in zip(axes, experiments.items()):

    context_length, prediction_length = settings

    model_input = context_df.tail(context_length)

    start = time.perf_counter()

    pred = pipeline.predict_df(
        model_input,
        prediction_length=prediction_length,
        quantile_levels=[0.1, 0.5, 0.9],
        id_column="id",
        timestamp_column="timestamp",
        target="target"
    )

    if device == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    interval_width = pred["0.9"] - pred["0.1"]

    # Validate model output
    assert len(pred) == prediction_length
    assert np.isfinite(
        pred[["0.1", "0.5", "0.9"]].to_numpy()
    ).all()

    assert (pred["0.1"] <= pred["0.5"]).all()
    assert (pred["0.5"] <= pred["0.9"]).all()

    summary.append({
        "experiment": name,
        "context_length": len(model_input),
        "prediction_length": prediction_length,
        "output_rows": len(pred),
        "inference_seconds": elapsed,
        "mean_interval_width": interval_width.mean()
    })

    pred.to_csv(f"results/day01_{name}.csv", index=False)

    # Visualize
    ax.plot(
        model_input["timestamp"],
        model_input["target"],
        label="Historical input"
    )

    ax.plot(
        pred["timestamp"],
        pred["0.5"],
        color="darkorange",
        label="Median forecast"
    )

    ax.fill_between(
        pred["timestamp"],
        pred["0.1"],
        pred["0.9"],
        color="darkorange",
        alpha=0.2
    )

    ax.axvline(
        model_input["timestamp"].iloc[-1],
        color="gray",
        linestyle="--"
    )

    ax.set_title(name)
    ax.legend()


# Print and save experimental results
summary_df = pd.DataFrame(summary)

print("\nExperiment summary:")
print(summary_df.to_string(index=False))

summary_df.to_csv(
    "results/day01_experiment_summary.csv",
    index=False
)


# Experiment D: intentionally invalid input
print("\nExperiment D: Invalid Input")

try:
    invalid_df = context_df.drop(columns=["target"])

    pipeline.predict_df(
    invalid_df,
    prediction_length=24,
    id_column="id",
    timestamp_column="timestamp",
    target="target"
)

except Exception as error:
    print("Error type:", type(error).__name__)
    print("Error message:", error)


plt.tight_layout()

plt.savefig(
    "results/day01_debugging.png",
    dpi=150
)

plt.show()
