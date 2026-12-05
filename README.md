# industrial-time-series-forecasting
Industrial time series forecasting with pretrained foundation models using Chronos-2.

## Project Overview

This project explores pretrained time series foundation
models for industrial forecasting, using Chronos-2.

The goal is to investigate zero-shot forecasting,
probabilistic predictions, multivariate forecasting,
and covariate-informed forecasting in industrial
energy applications.

## Technology Stack

Python, PyTorch, CUDA, Hugging Face, Chronos-2,
pandas, NumPy, Matplotlib, Git and GitHub.

## Environment Setup

Create a Python 3.11 virtual environment and activate it.

For the tested NVIDIA GPU configuration, install:

    python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126
    python -m pip install -r requirements.txt

Other hardware configurations may require a different
PyTorch build.

## Run Day 1 Experiments

Run from the repository root:

    python experiments/day01_first_forecast.py
    python experiments/day01_model_debugging.py

The model weights are downloaded from Hugging Face
on the first run and cached locally.

## Current Progress

Day 1 completed: model inference and debugging.

- Local GPU inference with Chronos-2.
- Univariate zero-shot forecasting.
- Probabilistic forecasts with quantile outputs.
- Controlled context-length and forecast-horizon experiments.
- Input validation and debugging.

### Day 1 Forecast

![Chronos-2 zero-shot forecast](results/day01_forecast.png)

### Controlled Experiments

![Context and horizon experiments](results/day01_debugging.png)

See [Day 1 experimental results](docs/DAY01_RESULTS.md)
for detailed findings and limitations.

## Learning Roadmap

See [LEARNING_PLAN.md](LEARNING_PLAN.md).

## References

- https://huggingface.co/amazon/chronos-2
- https://github.com/amazon-science/chronos-forecasting
