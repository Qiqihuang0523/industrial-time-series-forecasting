# Industrial Time Series Forecasting with Chronos-2

## Objective

Gain practical experience with pretrained time series
foundation models for industrial forecasting.

Duration: 5 days, 2 hours per day.

## Background

- Data Science and Machine Learning
- Predictive Maintenance
- Industrial Time Series Analysis
- Mathematical Optimization

## Dataset

UCI Steel Industry Energy Consumption Dataset.

## Learning Roadmap

### Day 1 - Model Inference & Debugging

- Set up an independent Python environment.
- Understand Hugging Face, model code and model weights.
- Load and run Chronos-2 locally.
- Perform zero-shot forecasting.
- Experiment with input and forecasting parameters.
- Verify and document model behavior.

### Day 2 - Model Architecture & Core Mechanisms

- Understand the Transformer encoder.
- Explore patching and input representations.
- Understand attention and group attention.
- Inspect model configuration and inference flow.

### Day 3 - Real-world Industrial Forecasting

- Explore and prepare the industrial energy dataset.
- Define chronological training and evaluation periods.
- Perform univariate zero-shot forecasting.
- Implement a Seasonal Naive baseline.

### Day 4 - Advanced Forecasting & Evaluation

- Explore multivariate forecasting.
- Explore past and known-future covariates.
- Compare forecasting configurations.
- Evaluate MAE, RMSE and probabilistic forecasts.
- Avoid data leakage and analyze model limitations.

### Day 5 - Reproducibility & Career Preparation

- Consolidate reproducible experiments.
- Document results and limitations.
- Prepare the GitHub project README.
- Summarize technical interview questions.
- Prepare a learning report and CV project description.

## Scope

- Free and open-source tools.
- Local CPU or GPU inference.
- No model training from scratch.
- No fine-tuning or complex deployment.

## Learning Principles

Purpose-first, challenge-driven, learning by doing,
terminology-friendly and evidence-based evaluation.

## References

- https://huggingface.co/amazon/chronos-2
- https://github.com/amazon-science/chronos-forecasting
- https://arxiv.org/abs/2510.15821
- https://archive.ics.uci.edu/dataset/851/steel+industry+energy+consumption

## Progress Log

### Day 1 - Completed

Completed:

- Independent repository and Python environment.
- GPU-enabled PyTorch and Chronos-2 installation.
- First zero-shot probabilistic forecast.
- Context-length and forecast-horizon experiments.
- Model caching and input debugging.
- Forecast visualization and output validation.

Results: docs/DAY01_RESULTS.md

Remaining evaluation tasks:

- Real-world industrial forecasting.
- Seasonal Naive baseline comparison.
- Forecast accuracy and interval calibration.
- Multivariate and covariate-informed forecasting.

Next: Day 2 - Model Architecture & Core Mechanisms.
