# Day 1 - Model Inference and Debugging

## Objective

Gain hands-on experience with pretrained time series
foundation models through local Chronos-2 inference,
controlled experiments, and input debugging.

## Environment

- OS: Windows
- Python: 3.11.7
- Virtual environment: itsf-env
- GPU: NVIDIA GeForce RTX 3060 Ti (8 GB)
- PyTorch: 2.9.1+cu126
- CUDA runtime used by PyTorch: 12.6
- Model: amazon/chronos-2
- Model interface: Chronos2Pipeline
- Training or fine-tuning: None

## Experimental Data

Synthetic hourly energy consumption data:

y(t) = 100 + 30 * sin(2*pi*t/24) + noise

Gaussian noise with standard deviation 5 was added.
The random seed was fixed at 42.

The full historical context contains 336 observations,
representing 14 days of hourly data.

## First Zero-shot Forecast

- Context length: 336
- Prediction length: 24
- Quantile levels: 0.1, 0.5, 0.9
- Input shape: (336, 3)
- Output shape: (24, 7)
- Initial model loading time: 1646.583 seconds
- Inference time: 0.568 seconds

The initial loading time included downloading the
pretrained model weights of approximately 478 MB.

The model reproduced the main daily seasonal pattern
without task-specific training.

## Controlled Experiments

| Experiment | Context | Horizon | Inference (s) | Mean interval width |
|---|---:|---:|---:|---:|
| A - Reference | 336 | 24 | 0.644780 | 10.795629 |
| B - Long horizon | 336 | 168 | 0.037359 | 10.932872 |
| C - Short context | 12 | 24 | 0.043691 | 63.479633 |

Subsequent model loading time: 1.255 seconds.

All three valid experiments passed output checks:

- Correct number of forecast rows.
- Finite quantile predictions.
- Correct ordering of requested quantiles.

### Main Findings

1. Chronos-2 reproduced daily seasonality over both
   24-hour and 168-hour forecasting horizons.

2. Increasing the forecast horizon by a factor of seven
   increased mean prediction interval width by only
   approximately 1.27% in this synthetic experiment.

3. Reducing the context from 336 to 12 observations
   weakened the recovered seasonal pattern and increased
   mean prediction interval width by a factor of 5.88.

4. Reusing the Hugging Face model cache substantially
   reduced model loading time.

5. First-call overhead is a plausible explanation for
   the slower initial inference. Repeated benchmarks
   are required to confirm this explanation.

## Debugging

Experiment D intentionally removed the target column.

The initial error also reported a missing item_id column
because id_column was not explicitly specified.

After setting id_column="id" and
timestamp_column="timestamp", the expected error was:

ValueError:
df does not contain all expected columns.
Missing columns: {'target'}

This confirmed the importance of matching the input
DataFrame schema with the model API parameters.

## Core Technical Concepts

- Pretrained model weights and model architecture
- Model loading versus model inference
- Hugging Face model caching
- GPU-based inference and CUDA
- Zero-shot forecasting
- Univariate time series forecasting
- Context length and prediction horizon
- Probabilistic forecasting
- Quantile prediction and quantile loss
- Controlled experiments and input validation

## Limitations

These experiments validate model execution, interface
behavior, and qualitative forecasting patterns.

No future ground-truth observations were used to
evaluate forecasting accuracy.

Prediction interval calibration was not evaluated.

The inference timings are single-run measurements
and should not be treated as formal benchmarks.

No real-world industrial data or baseline model
comparison has been evaluated yet.

## Next Step

Day 2: Explore the Chronos-2 architecture, including
scaling, patching, embeddings, Transformer attention,
and the quantile prediction mechanism.
