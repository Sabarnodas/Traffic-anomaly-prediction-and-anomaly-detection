# Unified Baseline Comparison

## Caveat

Absolute metrics are directly comparable inside the same benchmark regime only. The official paper benchmark is the frozen relaxed-window split; complete-window models are kept as secondary reference baselines because they use a different node set and time window.

## Forecasting Baselines

| Model | Family | Regime | Scope | Test MAE | Test RMSE | Test MAPE | MAE vs Naive | RMSE vs Naive | MAPE vs Naive |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| hist_gradient_boosting_relaxed | non_graph_tabular | relaxed_window | official_relaxed_benchmark | 26.395 | 39.820 | 0.200 | 0.349 | 0.313 | 0.233 |
| stgcn_relaxed_window | graph_neural_network | relaxed_window | official_relaxed_benchmark | 117.332 | 183.505 | 0.794 | 0.294 | 0.192 | 0.479 |
| stgcn_complete_window | graph_neural_network | complete_window | secondary_complete_window | 67.636 | 144.795 | 0.187 | 0.187 | 0.164 | 0.132 |
| dcrnn_complete_window | graph_recurrent_network | complete_window | secondary_complete_window | 78.223 | 171.343 | 0.231 | 0.060 | 0.011 | -0.070 |

## Anomaly Baselines

| Detector | Family | Regime | Scope | Rows Scored | Anomaly Count | Anomaly Rate |
|---|---|---|---|---:|---:|---:|
| seasonal_median_mad | historical_profile | full_history | broad_historical_reference | 1026144 | 46074 | 0.044900 |
| stgcn_relaxed_residual_detector | forecast_residual | relaxed_window | official_relaxed_benchmark | 67308 | 142 | 0.002110 |
