# Strict Ablation Suite

## Caveat

The strict ablation suite keeps the official frozen relaxed benchmark as the primary comparison. The complete-window STGCN remains a regime reference only, because its node set and time span differ from the relaxed benchmark.

## Forecasting Ablations

| Variant | Regime | Edge Variant | Test MAE | Test RMSE | Test MAPE | MAE vs Naive | RMSE vs Naive | Notes |
|---|---|---|---:|---:|---:|---:|---:|---|
| stgcn_complete_window_regime | complete_window | complete_window_reference | 67.636 | 144.795 | 0.187 | 0.187 | 0.164 | Regime ablation reference using only fully observed nodes in the short complete campaign. |
| stgcn_relaxed_without_enriched_edges | relaxed_window | base_topology_only | 120.593 | 182.235 | 1.021 | 0.274 | 0.198 | Removes roadway-continuation, two-hop, and training-similarity edges from the relaxed graph. |
| stgcn_relaxed_full_model | relaxed_window | enriched_topology_plus_similarity | 117.332 | 183.505 | 0.794 | 0.294 | 0.192 | Full relaxed STGCN with controlled missingness and enriched adjacency. |

## Attribution Ablations

| Variant | Pair Context | DFAI | Anomalies | Typed Rows | Typed Rate | Directional | Localized | Isolated | High Confidence | Notes |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| residual_only_without_attribution_layer | False | False | 142 | 0 | 0.000 | 0 | 0 | 0 | 0 | Raw residual detector output without pairing or DFAI-based typing. |
| pair_context_only_without_dfai | True | False | 142 | 142 | 1.000 | 0 | 44 | 94 | 4 | Directional pair context enabled, but DFAI imbalance evidence removed. |
| pair_context_plus_dfai_full_model | True | True | 142 | 142 | 1.000 | 9 | 35 | 94 | 4 | Full residual attribution layer with directional pairing and DFAI thresholds. |
