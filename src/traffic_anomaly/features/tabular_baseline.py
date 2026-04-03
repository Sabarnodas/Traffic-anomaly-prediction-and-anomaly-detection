from __future__ import annotations

import numpy as np
import pandas as pd

from traffic_anomaly.pipelines.train_stgcn_relaxed_baseline import MaskedWindowedSplit


def build_tabular_baseline_features(split: MaskedWindowedSplit) -> pd.DataFrame:
    x = split.x
    y = split.y
    y_mask = split.y_mask
    timestamps = pd.to_datetime(pd.Series(split.target_timestamps), errors="raise")

    if x.ndim != 4 or x.shape[-1] != 2:
        raise ValueError("split.x must have shape [samples, input_length, node_count, 2].")

    samples, input_length, node_count, _ = x.shape
    lag_positions = {
        "lag_1_volume": input_length - 1,
        "lag_2_volume": max(input_length - 2, 0),
        "lag_3_volume": max(input_length - 3, 0),
        "lag_6_volume": max(input_length - 6, 0),
        "lag_12_volume": 0,
    }

    rows: list[dict[str, object]] = []
    for sample_idx in range(samples):
        ts_hour = timestamps.iloc[sample_idx]
        volume_window = x[sample_idx, :, :, 0]
        mask_window = x[sample_idx, :, :, 1]
        target_values = y[sample_idx]
        target_mask = y_mask[sample_idx]

        for node_idx in range(node_count):
            if target_mask[node_idx] <= 0:
                continue

            node_volume = volume_window[:, node_idx]
            node_mask = mask_window[:, node_idx]
            rows.append(
                {
                    "sample_index": int(sample_idx),
                    "ts_hour": ts_hour,
                    "date": str(ts_hour.date()),
                    "hour": int(ts_hour.hour),
                    "day_of_week": int(ts_hour.dayofweek),
                    "window_node_index": int(node_idx),
                    "lag_1_volume": float(node_volume[lag_positions["lag_1_volume"]]),
                    "lag_2_volume": float(node_volume[lag_positions["lag_2_volume"]]),
                    "lag_3_volume": float(node_volume[lag_positions["lag_3_volume"]]),
                    "lag_6_volume": float(node_volume[lag_positions["lag_6_volume"]]),
                    "lag_12_volume": float(node_volume[lag_positions["lag_12_volume"]]),
                    "rolling_mean_3": float(node_volume[-3:].mean()),
                    "rolling_mean_6": float(node_volume[-6:].mean()),
                    "rolling_mean_12": float(node_volume.mean()),
                    "rolling_std_6": float(node_volume[-6:].std()),
                    "rolling_std_12": float(node_volume.std()),
                    "observed_frac_3": float(node_mask[-3:].mean()),
                    "observed_frac_6": float(node_mask[-6:].mean()),
                    "observed_frac_12": float(node_mask.mean()),
                    "target_volume": float(target_values[node_idx]),
                }
            )
    return pd.DataFrame(rows)


def regression_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict[str, float]:
    actual_arr = np.asarray(actual, dtype=np.float32)
    pred_arr = np.asarray(predicted, dtype=np.float32)
    mae = float(np.mean(np.abs(pred_arr - actual_arr)))
    rmse = float(np.sqrt(np.mean((pred_arr - actual_arr) ** 2)))
    denom = np.clip(np.abs(actual_arr), 1.0, None)
    mape = float(np.mean(np.abs(pred_arr - actual_arr) / denom))
    return {"mae": mae, "rmse": rmse, "mape": mape}
