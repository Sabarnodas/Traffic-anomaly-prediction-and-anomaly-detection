from __future__ import annotations

from typing import Any

import pandas as pd


def summarize_temporal_coverage(
    df: pd.DataFrame,
    *,
    dataset_name: str,
    timestamp_column: str,
) -> dict[str, Any]:
    if df.empty:
        return {
            "dataset_name": dataset_name,
            "rows": 0,
            "timestamp_column": timestamp_column,
            "start": None,
            "end": None,
        }

    series = pd.to_datetime(df[timestamp_column])
    return {
        "dataset_name": dataset_name,
        "rows": int(len(df)),
        "timestamp_column": timestamp_column,
        "start": str(series.min()),
        "end": str(series.max()),
    }


def compute_time_overlap_summary(
    left_df: pd.DataFrame,
    *,
    left_name: str,
    left_timestamp_column: str,
    right_df: pd.DataFrame,
    right_name: str,
    right_timestamp_column: str,
    normalize_to: str = "date",
) -> dict[str, Any]:
    left_ts = pd.to_datetime(left_df[left_timestamp_column])
    right_ts = pd.to_datetime(right_df[right_timestamp_column])

    if normalize_to == "date":
        left_values = set(left_ts.dt.normalize())
        right_values = set(right_ts.dt.normalize())
    elif normalize_to == "hour":
        left_values = set(left_ts.dt.floor("h"))
        right_values = set(right_ts.dt.floor("h"))
    else:
        raise ValueError("normalize_to must be either 'date' or 'hour'")

    overlap = left_values.intersection(right_values)
    return {
        "left_dataset": left_name,
        "right_dataset": right_name,
        "normalize_to": normalize_to,
        "left_unique_points": len(left_values),
        "right_unique_points": len(right_values),
        "overlap_points": len(overlap),
        "has_overlap": bool(overlap),
    }

