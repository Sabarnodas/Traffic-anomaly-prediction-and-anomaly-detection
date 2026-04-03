from __future__ import annotations

import numpy as np
import pandas as pd


BENCHMARK_VERSION = "relaxed_default_v1"


def build_frozen_benchmark_split(
    timestamps: list[str] | pd.Series,
    *,
    input_length: int,
    horizon: int,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    benchmark_version: str = BENCHMARK_VERSION,
) -> pd.DataFrame:
    ts_series = pd.to_datetime(pd.Series(timestamps), errors="raise").reset_index(drop=True)
    total = len(ts_series)
    if total < 3:
        raise ValueError("At least 3 samples are required to create a frozen benchmark split.")
    if train_ratio <= 0 or val_ratio <= 0 or train_ratio + val_ratio >= 1:
        raise ValueError("train_ratio and val_ratio must be positive and leave room for a test split.")

    train_end = max(1, int(total * train_ratio))
    val_end = max(train_end + 1, int(total * (train_ratio + val_ratio)))
    val_end = min(val_end, total - 1)

    split_labels = np.array(["test"] * total, dtype=object)
    split_labels[:train_end] = "train"
    split_labels[train_end:val_end] = "validation"

    frame = pd.DataFrame(
        {
            "sample_index": np.arange(total, dtype=int),
            "ts_hour": ts_series,
            "split": split_labels,
            "input_length": int(input_length),
            "horizon": int(horizon),
            "train_ratio": float(train_ratio),
            "val_ratio": float(val_ratio),
            "benchmark_version": benchmark_version,
        }
    )
    return frame


def validate_frozen_benchmark_split(
    split_df: pd.DataFrame,
    timestamps: list[str] | pd.Series,
    *,
    input_length: int,
    horizon: int,
) -> pd.DataFrame:
    required = {
        "sample_index",
        "ts_hour",
        "split",
        "input_length",
        "horizon",
        "benchmark_version",
    }
    missing = required.difference(split_df.columns)
    if missing:
        raise ValueError(f"split_df is missing required columns: {sorted(missing)}")

    validated = split_df.copy().sort_values("sample_index").reset_index(drop=True)
    expected_ts = pd.to_datetime(pd.Series(timestamps), errors="raise").reset_index(drop=True)
    actual_ts = pd.to_datetime(validated["ts_hour"], errors="raise").reset_index(drop=True)

    if len(validated) != len(expected_ts):
        raise ValueError("Frozen benchmark split row count does not match the sample count.")
    if not validated["sample_index"].equals(pd.Series(np.arange(len(validated)), name="sample_index")):
        raise ValueError("Frozen benchmark split sample_index values must be contiguous from 0 to n-1.")
    if not actual_ts.equals(expected_ts):
        raise ValueError("Frozen benchmark split timestamps do not match the current sample timestamps.")
    if not validated["input_length"].eq(int(input_length)).all():
        raise ValueError("Frozen benchmark split input_length does not match the requested configuration.")
    if not validated["horizon"].eq(int(horizon)).all():
        raise ValueError("Frozen benchmark split horizon does not match the requested configuration.")

    valid_labels = {"train", "validation", "test"}
    if not validated["split"].isin(valid_labels).all():
        raise ValueError("Frozen benchmark split contains invalid split labels.")
    if set(validated["split"].unique()) != valid_labels:
        raise ValueError("Frozen benchmark split must contain train, validation, and test rows.")
    return validated


def split_index_lookup(split_df: pd.DataFrame) -> dict[str, np.ndarray]:
    validated = split_df.copy()
    return {
        split_name: validated.loc[validated["split"] == split_name, "sample_index"].to_numpy(dtype=int)
        for split_name in ["train", "validation", "test"]
    }


def summarize_frozen_benchmark_split(split_df: pd.DataFrame) -> dict[str, object]:
    validated = split_df.copy()
    summary: dict[str, object] = {
        "benchmark_version": str(validated["benchmark_version"].iloc[0]) if not validated.empty else BENCHMARK_VERSION,
        "input_length": int(validated["input_length"].iloc[0]) if not validated.empty else None,
        "horizon": int(validated["horizon"].iloc[0]) if not validated.empty else None,
        "sample_count": int(len(validated)),
        "split_counts": validated["split"].value_counts().to_dict(),
        "timestamp_ranges": {},
    }
    for split_name, group in validated.groupby("split"):
        ts = pd.to_datetime(group["ts_hour"])
        summary["timestamp_ranges"][str(split_name)] = {
            "start": str(ts.min()),
            "end": str(ts.max()),
        }
    return summary
