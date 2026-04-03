from __future__ import annotations

import numpy as np
import pandas as pd


MAD_SCALE = 1.4826


def _robust_mad(values: pd.Series) -> float:
    clean = pd.to_numeric(values, errors="coerce").dropna()
    if clean.empty:
        return np.nan
    median = clean.median()
    mad = (clean - median).abs().median()
    return float(mad)


def build_baseline_modeling_table(
    traffic_hourly_df: pd.DataFrame,
    segment_registry_df: pd.DataFrame,
    dfai_df: pd.DataFrame,
) -> pd.DataFrame:
    df = traffic_hourly_df.copy()
    df["date"] = pd.to_datetime(df["ts_hour"]).dt.normalize()
    df["week_of_year"] = pd.to_datetime(df["ts_hour"]).dt.isocalendar().week.astype(int)
    df["hour_of_week"] = df["day_of_week"] * 24 + df["hour"]

    merged = df.merge(
        segment_registry_df[
            [
                "segment_id",
                "directions_present",
                "avg_hourly_volume",
                "lion_match",
                "left_borough_name",
                "right_borough_name",
                "number_travel_lanes",
                "number_total_lanes",
                "posted_speed",
                "shape_length",
            ]
        ],
        on="segment_id",
        how="left",
    ).merge(
        dfai_df[["segment_id", "ts_hour", "dfai", "has_bidirectional_pair"]],
        on=["segment_id", "ts_hour"],
        how="left",
    )

    merged["primary_borough"] = merged["left_borough_name"].fillna(merged["right_borough_name"])
    return merged.sort_values(["segment_id", "direction", "ts_hour"]).reset_index(drop=True)


def build_hierarchical_baseline_profile(
    modeling_df: pd.DataFrame,
    *,
    min_samples_dow_hour: int = 4,
    min_samples_hour: int = 8,
    min_samples_segment: int = 24,
) -> dict[str, pd.DataFrame]:
    base_columns = ["segment_id", "direction", "volume"]
    missing = set(base_columns + ["day_of_week", "hour"]).difference(modeling_df.columns)
    if missing:
        raise ValueError(f"modeling_df is missing required columns: {sorted(missing)}")

    overall = (
        modeling_df.groupby(["segment_id", "direction"])["volume"]
        .agg(
            segment_n="size",
            segment_median="median",
            segment_mean="mean",
            segment_std="std",
        )
        .reset_index()
    )
    overall["segment_mad"] = (
        modeling_df.groupby(["segment_id", "direction"])["volume"].apply(_robust_mad).values
    )
    overall["segment_ready"] = overall["segment_n"] >= min_samples_segment

    hourly = (
        modeling_df.groupby(["segment_id", "direction", "hour"])["volume"]
        .agg(hour_n="size", hour_median="median", hour_mean="mean", hour_std="std")
        .reset_index()
    )
    hourly["hour_mad"] = (
        modeling_df.groupby(["segment_id", "direction", "hour"])["volume"].apply(_robust_mad).values
    )
    hourly["hour_ready"] = hourly["hour_n"] >= min_samples_hour

    dow_hour = (
        modeling_df.groupby(["segment_id", "direction", "day_of_week", "hour"])["volume"]
        .agg(
            dow_hour_n="size",
            dow_hour_median="median",
            dow_hour_mean="mean",
            dow_hour_std="std",
        )
        .reset_index()
    )
    dow_hour["dow_hour_mad"] = (
        modeling_df.groupby(["segment_id", "direction", "day_of_week", "hour"])["volume"]
        .apply(_robust_mad)
        .values
    )
    dow_hour["dow_hour_ready"] = dow_hour["dow_hour_n"] >= min_samples_dow_hour

    return {
        "segment_overall": overall,
        "segment_hour": hourly,
        "segment_dow_hour": dow_hour,
    }


def score_hierarchical_baseline_anomalies(
    modeling_df: pd.DataFrame,
    profile: dict[str, pd.DataFrame],
    *,
    anomaly_z_threshold: float = 3.0,
) -> pd.DataFrame:
    scored = modeling_df.copy()
    scored = scored.merge(
        profile["segment_overall"],
        on=["segment_id", "direction"],
        how="left",
    ).merge(
        profile["segment_hour"],
        on=["segment_id", "direction", "hour"],
        how="left",
    ).merge(
        profile["segment_dow_hour"],
        on=["segment_id", "direction", "day_of_week", "hour"],
        how="left",
    )

    scored["baseline_level"] = np.select(
        [
            scored["dow_hour_ready"].fillna(False),
            scored["hour_ready"].fillna(False),
            scored["segment_ready"].fillna(False),
        ],
        [
            "segment_direction_dow_hour",
            "segment_direction_hour",
            "segment_direction_overall",
        ],
        default="insufficient_history",
    )

    scored["expected_volume"] = np.select(
        [
            scored["baseline_level"] == "segment_direction_dow_hour",
            scored["baseline_level"] == "segment_direction_hour",
            scored["baseline_level"] == "segment_direction_overall",
        ],
        [
            scored["dow_hour_median"],
            scored["hour_median"],
            scored["segment_median"],
        ],
        default=np.nan,
    )

    scored["baseline_mad"] = np.select(
        [
            scored["baseline_level"] == "segment_direction_dow_hour",
            scored["baseline_level"] == "segment_direction_hour",
            scored["baseline_level"] == "segment_direction_overall",
        ],
        [
            scored["dow_hour_mad"],
            scored["hour_mad"],
            scored["segment_mad"],
        ],
        default=np.nan,
    )

    scored["baseline_scale"] = scored["baseline_mad"].fillna(0.0) * MAD_SCALE
    scored["residual"] = scored["volume"] - scored["expected_volume"]
    scored["abs_residual"] = scored["residual"].abs()
    scored["robust_zscore"] = np.where(
        scored["baseline_scale"] > 0,
        scored["residual"] / scored["baseline_scale"],
        np.nan,
    )
    scored["is_anomaly"] = scored["robust_zscore"].abs() >= anomaly_z_threshold
    scored["anomaly_direction"] = np.select(
        [scored["robust_zscore"] >= anomaly_z_threshold, scored["robust_zscore"] <= -anomaly_z_threshold],
        ["high_volume", "low_volume"],
        default="normal",
    )
    return scored.sort_values(["segment_id", "direction", "ts_hour"]).reset_index(drop=True)

