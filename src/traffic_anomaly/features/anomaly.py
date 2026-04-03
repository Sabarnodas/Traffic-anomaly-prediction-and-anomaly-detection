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


def build_residual_profile(
    train_rows_df: pd.DataFrame,
    *,
    min_node_hour_samples: int = 4,
    min_node_samples: int = 24,
) -> dict[str, pd.DataFrame | dict[str, float]]:
    required = {"window_node_index", "hour", "residual"}
    missing = required.difference(train_rows_df.columns)
    if missing:
        raise ValueError(f"train_rows_df is missing required columns: {sorted(missing)}")

    node_overall = (
        train_rows_df.groupby("window_node_index")["residual"]
        .agg(node_residual_n="size", node_residual_median="median", node_residual_std="std")
        .reset_index()
    )
    node_overall["node_residual_mad"] = (
        train_rows_df.groupby("window_node_index")["residual"].apply(_robust_mad).values
    )
    node_overall["node_profile_ready"] = node_overall["node_residual_n"] >= min_node_samples

    node_hour = (
        train_rows_df.groupby(["window_node_index", "hour"])["residual"]
        .agg(node_hour_residual_n="size", node_hour_residual_median="median", node_hour_residual_std="std")
        .reset_index()
    )
    node_hour["node_hour_residual_mad"] = (
        train_rows_df.groupby(["window_node_index", "hour"])["residual"].apply(_robust_mad).values
    )
    node_hour["node_hour_profile_ready"] = node_hour["node_hour_residual_n"] >= min_node_hour_samples

    global_profile = {
        "global_residual_n": int(len(train_rows_df)),
        "global_residual_median": float(train_rows_df["residual"].median()),
        "global_residual_mad": float(_robust_mad(train_rows_df["residual"])),
    }
    return {
        "node_overall": node_overall,
        "node_hour": node_hour,
        "global": global_profile,
    }


def flatten_residual_profile(profile: dict[str, pd.DataFrame | dict[str, float]]) -> pd.DataFrame:
    node_overall = profile["node_overall"].copy()
    node_overall["profile_level"] = "node_overall"

    node_hour = profile["node_hour"].copy()
    node_hour["profile_level"] = "node_hour"

    global_profile = pd.DataFrame([profile["global"]])
    global_profile["profile_level"] = "global"
    return pd.concat([node_overall, node_hour, global_profile], ignore_index=True, sort=False)


def score_residual_anomalies(
    forecast_rows_df: pd.DataFrame,
    profile: dict[str, pd.DataFrame | dict[str, float]],
) -> pd.DataFrame:
    required = {"window_node_index", "hour", "residual"}
    missing = required.difference(forecast_rows_df.columns)
    if missing:
        raise ValueError(f"forecast_rows_df is missing required columns: {sorted(missing)}")

    scored = forecast_rows_df.copy()
    scored = scored.merge(profile["node_overall"], on="window_node_index", how="left")
    scored = scored.merge(profile["node_hour"], on=["window_node_index", "hour"], how="left")

    global_profile = profile["global"]
    node_hour_ready = scored["node_hour_profile_ready"].eq(True)
    node_ready = scored["node_profile_ready"].eq(True)

    scored["profile_level"] = np.select(
        [
            node_hour_ready,
            node_ready,
        ],
        [
            "node_hour",
            "node_overall",
        ],
        default="global",
    )

    scored["expected_residual"] = np.select(
        [
            scored["profile_level"] == "node_hour",
            scored["profile_level"] == "node_overall",
        ],
        [
            scored["node_hour_residual_median"],
            scored["node_residual_median"],
        ],
        default=global_profile["global_residual_median"],
    )
    scored["residual_mad"] = np.select(
        [
            scored["profile_level"] == "node_hour",
            scored["profile_level"] == "node_overall",
        ],
        [
            scored["node_hour_residual_mad"],
            scored["node_residual_mad"],
        ],
        default=global_profile["global_residual_mad"],
    )
    scored["residual_scale"] = scored["residual_mad"].fillna(0.0) * MAD_SCALE
    scored["centered_residual"] = scored["residual"] - scored["expected_residual"]
    scored["residual_robust_zscore"] = np.where(
        scored["residual_scale"] > 0,
        scored["centered_residual"] / scored["residual_scale"],
        np.nan,
    )
    return scored


def apply_anomaly_threshold(
    scored_df: pd.DataFrame,
    *,
    anomaly_threshold: float,
    abs_residual_threshold: float | None = None,
) -> pd.DataFrame:
    scored = scored_df.copy()
    scored["anomaly_threshold"] = float(anomaly_threshold)
    if abs_residual_threshold is None:
        residual_gate = np.ones(len(scored), dtype=bool)
        scored["abs_residual_threshold"] = np.nan
    else:
        residual_gate = scored["abs_residual"] >= float(abs_residual_threshold)
        scored["abs_residual_threshold"] = float(abs_residual_threshold)
    scored["is_anomaly"] = (scored["residual_robust_zscore"].abs() >= anomaly_threshold) & residual_gate
    scored["anomaly_direction"] = np.select(
        [
            scored["is_anomaly"] & (scored["residual_robust_zscore"] >= anomaly_threshold),
            scored["is_anomaly"] & (scored["residual_robust_zscore"] <= -anomaly_threshold),
        ],
        [
            "high_volume",
            "low_volume",
        ],
        default="normal",
    )
    scored["anomaly_severity"] = np.select(
        [
            scored["is_anomaly"] & (scored["residual_robust_zscore"].abs() >= anomaly_threshold * 2),
            scored["is_anomaly"] & (scored["residual_robust_zscore"].abs() >= anomaly_threshold * 1.5),
            scored["is_anomaly"] & (scored["residual_robust_zscore"].abs() >= anomaly_threshold),
        ],
        [
            "critical",
            "severe",
            "moderate",
        ],
        default="normal",
    )
    return scored
