from __future__ import annotations

import numpy as np
import pandas as pd


def build_zone_taxi_features(
    taxi_df: pd.DataFrame,
    rolling_window_hours: int = 24,
    fare_anomaly_zscore: float = 2.5,
    zone_lookup_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    required_columns = {
        "tpep_pickup_datetime",
        "PULocationID",
        "DOLocationID",
        "trip_distance",
        "fare_amount",
    }
    missing = required_columns.difference(taxi_df.columns)
    if missing:
        raise ValueError(f"taxi_df is missing required columns: {sorted(missing)}")

    df = taxi_df.copy()
    df["ts_hour"] = pd.to_datetime(df["tpep_pickup_datetime"]).dt.floor("h")
    df["pickup_hour_of_day"] = df["ts_hour"].dt.hour
    df["fare_per_mile"] = df["fare_amount"] / df["trip_distance"].clip(lower=0.1)

    pickups = (
        df.groupby(["PULocationID", "ts_hour"])
        .size()
        .rename("pickups")
        .reset_index()
        .rename(columns={"PULocationID": "zone_id"})
    )
    dropoffs = (
        df.groupby(["DOLocationID", "ts_hour"])
        .size()
        .rename("dropoffs")
        .reset_index()
        .rename(columns={"DOLocationID": "zone_id"})
    )

    zone_hourly = pickups.merge(dropoffs, on=["zone_id", "ts_hour"], how="outer").fillna(0)
    zone_hourly["zone_id"] = zone_hourly["zone_id"].astype("int64")
    zone_hourly["pickups"] = zone_hourly["pickups"].astype("int64")
    zone_hourly["dropoffs"] = zone_hourly["dropoffs"].astype("int64")
    zone_hourly["net_flow"] = zone_hourly["pickups"] - zone_hourly["dropoffs"]
    zone_hourly["total_flow"] = zone_hourly["pickups"] + zone_hourly["dropoffs"]
    zone_hourly = zone_hourly.sort_values(["zone_id", "ts_hour"]).reset_index(drop=True)

    flow_baseline = (
        zone_hourly.groupby("zone_id")["total_flow"]
        .transform(lambda s: s.rolling(rolling_window_hours, min_periods=1).mean())
        .astype(float)
    )
    zone_hourly["flow_baseline"] = flow_baseline
    zone_hourly["tdsd"] = zone_hourly["net_flow"] / (zone_hourly["flow_baseline"] + 1e-6)

    fare_source = df.rename(columns={"PULocationID": "zone_id"})

    fare_reference = (
        fare_source.groupby(["zone_id", "pickup_hour_of_day"])["fare_per_mile"]
        .agg(["mean", "std"])
        .reset_index()
        .rename(columns={"mean": "fare_mean", "std": "fare_std"})
    )
    fare_tagged = fare_source.merge(
        fare_reference,
        on=["zone_id", "pickup_hour_of_day"],
        how="left",
    )
    fare_tagged["fare_std"] = fare_tagged["fare_std"].fillna(0.0)
    fare_tagged["fare_zscore"] = (
        (fare_tagged["fare_per_mile"] - fare_tagged["fare_mean"]) / (fare_tagged["fare_std"] + 0.01)
    )
    fare_tagged["fare_anomaly"] = (fare_tagged["fare_zscore"].abs() > fare_anomaly_zscore).astype(int)

    fare_hourly = (
        fare_tagged.groupby(["zone_id", "ts_hour"])["fare_anomaly"]
        .mean()
        .rename("fare_anomaly_rate")
        .reset_index()
    )
    fare_level = (
        fare_tagged.groupby(["zone_id", "ts_hour"])["fare_per_mile"]
        .mean()
        .rename("avg_fare_per_mile")
        .reset_index()
    )

    features = (
        zone_hourly.merge(fare_hourly, on=["zone_id", "ts_hour"], how="left")
        .merge(fare_level, on=["zone_id", "ts_hour"], how="left")
        .fillna({"fare_anomaly_rate": 0.0})
    )
    if zone_lookup_df is not None:
        features = features.merge(zone_lookup_df, on="zone_id", how="left")
    features["date"] = features["ts_hour"].dt.date.astype(str)
    features["hour"] = features["ts_hour"].dt.hour
    return features
