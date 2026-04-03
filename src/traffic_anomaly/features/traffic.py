from __future__ import annotations

import numpy as np
import pandas as pd


HOURLY_VOLUME_COLUMNS: list[tuple[str, int]] = [
    ("12:00-1:00 AM", 0),
    ("1:00-2:00AM", 1),
    ("2:00-3:00AM", 2),
    ("3:00-4:00AM", 3),
    ("4:00-5:00AM", 4),
    ("5:00-6:00AM", 5),
    ("6:00-7:00AM", 6),
    ("7:00-8:00AM", 7),
    ("8:00-9:00AM", 8),
    ("9:00-10:00AM", 9),
    ("10:00-11:00AM", 10),
    ("11:00-12:00PM", 11),
    ("12:00-1:00PM", 12),
    ("1:00-2:00PM", 13),
    ("2:00-3:00PM", 14),
    ("3:00-4:00PM", 15),
    ("4:00-5:00PM", 16),
    ("5:00-6:00PM", 17),
    ("6:00-7:00PM", 18),
    ("7:00-8:00PM", 19),
    ("8:00-9:00PM", 20),
    ("9:00-10:00PM", 21),
    ("10:00-11:00PM", 22),
    ("11:00-12:00AM", 23),
]


def build_traffic_hourly(traffic_counts_df: pd.DataFrame) -> pd.DataFrame:
    required_columns = {
        "ID",
        "SegmentID",
        "Roadway Name",
        "From",
        "To",
        "Direction",
        "Date",
    }.union({column for column, _ in HOURLY_VOLUME_COLUMNS})
    missing = required_columns.difference(traffic_counts_df.columns)
    if missing:
        raise ValueError(f"traffic_counts_df is missing required columns: {sorted(missing)}")

    df = traffic_counts_df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df["Date"]):
        df["Date"] = pd.to_datetime(df["Date"])

    renamed = df.rename(
        columns={
            "ID": "count_id",
            "SegmentID": "segment_id",
            "Roadway Name": "roadway_name",
            "From": "from_street",
            "To": "to_street",
            "Direction": "direction",
            "Date": "date",
        }
    )
    hour_lookup = pd.DataFrame(HOURLY_VOLUME_COLUMNS, columns=["hour_label", "hour"])
    melted = renamed.melt(
        id_vars=[
            "count_id",
            "segment_id",
            "roadway_name",
            "from_street",
            "to_street",
            "direction",
            "date",
        ],
        value_vars=hour_lookup["hour_label"].tolist(),
        var_name="hour_label",
        value_name="volume",
    )
    hourly = melted.merge(hour_lookup, on="hour_label", how="left")
    hourly["ts_hour"] = pd.to_datetime(hourly["date"]) + pd.to_timedelta(hourly["hour"], unit="h")
    hourly["volume"] = pd.to_numeric(hourly["volume"], errors="coerce")
    hourly["day_of_week"] = hourly["ts_hour"].dt.dayofweek
    hourly["is_weekend"] = hourly["day_of_week"] >= 5
    hourly["month"] = hourly["ts_hour"].dt.month
    return hourly.sort_values(["segment_id", "direction", "ts_hour"]).reset_index(drop=True)


def compute_dfai(traffic_hourly_df: pd.DataFrame) -> pd.DataFrame:
    required_columns = {"segment_id", "direction", "ts_hour", "volume"}
    missing = required_columns.difference(traffic_hourly_df.columns)
    if missing:
        raise ValueError(f"traffic_hourly_df is missing required columns: {sorted(missing)}")

    df = traffic_hourly_df.copy()
    direction_map = {
        "NB": "positive",
        "EB": "positive",
        "SB": "negative",
        "WB": "negative",
    }
    df["direction_group"] = df["direction"].map(direction_map)
    paired = (
        df.dropna(subset=["direction_group"])
        .groupby(["segment_id", "ts_hour", "direction_group"])["volume"]
        .sum(min_count=1)
        .unstack("direction_group")
        .reset_index()
    )
    if "positive" not in paired.columns:
        paired["positive"] = np.nan
    if "negative" not in paired.columns:
        paired["negative"] = np.nan

    complete_pair = paired[["positive", "negative"]].notna().all(axis=1)
    paired["has_bidirectional_pair"] = complete_pair
    paired["dfai"] = np.where(
        complete_pair,
        (paired["positive"] - paired["negative"])
        / (paired["positive"] + paired["negative"] + 1e-6),
        np.nan,
    )
    paired["date"] = pd.to_datetime(paired["ts_hour"]).dt.date.astype(str)
    paired["hour"] = pd.to_datetime(paired["ts_hour"]).dt.hour
    return paired.rename(
        columns={
            "positive": "positive_direction_volume",
            "negative": "negative_direction_volume",
        }
    ).sort_values(["segment_id", "ts_hour"]).reset_index(drop=True)


def build_segment_registry(
    traffic_hourly_df: pd.DataFrame,
    lion_reference_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    directions = (
        traffic_hourly_df.groupby("segment_id")["direction"]
        .agg(lambda s: "|".join(sorted({str(value) for value in s.dropna()})))
        .rename("directions_present")
    )
    registry = (
        traffic_hourly_df.groupby("segment_id")
        .agg(
            roadway_name=("roadway_name", "first"),
            from_street=("from_street", "first"),
            to_street=("to_street", "first"),
            first_observed_hour=("ts_hour", "min"),
            last_observed_hour=("ts_hour", "max"),
            observed_hours=("volume", "size"),
            avg_hourly_volume=("volume", "mean"),
        )
        .join(directions)
        .reset_index()
    )
    if lion_reference_df is not None:
        registry = registry.merge(lion_reference_df, on="segment_id", how="left")
        registry["lion_match"] = registry["street"].notna()
    else:
        registry["lion_match"] = False
    return registry.sort_values("segment_id").reset_index(drop=True)
