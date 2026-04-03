from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyogrio

from traffic_anomaly.config import DatasetPaths


def validate_dataset_paths(paths: DatasetPaths) -> dict[str, dict[str, str | bool]]:
    dataset_map = {
        "weather_csv": paths.weather_csv,
        "taxi_parquet": paths.taxi_parquet,
        "taxi_zone_lookup_csv": paths.taxi_zone_lookup_csv,
        "traffic_counts_csv": paths.traffic_counts_csv,
        "events_csv": paths.events_csv,
        "lion_gdb_path": paths.lion_gdb_path,
    }

    status: dict[str, dict[str, str | bool]] = {}
    for name, path in dataset_map.items():
        exists = bool(path and path.exists())
        status[name] = {
            "configured": bool(path),
            "exists": exists,
            "path": str(path) if path else "",
        }
    return status


def load_weather_daily(path: str | Path) -> pd.DataFrame:
    weather = pd.read_csv(path, parse_dates=["DATE"])
    renamed = weather.rename(
        columns={
            "DATE": "date",
            "PRCP": "prcp",
            "SNOW": "snow",
            "SNWD": "snwd",
        }
    )
    return renamed.sort_values("date").reset_index(drop=True)


def load_taxi_trips(path: str | Path) -> pd.DataFrame:
    columns = [
        "tpep_pickup_datetime",
        "PULocationID",
        "DOLocationID",
        "trip_distance",
        "fare_amount",
    ]
    taxi = pd.read_parquet(path, columns=columns)
    taxi["tpep_pickup_datetime"] = pd.to_datetime(taxi["tpep_pickup_datetime"])
    return taxi.sort_values("tpep_pickup_datetime").reset_index(drop=True)


def load_taxi_zone_lookup(path: str | Path) -> pd.DataFrame:
    lookup = pd.read_csv(path)
    renamed = lookup.rename(
        columns={
            "LocationID": "zone_id",
            "Borough": "borough",
            "Zone": "zone",
            "service_zone": "service_zone",
        }
    )
    renamed["zone_id"] = pd.to_numeric(renamed["zone_id"], errors="coerce").astype("Int64")
    return renamed.sort_values("zone_id").reset_index(drop=True)


def load_traffic_counts_wide(path: str | Path) -> pd.DataFrame:
    traffic = pd.read_csv(path, parse_dates=["Date"])
    return traffic.sort_values(["SegmentID", "Date", "Direction"]).reset_index(drop=True)


def load_lion_segment_reference(path: str | Path) -> pd.DataFrame:
    columns = [
        "SegmentID",
        "Street",
        "TrafDir",
        "NodeIDFrom",
        "NodeIDTo",
        "LBoro",
        "RBoro",
        "L_CD",
        "R_CD",
        "LCB2020",
        "RCB2020",
        "Number_Travel_Lanes",
        "Number_Total_Lanes",
        "POSTED_SPEED",
        "SHAPE_Length",
    ]
    lion = pyogrio.read_dataframe(
        path,
        layer="lion",
        columns=columns,
        read_geometry=False,
    )
    renamed = lion.rename(
        columns={
            "SegmentID": "segment_id",
            "Street": "street",
            "TrafDir": "lion_traffic_direction",
            "NodeIDFrom": "node_id_from",
            "NodeIDTo": "node_id_to",
            "LBoro": "left_borough_code",
            "RBoro": "right_borough_code",
            "L_CD": "left_community_district",
            "R_CD": "right_community_district",
            "LCB2020": "left_census_block_2020",
            "RCB2020": "right_census_block_2020",
            "Number_Travel_Lanes": "number_travel_lanes",
            "Number_Total_Lanes": "number_total_lanes",
            "POSTED_SPEED": "posted_speed",
            "SHAPE_Length": "shape_length",
        }
    )
    borough_map = {
        1: "Manhattan",
        2: "Bronx",
        3: "Brooklyn",
        4: "Queens",
        5: "Staten Island",
    }
    renamed["segment_id"] = pd.to_numeric(renamed["segment_id"], errors="coerce").astype("Int64")
    renamed["left_borough_name"] = renamed["left_borough_code"].map(borough_map)
    renamed["right_borough_name"] = renamed["right_borough_code"].map(borough_map)
    return (
        renamed.dropna(subset=["segment_id"])
        .drop_duplicates(subset=["segment_id"])
        .sort_values("segment_id")
        .reset_index(drop=True)
    )


def read_csv_row_count(path: str | Path) -> int:
    return int(len(pd.read_csv(path)))
