from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from traffic_anomaly.config import load_config
from traffic_anomaly.data.loaders import (
    load_lion_segment_reference,
    load_taxi_trips,
    load_taxi_zone_lookup,
    load_traffic_counts_wide,
    load_weather_daily,
    read_csv_row_count,
    validate_dataset_paths,
)
from traffic_anomaly.features.taxi import build_zone_taxi_features
from traffic_anomaly.features.traffic import (
    build_segment_registry,
    build_traffic_hourly,
    compute_dfai,
)
from traffic_anomaly.features.weather import compute_srdf


def build_feature_store(config_path: str | Path) -> dict:
    config = load_config(config_path)
    config.outputs.processed_dir.mkdir(parents=True, exist_ok=True)
    config.outputs.manifest_path.parent.mkdir(parents=True, exist_ok=True)

    status = validate_dataset_paths(config.datasets)
    manifest: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "input_status": status,
        "outputs": {},
        "blocking_inputs": [],
        "warnings": [],
        "summaries": {},
    }

    if status["weather_csv"]["exists"]:
        weather = load_weather_daily(config.datasets.weather_csv)
        weather_features = compute_srdf(
            weather,
            lambda_decay=config.weather.srdf_lambda_decay,
            rain_on_snow_multiplier=config.weather.rain_on_snow_multiplier,
        )
        weather_out = config.outputs.processed_dir / "weather_features.parquet"
        weather_features.to_parquet(weather_out, index=False)
        manifest["outputs"]["weather_features"] = str(weather_out)
        manifest["summaries"]["weather_features"] = {
            "rows": int(len(weather_features)),
            "date_start": str(weather_features["date"].min().date()),
            "date_end": str(weather_features["date"].max().date()),
        }
    else:
        manifest["blocking_inputs"].append("weather_csv")

    zone_lookup = None
    if status["taxi_zone_lookup_csv"]["exists"]:
        zone_lookup = load_taxi_zone_lookup(config.datasets.taxi_zone_lookup_csv)
        lookup_out = config.outputs.processed_dir / "taxi_zone_lookup.parquet"
        zone_lookup.to_parquet(lookup_out, index=False)
        manifest["outputs"]["taxi_zone_lookup"] = str(lookup_out)
        manifest["summaries"]["taxi_zone_lookup"] = {
            "rows": int(len(zone_lookup)),
            "zone_count": int(zone_lookup["zone_id"].nunique()),
        }
    else:
        manifest["blocking_inputs"].append("taxi_zone_lookup_csv")

    if status["taxi_parquet"]["exists"]:
        taxi = load_taxi_trips(config.datasets.taxi_parquet)
        taxi_features = build_zone_taxi_features(
            taxi,
            rolling_window_hours=config.taxi.rolling_window_hours,
            fare_anomaly_zscore=config.taxi.fare_anomaly_zscore,
            zone_lookup_df=zone_lookup,
        )
        taxi_out = config.outputs.processed_dir / "taxi_zone_features.parquet"
        taxi_features.to_parquet(taxi_out, index=False)
        manifest["outputs"]["taxi_zone_features"] = str(taxi_out)
        manifest["summaries"]["taxi_zone_features"] = {
            "rows": int(len(taxi_features)),
            "zone_count": int(taxi_features["zone_id"].nunique()),
            "ts_start": str(taxi_features["ts_hour"].min()),
            "ts_end": str(taxi_features["ts_hour"].max()),
        }
    else:
        manifest["blocking_inputs"].append("taxi_parquet")

    lion_reference = None
    if status["lion_gdb_path"]["exists"]:
        lion_reference = load_lion_segment_reference(config.datasets.lion_gdb_path)
        lion_out = config.outputs.processed_dir / "lion_segment_reference.parquet"
        lion_reference.to_parquet(lion_out, index=False)
        manifest["outputs"]["lion_segment_reference"] = str(lion_out)
        manifest["summaries"]["lion_segment_reference"] = {
            "rows": int(len(lion_reference)),
            "segment_count": int(lion_reference["segment_id"].nunique()),
        }
    else:
        manifest["blocking_inputs"].append("lion_gdb_path")

    if status["traffic_counts_csv"]["exists"]:
        traffic_wide = load_traffic_counts_wide(config.datasets.traffic_counts_csv)
        traffic_hourly = build_traffic_hourly(traffic_wide)
        traffic_out = config.outputs.processed_dir / "traffic_hourly.parquet"
        traffic_hourly.to_parquet(traffic_out, index=False)
        manifest["outputs"]["traffic_hourly"] = str(traffic_out)
        manifest["summaries"]["traffic_hourly"] = {
            "rows": int(len(traffic_hourly)),
            "segment_count": int(traffic_hourly["segment_id"].nunique()),
            "ts_start": str(traffic_hourly["ts_hour"].min()),
            "ts_end": str(traffic_hourly["ts_hour"].max()),
        }

        dfai = compute_dfai(traffic_hourly)
        dfai_out = config.outputs.processed_dir / "traffic_dfai.parquet"
        dfai.to_parquet(dfai_out, index=False)
        manifest["outputs"]["traffic_dfai"] = str(dfai_out)
        manifest["summaries"]["traffic_dfai"] = {
            "rows": int(len(dfai)),
            "paired_rows": int(dfai["has_bidirectional_pair"].sum()),
        }

        segment_registry = build_segment_registry(traffic_hourly, lion_reference)
        registry_out = config.outputs.processed_dir / "segment_registry.parquet"
        segment_registry.to_parquet(registry_out, index=False)
        manifest["outputs"]["segment_registry"] = str(registry_out)
        manifest["summaries"]["segment_registry"] = {
            "rows": int(len(segment_registry)),
            "lion_match_count": int(segment_registry["lion_match"].sum()),
            "lion_match_rate": float(segment_registry["lion_match"].mean()),
        }
    else:
        manifest["blocking_inputs"].append("traffic_counts_csv")

    if status["events_csv"]["exists"]:
        row_count = read_csv_row_count(config.datasets.events_csv)
        manifest["summaries"]["events_csv"] = {"rows": int(row_count)}
        if row_count == 0:
            manifest["blocking_inputs"].append("events_csv_empty")
            manifest["warnings"].append(
                "Configured events_csv exists but contains 0 rows. Replace it with a real permitted-events export."
            )
    else:
        manifest["blocking_inputs"].append("events_csv")

    config.outputs.manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the processed feature store.")
    parser.add_argument(
        "--config",
        default="configs/datasets.yaml",
        help="Path to the YAML configuration file.",
    )
    args = parser.parse_args()

    manifest = build_feature_store(args.config)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
