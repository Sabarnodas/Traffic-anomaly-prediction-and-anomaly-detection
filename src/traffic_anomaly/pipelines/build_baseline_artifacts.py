from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from traffic_anomaly.config import load_config
from traffic_anomaly.features.baseline import (
    build_baseline_modeling_table,
    build_hierarchical_baseline_profile,
    score_hierarchical_baseline_anomalies,
)
from traffic_anomaly.features.coverage import (
    compute_time_overlap_summary,
    summarize_temporal_coverage,
)


def _required_file(path: Path, description: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Missing required processed input for {description}: {path}")
    return path


def build_baseline_artifacts(config_path: str | Path) -> dict:
    config = load_config(config_path)
    processed_dir = config.outputs.processed_dir
    reports_dir = config.outputs.manifest_path.parent
    reports_dir.mkdir(parents=True, exist_ok=True)

    traffic_hourly = pd.read_parquet(_required_file(processed_dir / "traffic_hourly.parquet", "traffic_hourly"))
    traffic_dfai = pd.read_parquet(_required_file(processed_dir / "traffic_dfai.parquet", "traffic_dfai"))
    segment_registry = pd.read_parquet(_required_file(processed_dir / "segment_registry.parquet", "segment_registry"))

    weather_path = processed_dir / "weather_features.parquet"
    taxi_path = processed_dir / "taxi_zone_features.parquet"
    weather = pd.read_parquet(weather_path) if weather_path.exists() else pd.DataFrame()
    taxi = pd.read_parquet(taxi_path) if taxi_path.exists() else pd.DataFrame()

    modeling_table = build_baseline_modeling_table(traffic_hourly, segment_registry, traffic_dfai)
    profile = build_hierarchical_baseline_profile(modeling_table)
    anomaly_scores = score_hierarchical_baseline_anomalies(modeling_table, profile)

    modeling_table_out = processed_dir / "traffic_baseline_modeling_table.parquet"
    profile_out = processed_dir / "traffic_baseline_profile.parquet"
    anomaly_out = processed_dir / "traffic_anomaly_scores.parquet"

    modeling_table.to_parquet(modeling_table_out, index=False)

    overall_profile = profile["segment_overall"].copy()
    overall_profile["profile_level"] = "segment_direction_overall"

    hour_profile = profile["segment_hour"].copy()
    hour_profile["profile_level"] = "segment_direction_hour"

    dow_hour_profile = profile["segment_dow_hour"].copy()
    dow_hour_profile["profile_level"] = "segment_direction_dow_hour"

    flat_profile = pd.concat(
        [overall_profile, hour_profile, dow_hour_profile],
        ignore_index=True,
        sort=False,
    )
    flat_profile.to_parquet(profile_out, index=False)
    anomaly_scores.to_parquet(anomaly_out, index=False)

    coverage = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "datasets": [
            summarize_temporal_coverage(traffic_hourly, dataset_name="traffic_hourly", timestamp_column="ts_hour"),
        ],
        "overlap_checks": [],
        "warnings": [],
    }
    if not weather.empty:
        coverage["datasets"].append(
            summarize_temporal_coverage(weather, dataset_name="weather_features", timestamp_column="date")
        )
        overlap = compute_time_overlap_summary(
            traffic_hourly,
            left_name="traffic_hourly",
            left_timestamp_column="ts_hour",
            right_df=weather,
            right_name="weather_features",
            right_timestamp_column="date",
            normalize_to="date",
        )
        coverage["overlap_checks"].append(overlap)
        if not overlap["has_overlap"]:
            coverage["warnings"].append(
                "traffic_hourly and weather_features have no overlapping dates; weather cannot be joined to traffic yet."
            )
    if not taxi.empty:
        coverage["datasets"].append(
            summarize_temporal_coverage(taxi, dataset_name="taxi_zone_features", timestamp_column="ts_hour")
        )
        overlap = compute_time_overlap_summary(
            traffic_hourly,
            left_name="traffic_hourly",
            left_timestamp_column="ts_hour",
            right_df=taxi,
            right_name="taxi_zone_features",
            right_timestamp_column="ts_hour",
            normalize_to="hour",
        )
        coverage["overlap_checks"].append(overlap)
        if not overlap["has_overlap"]:
            coverage["warnings"].append(
                "traffic_hourly and taxi_zone_features have no overlapping hours; taxi cannot be joined to traffic yet."
            )

    coverage_out = reports_dir / "data_coverage_audit.json"
    coverage_out.write_text(json.dumps(coverage, indent=2), encoding="utf-8")

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "outputs": {
            "traffic_baseline_modeling_table": str(modeling_table_out),
            "traffic_baseline_profile": str(profile_out),
            "traffic_anomaly_scores": str(anomaly_out),
            "data_coverage_audit": str(coverage_out),
        },
        "summaries": {
            "traffic_baseline_modeling_table": {
                "rows": int(len(modeling_table)),
                "segment_count": int(modeling_table["segment_id"].nunique()),
            },
            "traffic_baseline_profile": {
                "segment_profiles": int(len(profile["segment_overall"])),
                "segment_hour_profiles": int(len(profile["segment_hour"])),
                "segment_dow_hour_profiles": int(len(profile["segment_dow_hour"])),
            },
            "traffic_anomaly_scores": {
                "rows": int(len(anomaly_scores)),
                "anomaly_count": int(anomaly_scores["is_anomaly"].sum()),
                "anomaly_rate": float(anomaly_scores["is_anomaly"].mean()),
            },
        },
        "warnings": coverage["warnings"],
    }

    manifest_out = reports_dir / "baseline_manifest.json"
    manifest_out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build baseline modeling and anomaly artifacts.")
    parser.add_argument(
        "--config",
        default="configs/datasets.yaml",
        help="Path to the YAML configuration file.",
    )
    args = parser.parse_args()
    manifest = build_baseline_artifacts(args.config)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
