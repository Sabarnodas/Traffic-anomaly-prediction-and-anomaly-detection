from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class WeatherFeatureConfig:
    srdf_lambda_decay: float
    rain_on_snow_multiplier: float


@dataclass(frozen=True)
class TaxiFeatureConfig:
    fare_anomaly_zscore: float
    rolling_window_hours: int


@dataclass(frozen=True)
class DatasetPaths:
    weather_csv: Path | None
    taxi_parquet: Path | None
    taxi_zone_lookup_csv: Path | None
    traffic_counts_csv: Path | None
    events_csv: Path | None
    lion_gdb_path: Path | None


@dataclass(frozen=True)
class OutputPaths:
    processed_dir: Path
    manifest_path: Path


@dataclass(frozen=True)
class ProjectConfig:
    datasets: DatasetPaths
    outputs: OutputPaths
    weather: WeatherFeatureConfig
    taxi: TaxiFeatureConfig


def _optional_path(value: str | None) -> Path | None:
    if value is None:
        return None
    cleaned = str(value).strip()
    if not cleaned:
        return None
    return Path(cleaned)


def load_config(path: str | Path) -> ProjectConfig:
    config_path = Path(path)
    payload: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    raw_data = payload["raw_data"]
    outputs = payload["outputs"]
    features = payload["features"]

    return ProjectConfig(
        datasets=DatasetPaths(
            weather_csv=_optional_path(raw_data.get("weather_csv")),
            taxi_parquet=_optional_path(raw_data.get("taxi_parquet")),
            taxi_zone_lookup_csv=_optional_path(raw_data.get("taxi_zone_lookup_csv")),
            traffic_counts_csv=_optional_path(raw_data.get("traffic_counts_csv")),
            events_csv=_optional_path(raw_data.get("events_csv")),
            lion_gdb_path=_optional_path(raw_data.get("lion_gdb_path")),
        ),
        outputs=OutputPaths(
            processed_dir=Path(outputs["processed_dir"]),
            manifest_path=Path(outputs["manifest_path"]),
        ),
        weather=WeatherFeatureConfig(
            srdf_lambda_decay=float(features["weather"]["srdf_lambda_decay"]),
            rain_on_snow_multiplier=float(features["weather"]["rain_on_snow_multiplier"]),
        ),
        taxi=TaxiFeatureConfig(
            fare_anomaly_zscore=float(features["taxi"]["fare_anomaly_zscore"]),
            rolling_window_hours=int(features["taxi"]["rolling_window_hours"]),
        ),
    )
