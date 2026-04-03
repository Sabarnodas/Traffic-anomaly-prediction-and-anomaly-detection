from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from traffic_anomaly.config import load_config
from traffic_anomaly.features.benchmark import (
    build_frozen_benchmark_split,
    summarize_frozen_benchmark_split,
)
from traffic_anomaly.pipelines.train_stgcn_relaxed_baseline import _build_masked_samples


def build_relaxed_benchmark_split(
    config_path: str | Path,
    *,
    input_length: int = 12,
    horizon: int = 1,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
) -> dict[str, object]:
    config = load_config(config_path)
    processed_dir = config.outputs.processed_dir
    reports_dir = config.outputs.manifest_path.parent
    reports_dir.mkdir(parents=True, exist_ok=True)

    panel = pd.read_parquet(processed_dir / "traffic_relaxed_graph_panel.parquet")
    mask = pd.read_parquet(processed_dir / "traffic_relaxed_graph_mask.parquet")

    _, _, _, target_timestamps = _build_masked_samples(
        panel,
        mask,
        input_length=input_length,
        horizon=horizon,
    )
    split_df = build_frozen_benchmark_split(
        target_timestamps,
        input_length=input_length,
        horizon=horizon,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
    )

    split_out = processed_dir / "traffic_relaxed_benchmark_split.parquet"
    split_df.to_parquet(split_out, index=False)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "output_path": str(split_out),
        "benchmark": summarize_frozen_benchmark_split(split_df),
    }

    summary_out = reports_dir / "relaxed_benchmark_split_summary.json"
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the frozen benchmark split for the relaxed graph regime.")
    parser.add_argument("--config", default="configs/datasets.yaml", help="Path to the YAML configuration file.")
    parser.add_argument("--input-length", type=int, default=12, help="Number of historical hours per sample.")
    parser.add_argument("--horizon", type=int, default=1, help="Forecast horizon in hours.")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Fraction of samples assigned to train.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Fraction of samples assigned to validation.")
    args = parser.parse_args()

    summary = build_relaxed_benchmark_split(
        args.config,
        input_length=args.input_length,
        horizon=args.horizon,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
