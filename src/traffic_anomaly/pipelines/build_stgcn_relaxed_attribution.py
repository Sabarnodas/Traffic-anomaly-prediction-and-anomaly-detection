from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from traffic_anomaly.config import load_config
from traffic_anomaly.features.attribution import (
    add_directional_pair_context,
    build_dfai_profile,
    classify_anomaly_attribution,
    flatten_dfai_profile,
    score_dfai_context,
)


def _value_counts(frame: pd.DataFrame, column: str) -> dict[str, int]:
    counts = frame[column].value_counts(dropna=False)
    return {str(key): int(value) for key, value in counts.items()}


def _summarize_attribution(attributed_anomalies_df: pd.DataFrame) -> dict:
    summary = {
        "anomaly_rows": int(len(attributed_anomalies_df)),
        "dfai_available_rows": int(attributed_anomalies_df["dfai_available"].sum()),
        "paired_context_rows": int(attributed_anomalies_df["counterpart_observed"].sum()),
        "paired_anomaly_rows": int(attributed_anomalies_df["counterpart_is_anomaly"].sum()),
        "exogenous_confirmation_available": False,
    }

    for column in [
        "split",
        "anomaly_direction",
        "pairing_status",
        "pair_pattern",
        "dfai_regime",
        "attribution_label",
        "attribution_family",
        "attribution_confidence",
    ]:
        summary[f"by_{column}"] = _value_counts(attributed_anomalies_df, column)

    top_rows = attributed_anomalies_df.sort_values(
        ["residual_robust_zscore", "abs_residual"],
        key=lambda s: s.abs() if s.name == "residual_robust_zscore" else s,
        ascending=False,
    ).head(20)
    summary["top_attributed_anomalies"] = top_rows[
        [
            "split",
            "ts_hour",
            "node_key",
            "segment_id",
            "direction",
            "anomaly_direction",
            "pair_pattern",
            "dfai_regime",
            "attribution_label",
            "attribution_confidence",
            "residual",
            "residual_robust_zscore",
            "dfai",
            "dfai_robust_zscore",
        ]
    ].assign(ts_hour=lambda df: df["ts_hour"].astype(str)).to_dict("records")
    return summary


def build_stgcn_relaxed_attribution(
    config_path: str | Path,
    *,
    dfai_threshold_floor: float = 2.5,
    dfai_train_quantile: float = 0.95,
    min_segment_hour_samples: int = 4,
    min_segment_samples: int = 24,
) -> dict:
    config = load_config(config_path)
    processed_dir = config.outputs.processed_dir
    reports_dir = config.outputs.manifest_path.parent
    reports_dir.mkdir(parents=True, exist_ok=True)

    anomaly_scores = pd.read_parquet(processed_dir / "stgcn_relaxed_anomaly_scores.parquet")
    nodes = pd.read_parquet(processed_dir / "traffic_relaxed_graph_nodes.parquet")
    dfai = pd.read_parquet(processed_dir / "traffic_dfai.parquet")

    anomaly_scores["ts_hour"] = pd.to_datetime(anomaly_scores["ts_hour"])
    dfai["ts_hour"] = pd.to_datetime(dfai["ts_hour"])

    relevant_timestamps = pd.to_datetime(anomaly_scores["ts_hour"].unique())
    train_timestamps = pd.to_datetime(
        anomaly_scores.loc[anomaly_scores["split"] == "train", "ts_hour"].unique()
    )

    dfai_window = dfai[dfai["ts_hour"].isin(relevant_timestamps)].copy()
    dfai_train = dfai_window[dfai_window["ts_hour"].isin(train_timestamps)].copy()

    contextualized = add_directional_pair_context(anomaly_scores, nodes)
    contextualized = contextualized.merge(
        dfai_window[
            [
                "segment_id",
                "ts_hour",
                "positive_direction_volume",
                "negative_direction_volume",
                "has_bidirectional_pair",
                "dfai",
            ]
        ],
        on=["segment_id", "ts_hour"],
        how="left",
    )

    profile = build_dfai_profile(
        dfai_train,
        min_segment_hour_samples=min_segment_hour_samples,
        min_segment_samples=min_segment_samples,
    )
    scored = score_dfai_context(contextualized, profile)

    train_abs_dfai_z = (
        scored.loc[
            (scored["split"] == "train") & scored["dfai_available"],
            "dfai_robust_zscore",
        ]
        .abs()
        .dropna()
    )
    adaptive_dfai_threshold = (
        float(np.quantile(train_abs_dfai_z, dfai_train_quantile))
        if not train_abs_dfai_z.empty
        else float(dfai_threshold_floor)
    )
    dfai_imbalance_threshold = max(float(dfai_threshold_floor), adaptive_dfai_threshold)

    attributed = classify_anomaly_attribution(
        scored,
        dfai_imbalance_threshold=dfai_imbalance_threshold,
    )
    attributed_anomalies = attributed[attributed["is_anomaly"]].copy()

    attribution_scores_out = processed_dir / "stgcn_relaxed_attribution_scores.parquet"
    anomaly_attribution_out = processed_dir / "stgcn_relaxed_anomaly_attribution.parquet"
    dfai_profile_out = processed_dir / "stgcn_relaxed_dfai_profile.parquet"

    attributed.to_parquet(attribution_scores_out, index=False)
    attributed_anomalies.to_parquet(anomaly_attribution_out, index=False)
    flatten_dfai_profile(profile).to_parquet(dfai_profile_out, index=False)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "dfai_threshold_floor": float(dfai_threshold_floor),
        "dfai_train_quantile": float(dfai_train_quantile),
        "training_dfai_abs_z_quantile": float(adaptive_dfai_threshold),
        "dfai_imbalance_threshold": float(dfai_imbalance_threshold),
        "min_segment_hour_samples": int(min_segment_hour_samples),
        "min_segment_samples": int(min_segment_samples),
        "outputs": {
            "attribution_scores": str(attribution_scores_out),
            "anomaly_attribution": str(anomaly_attribution_out),
            "dfai_profile": str(dfai_profile_out),
        },
        "summary": _summarize_attribution(attributed_anomalies),
    }

    summary_out = reports_dir / "stgcn_relaxed_attribution_summary.json"
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build directional and DFAI-based attribution labels for relaxed STGCN anomalies."
    )
    parser.add_argument("--config", default="configs/datasets.yaml", help="Path to the YAML configuration file.")
    parser.add_argument(
        "--dfai-threshold-floor",
        type=float,
        default=2.5,
        help="Minimum absolute DFAI robust z-score used to tag directional imbalance.",
    )
    parser.add_argument(
        "--dfai-train-quantile",
        type=float,
        default=0.95,
        help="Training DFAI absolute-z quantile used to calibrate the final directional threshold.",
    )
    parser.add_argument(
        "--min-segment-hour-samples",
        type=int,
        default=4,
        help="Minimum training samples required for segment-hour DFAI calibration.",
    )
    parser.add_argument(
        "--min-segment-samples",
        type=int,
        default=24,
        help="Minimum training samples required for segment-level DFAI calibration.",
    )
    args = parser.parse_args()

    summary = build_stgcn_relaxed_attribution(
        args.config,
        dfai_threshold_floor=args.dfai_threshold_floor,
        dfai_train_quantile=args.dfai_train_quantile,
        min_segment_hour_samples=args.min_segment_hour_samples,
        min_segment_samples=args.min_segment_samples,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
