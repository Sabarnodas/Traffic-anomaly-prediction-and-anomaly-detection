from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from traffic_anomaly.config import load_config
from traffic_anomaly.features.anomaly import (
    apply_anomaly_threshold,
    build_residual_profile,
    flatten_residual_profile,
    score_residual_anomalies,
)
from traffic_anomaly.models.stgcn import STGCNForecast
from traffic_anomaly.pipelines.train_stgcn_relaxed_baseline import (
    MaskedTrafficWindowDataset,
    _build_masked_samples,
    _evaluate_masked,
    _split_masked_samples,
    _standardize_masked_splits,
)


def _predict_split(
    model: STGCNForecast,
    split_loader: DataLoader,
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor,
    target_mean: np.ndarray,
    target_std: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _, pred, target, mask = _evaluate_masked(
        model,
        split_loader,
        edge_index,
        edge_weight,
        target_mean,
        target_std,
        device,
    )
    return pred, target, mask


def _rows_for_split(
    split_name: str,
    timestamps: list[str],
    predictions: np.ndarray,
    actuals: np.ndarray,
    masks: np.ndarray,
    nodes_df: pd.DataFrame,
) -> pd.DataFrame:
    records = []
    node_records = nodes_df[
        ["window_node_index", "node_key", "segment_id", "direction", "primary_borough"]
    ].to_dict("records")
    for sample_idx, ts in enumerate(timestamps):
        ts_value = pd.Timestamp(ts)
        for node_info in node_records:
            node_idx = int(node_info["window_node_index"])
            observed = int(masks[sample_idx, node_idx])
            records.append(
                {
                    "split": split_name,
                    "ts_hour": ts_value,
                    "date": str(ts_value.date()),
                    "hour": int(ts_value.hour),
                    "window_node_index": node_idx,
                    "node_key": node_info["node_key"],
                    "segment_id": int(node_info["segment_id"]),
                    "direction": node_info["direction"],
                    "primary_borough": node_info["primary_borough"],
                    "predicted_volume": float(predictions[sample_idx, node_idx]),
                    "actual_volume": float(actuals[sample_idx, node_idx]),
                    "target_observed": observed,
                }
            )
    frame = pd.DataFrame(records)
    frame["residual"] = frame["actual_volume"] - frame["predicted_volume"]
    frame["abs_residual"] = frame["residual"].abs()
    return frame


def _summarize_anomalies(scored_df: pd.DataFrame) -> dict:
    summary = {
        "rows_scored": int(len(scored_df)),
        "anomaly_count": int(scored_df["is_anomaly"].sum()),
        "anomaly_rate": float(scored_df["is_anomaly"].mean()) if len(scored_df) else 0.0,
    }
    by_split = (
        scored_df.groupby("split")
        .agg(
            rows_scored=("is_anomaly", "size"),
            anomaly_count=("is_anomaly", "sum"),
            mean_abs_residual=("abs_residual", "mean"),
        )
        .reset_index()
    )
    if not by_split.empty:
        by_split["anomaly_rate"] = by_split["anomaly_count"] / by_split["rows_scored"]
    summary["by_split"] = by_split.to_dict("records")

    by_direction = scored_df[scored_df["is_anomaly"]].groupby("anomaly_direction").size().to_dict()
    summary["by_anomaly_direction"] = {str(k): int(v) for k, v in by_direction.items()}

    flagged = scored_df[scored_df["is_anomaly"]].copy()
    top_rows = flagged.sort_values(
        ["residual_robust_zscore", "abs_residual"],
        key=lambda s: s.abs() if s.name == "residual_robust_zscore" else s,
        ascending=False,
    ).head(20)
    summary["top_anomalies"] = top_rows[
        ["split", "ts_hour", "node_key", "segment_id", "direction", "residual", "residual_robust_zscore", "anomaly_severity"]
    ].assign(ts_hour=lambda df: df["ts_hour"].astype(str)).to_dict("records")
    return summary


def build_stgcn_relaxed_anomalies(
    config_path: str | Path,
    *,
    anomaly_threshold_floor: float = 3.0,
    train_quantile: float = 0.99,
    abs_residual_quantile: float = 0.90,
    abs_residual_floor: float = 50.0,
) -> dict:
    config = load_config(config_path)
    processed_dir = config.outputs.processed_dir
    reports_dir = config.outputs.manifest_path.parent
    reports_dir.mkdir(parents=True, exist_ok=True)

    panel = pd.read_parquet(processed_dir / "traffic_relaxed_graph_panel.parquet")
    mask = pd.read_parquet(processed_dir / "traffic_relaxed_graph_mask.parquet")
    edges = pd.read_parquet(processed_dir / "traffic_relaxed_graph_edges.parquet")
    nodes = pd.read_parquet(processed_dir / "traffic_relaxed_graph_nodes.parquet")
    benchmark_split_path = processed_dir / "traffic_relaxed_benchmark_split.parquet"

    checkpoint = torch.load("models/stgcn_relaxed_baseline.pt", map_location="cpu", weights_only=False)

    x, y, y_mask, target_timestamps = _build_masked_samples(panel, mask, input_length=checkpoint["input_length"], horizon=checkpoint["horizon"])
    split_definition_df = None
    split_source = "ratio_fallback"
    if benchmark_split_path.exists():
        split_definition_df = pd.read_parquet(benchmark_split_path)
        if not split_definition_df["input_length"].eq(int(checkpoint["input_length"])).all():
            raise ValueError("Frozen benchmark split input_length does not match the STGCN checkpoint.")
        if not split_definition_df["horizon"].eq(int(checkpoint["horizon"])).all():
            raise ValueError("Frozen benchmark split horizon does not match the STGCN checkpoint.")
        split_source = "frozen_benchmark"
    train_split, val_split, test_split = _split_masked_samples(
        x,
        y,
        y_mask,
        target_timestamps,
        split_definition_df=split_definition_df,
    )
    train_norm, val_norm, test_norm, target_mean, target_std = _standardize_masked_splits(train_split, val_split, test_split)

    train_loader = DataLoader(MaskedTrafficWindowDataset(train_norm.x, train_norm.y, train_norm.y_mask), batch_size=16, shuffle=False)
    val_loader = DataLoader(MaskedTrafficWindowDataset(val_norm.x, val_norm.y, val_norm.y_mask), batch_size=16, shuffle=False)
    test_loader = DataLoader(MaskedTrafficWindowDataset(test_norm.x, test_norm.y, test_norm.y_mask), batch_size=16, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    edge_index = torch.tensor(
        edges[["src_window_node_index", "dst_window_node_index"]].to_numpy().T,
        dtype=torch.long,
        device=device,
    )
    edge_weight = torch.tensor(edges["weight"].to_numpy(dtype=np.float32), dtype=torch.float32, device=device)

    model = STGCNForecast(
        input_features=int(checkpoint.get("input_features", 2)),
        hidden_channels=int(checkpoint.get("hidden_channels", 24)),
        kernel_size=3,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    train_pred, train_actual, train_mask = _predict_split(model, train_loader, edge_index, edge_weight, target_mean, target_std, device)
    val_pred, val_actual, val_mask = _predict_split(model, val_loader, edge_index, edge_weight, target_mean, target_std, device)
    test_pred, test_actual, test_mask = _predict_split(model, test_loader, edge_index, edge_weight, target_mean, target_std, device)

    all_rows = pd.concat(
        [
            _rows_for_split("train", train_split.target_timestamps, train_pred, train_actual, train_mask, nodes),
            _rows_for_split("validation", val_split.target_timestamps, val_pred, val_actual, val_mask, nodes),
            _rows_for_split("test", test_split.target_timestamps, test_pred, test_actual, test_mask, nodes),
        ],
        ignore_index=True,
    )

    observed_rows = all_rows[all_rows["target_observed"] == 1].copy()
    train_rows = observed_rows[observed_rows["split"] == "train"].copy()

    profile = build_residual_profile(train_rows, min_node_hour_samples=4, min_node_samples=24)
    scored = score_residual_anomalies(observed_rows, profile)

    train_abs_z = scored.loc[scored["split"] == "train", "residual_robust_zscore"].abs().dropna()
    train_abs_residual = scored.loc[scored["split"] == "train", "abs_residual"].dropna()
    adaptive_threshold = float(np.quantile(train_abs_z, train_quantile)) if not train_abs_z.empty else anomaly_threshold_floor
    anomaly_threshold = max(float(anomaly_threshold_floor), adaptive_threshold)
    adaptive_abs_residual = (
        float(np.quantile(train_abs_residual, abs_residual_quantile)) if not train_abs_residual.empty else abs_residual_floor
    )
    abs_residual_threshold = max(float(abs_residual_floor), adaptive_abs_residual)
    scored = apply_anomaly_threshold(
        scored,
        anomaly_threshold=anomaly_threshold,
        abs_residual_threshold=abs_residual_threshold,
    )

    forecasts_out = processed_dir / "stgcn_relaxed_forecast_rows.parquet"
    profile_out = processed_dir / "stgcn_relaxed_residual_profile.parquet"
    anomalies_out = processed_dir / "stgcn_relaxed_anomaly_scores.parquet"

    all_rows.to_parquet(forecasts_out, index=False)
    flatten_residual_profile(profile).to_parquet(profile_out, index=False)
    scored.to_parquet(anomalies_out, index=False)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "anomaly_threshold": float(anomaly_threshold),
        "anomaly_threshold_floor": float(anomaly_threshold_floor),
        "train_quantile": float(train_quantile),
        "training_residual_abs_z_quantile": float(adaptive_threshold),
        "abs_residual_threshold": float(abs_residual_threshold),
        "abs_residual_floor": float(abs_residual_floor),
        "abs_residual_quantile": float(abs_residual_quantile),
        "training_abs_residual_quantile": float(adaptive_abs_residual),
        "benchmark": {
            "split_source": split_source,
            "split_path": str(benchmark_split_path) if benchmark_split_path.exists() else None,
        },
        "outputs": {
            "forecast_rows": str(forecasts_out),
            "residual_profile": str(profile_out),
            "anomaly_scores": str(anomalies_out),
        },
        "summary": _summarize_anomalies(scored),
    }

    summary_out = reports_dir / "stgcn_relaxed_anomaly_summary.json"
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build anomaly scores from the relaxed STGCN forecaster.")
    parser.add_argument("--config", default="configs/datasets.yaml", help="Path to the YAML configuration file.")
    parser.add_argument("--anomaly-threshold-floor", type=float, default=3.0, help="Minimum absolute robust z-score threshold.")
    parser.add_argument("--train-quantile", type=float, default=0.99, help="Training residual quantile used to calibrate the final threshold.")
    parser.add_argument("--abs-residual-quantile", type=float, default=0.90, help="Training absolute residual quantile used as a second anomaly gate.")
    parser.add_argument("--abs-residual-floor", type=float, default=50.0, help="Minimum absolute residual gate in traffic volume units.")
    args = parser.parse_args()

    summary = build_stgcn_relaxed_anomalies(
        args.config,
        anomaly_threshold_floor=args.anomaly_threshold_floor,
        train_quantile=args.train_quantile,
        abs_residual_quantile=args.abs_residual_quantile,
        abs_residual_floor=args.abs_residual_floor,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
