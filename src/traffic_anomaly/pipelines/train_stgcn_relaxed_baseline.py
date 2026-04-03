from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from traffic_anomaly.config import load_config
from traffic_anomaly.features.benchmark import validate_frozen_benchmark_split
from traffic_anomaly.models.stgcn import STGCNForecast


@dataclass(frozen=True)
class MaskedWindowedSplit:
    x: np.ndarray
    y: np.ndarray
    y_mask: np.ndarray
    target_timestamps: list[str]


class MaskedTrafficWindowDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, y_mask: np.ndarray) -> None:
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.y_mask = torch.tensor(y_mask, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.x[index], self.y[index], self.y_mask[index]


def _build_masked_samples(
    panel_df: pd.DataFrame,
    mask_df: pd.DataFrame,
    *,
    input_length: int = 12,
    horizon: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    timestamps = pd.to_datetime(panel_df["ts_hour"])
    values = panel_df.drop(columns=["ts_hour"]).to_numpy(dtype=np.float32)
    masks = mask_df.drop(columns=["ts_hour"]).to_numpy(dtype=np.float32)

    xs, ys, y_masks, target_ts = [], [], [], []
    for start in range(0, len(values) - input_length - horizon + 1):
        end = start + input_length
        target_idx = end + horizon - 1
        x_volume = values[start:end]
        x_mask = masks[start:end]
        xs.append(np.stack([x_volume, x_mask], axis=-1))
        ys.append(values[target_idx])
        y_masks.append(masks[target_idx])
        target_ts.append(str(timestamps.iloc[target_idx]))
    return np.stack(xs), np.stack(ys), np.stack(y_masks), target_ts


def _split_masked_samples(
    x: np.ndarray,
    y: np.ndarray,
    y_mask: np.ndarray,
    timestamps: list[str],
    *,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    split_definition_df: pd.DataFrame | None = None,
) -> tuple[MaskedWindowedSplit, MaskedWindowedSplit, MaskedWindowedSplit]:
    if split_definition_df is not None:
        validated = validate_frozen_benchmark_split(
            split_definition_df,
            timestamps,
            input_length=int(split_definition_df["input_length"].iloc[0]),
            horizon=int(split_definition_df["horizon"].iloc[0]),
        )

        def from_split(split_name: str) -> MaskedWindowedSplit:
            indices = validated.loc[validated["split"] == split_name, "sample_index"].to_numpy(dtype=int)
            return MaskedWindowedSplit(
                x[indices],
                y[indices],
                y_mask[indices],
                [timestamps[idx] for idx in indices],
            )

        return from_split("train"), from_split("validation"), from_split("test")

    total = len(x)
    train_end = int(total * train_ratio)
    val_end = int(total * (train_ratio + val_ratio))
    return (
        MaskedWindowedSplit(x[:train_end], y[:train_end], y_mask[:train_end], timestamps[:train_end]),
        MaskedWindowedSplit(x[train_end:val_end], y[train_end:val_end], y_mask[train_end:val_end], timestamps[train_end:val_end]),
        MaskedWindowedSplit(x[val_end:], y[val_end:], y_mask[val_end:], timestamps[val_end:]),
    )


def _standardize_masked_splits(
    train: MaskedWindowedSplit,
    val: MaskedWindowedSplit,
    test: MaskedWindowedSplit,
) -> tuple[MaskedWindowedSplit, MaskedWindowedSplit, MaskedWindowedSplit, np.ndarray, np.ndarray]:
    train_volume = train.x[..., 0]
    input_mean = train_volume.mean(axis=(0, 1), keepdims=True)
    input_std = train_volume.std(axis=(0, 1), keepdims=True)
    input_std = np.where(input_std < 1e-6, 1.0, input_std)

    observed_targets = train.y[train.y_mask > 0]
    target_mean = np.array([observed_targets.mean() if observed_targets.size else train.y.mean()], dtype=np.float32)
    target_std = np.array([observed_targets.std() if observed_targets.size else train.y.std()], dtype=np.float32)
    target_std = np.where(target_std < 1e-6, 1.0, target_std)

    def normalize(split: MaskedWindowedSplit) -> MaskedWindowedSplit:
        volume = (split.x[..., 0] - input_mean) / input_std
        mask = split.x[..., 1]
        x_norm = np.stack([volume, mask], axis=-1)
        y_norm = (split.y - target_mean) / target_std
        return MaskedWindowedSplit(x_norm, y_norm, split.y_mask, split.target_timestamps)

    return normalize(train), normalize(val), normalize(test), target_mean, target_std


def _masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weighted = ((pred - target) ** 2) * mask
    denom = mask.sum().clamp_min(1.0)
    return weighted.sum() / denom


def _masked_metrics(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    valid = mask > 0
    pred_valid = pred[valid]
    target_valid = target[valid]
    if pred_valid.size == 0:
        return {"mae": float("nan"), "rmse": float("nan"), "mape": float("nan")}
    mae = float(np.mean(np.abs(pred_valid - target_valid)))
    rmse = float(np.sqrt(np.mean((pred_valid - target_valid) ** 2)))
    denom = np.clip(np.abs(target_valid), 1.0, None)
    mape = float(np.mean(np.abs(pred_valid - target_valid) / denom))
    return {"mae": mae, "rmse": rmse, "mape": mape}


def _evaluate_masked(
    model: STGCNForecast,
    loader: DataLoader,
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor,
    target_mean: np.ndarray,
    target_std: np.ndarray,
    device: torch.device,
) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    preds, targets, masks = [], [], []
    with torch.no_grad():
        for batch_x, batch_y, batch_mask in loader:
            batch_x = batch_x.to(device)
            pred = model(batch_x, edge_index, edge_weight)
            preds.append(pred.cpu().numpy())
            targets.append(batch_y.numpy())
            masks.append(batch_mask.numpy())
    pred_arr = np.concatenate(preds, axis=0) * target_std + target_mean
    target_arr = np.concatenate(targets, axis=0) * target_std + target_mean
    mask_arr = np.concatenate(masks, axis=0)
    return _masked_metrics(pred_arr, target_arr, mask_arr), pred_arr, target_arr, mask_arr


def _naive_last_value_masked_metrics(split: MaskedWindowedSplit, target_mean: np.ndarray, target_std: np.ndarray) -> dict[str, float]:
    pred_arr = split.x[..., 0][:, -1, :] * target_std + target_mean
    target_arr = split.y * target_std + target_mean
    return _masked_metrics(pred_arr, target_arr, split.y_mask)


def train_stgcn_relaxed_baseline(
    config_path: str | Path,
    *,
    input_length: int = 12,
    horizon: int = 1,
    epochs: int = 6,
    batch_size: int = 8,
    learning_rate: float = 1e-3,
    hidden_channels: int = 24,
    random_seed: int = 42,
    edge_path: str | Path | None = None,
    model_output_name: str = "stgcn_relaxed_baseline.pt",
    summary_output_name: str = "stgcn_relaxed_training_summary.json",
    predictions_output_name: str = "stgcn_relaxed_test_predictions.parquet",
) -> dict:
    config = load_config(config_path)
    processed_dir = config.outputs.processed_dir
    reports_dir = config.outputs.manifest_path.parent
    model_dir = Path("models")
    model_dir.mkdir(parents=True, exist_ok=True)

    panel = pd.read_parquet(processed_dir / "traffic_relaxed_graph_panel.parquet")
    mask = pd.read_parquet(processed_dir / "traffic_relaxed_graph_mask.parquet")
    resolved_edge_path = Path(edge_path) if edge_path is not None else processed_dir / "traffic_relaxed_graph_edges.parquet"
    edges = pd.read_parquet(resolved_edge_path)
    nodes = pd.read_parquet(processed_dir / "traffic_relaxed_graph_nodes.parquet")
    benchmark_split_path = processed_dir / "traffic_relaxed_benchmark_split.parquet"

    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_seed)

    x, y, y_mask, target_timestamps = _build_masked_samples(
        panel,
        mask,
        input_length=input_length,
        horizon=horizon,
    )
    split_source = "ratio_fallback"
    split_definition_df = None
    if benchmark_split_path.exists():
        split_definition_df = pd.read_parquet(benchmark_split_path)
        if not split_definition_df["input_length"].eq(int(input_length)).all():
            raise ValueError("Frozen benchmark split input_length does not match the requested configuration.")
        if not split_definition_df["horizon"].eq(int(horizon)).all():
            raise ValueError("Frozen benchmark split horizon does not match the requested configuration.")
        split_source = "frozen_benchmark"
    train_split, val_split, test_split = _split_masked_samples(
        x,
        y,
        y_mask,
        target_timestamps,
        split_definition_df=split_definition_df,
    )
    train_norm, val_norm, test_norm, target_mean, target_std = _standardize_masked_splits(train_split, val_split, test_split)

    train_generator = torch.Generator()
    train_generator.manual_seed(random_seed)

    train_loader = DataLoader(
        MaskedTrafficWindowDataset(train_norm.x, train_norm.y, train_norm.y_mask),
        batch_size=batch_size,
        shuffle=True,
        generator=train_generator,
    )
    val_loader = DataLoader(MaskedTrafficWindowDataset(val_norm.x, val_norm.y, val_norm.y_mask), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(MaskedTrafficWindowDataset(test_norm.x, test_norm.y, test_norm.y_mask), batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    edge_index = torch.tensor(
        edges[["src_window_node_index", "dst_window_node_index"]].to_numpy().T,
        dtype=torch.long,
        device=device,
    )
    edge_weight = torch.tensor(edges["weight"].to_numpy(dtype=np.float32), dtype=torch.float32, device=device)

    model = STGCNForecast(input_features=2, hidden_channels=hidden_channels, kernel_size=3).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    best_val = float("inf")
    best_state = None
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        batch_count = 0
        for batch_x, batch_y, batch_mask in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            batch_mask = batch_mask.to(device)
            optimizer.zero_grad()
            pred = model(batch_x, edge_index, edge_weight)
            loss = _masked_mse(pred, batch_y, batch_mask)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())
            batch_count += 1

        avg_train_loss = running_loss / max(batch_count, 1)
        model.eval()
        val_loss = 0.0
        val_batches = 0
        with torch.no_grad():
            for batch_x, batch_y, batch_mask in val_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                batch_mask = batch_mask.to(device)
                pred = model(batch_x, edge_index, edge_weight)
                val_loss += float(_masked_mse(pred, batch_y, batch_mask).item())
                val_batches += 1
        avg_val_loss = val_loss / max(val_batches, 1)
        history.append({"epoch": epoch, "train_loss": avg_train_loss, "val_loss": avg_val_loss})
        if avg_val_loss < best_val:
            best_val = avg_val_loss
            best_state = model.state_dict()

    if best_state is not None:
        model.load_state_dict(best_state)

    val_metrics, _, _, _ = _evaluate_masked(model, val_loader, edge_index, edge_weight, target_mean, target_std, device)
    test_metrics, test_predictions, test_targets, test_masks = _evaluate_masked(
        model,
        test_loader,
        edge_index,
        edge_weight,
        target_mean,
        target_std,
        device,
    )
    naive_val_metrics = _naive_last_value_masked_metrics(val_norm, target_mean, target_std)
    naive_test_metrics = _naive_last_value_masked_metrics(test_norm, target_mean, target_std)

    model_path = model_dir / model_output_name
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_length": input_length,
            "horizon": horizon,
            "node_count": int(len(nodes)),
            "target_mean": target_mean,
            "target_std": target_std,
            "hidden_channels": hidden_channels,
            "input_features": 2,
        },
        model_path,
    )

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "device": str(device),
        "training": {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "input_length": input_length,
            "horizon": horizon,
            "hidden_channels": hidden_channels,
            "random_seed": random_seed,
            "train_samples": int(len(train_norm.x)),
            "val_samples": int(len(val_norm.x)),
            "test_samples": int(len(test_norm.x)),
            "node_count": int(len(nodes)),
            "observed_fraction_test_targets": float(test_norm.y_mask.mean()),
            "split_source": split_source,
        },
        "benchmark": {
            "split_path": str(benchmark_split_path) if benchmark_split_path.exists() else None,
            "train_timestamp_range": {
                "start": train_split.target_timestamps[0],
                "end": train_split.target_timestamps[-1],
            },
            "validation_timestamp_range": {
                "start": val_split.target_timestamps[0],
                "end": val_split.target_timestamps[-1],
            },
            "test_timestamp_range": {
                "start": test_split.target_timestamps[0],
                "end": test_split.target_timestamps[-1],
            },
        },
        "history": history,
        "metrics": {
            "validation": val_metrics,
            "test": test_metrics,
            "naive_last_value_validation": naive_val_metrics,
            "naive_last_value_test": naive_test_metrics,
        },
        "artifacts": {
            "model_path": str(model_path),
            "edge_path": str(resolved_edge_path),
        },
    }

    prediction_rows = []
    node_records = nodes[["window_node_index", "node_key", "segment_id", "direction"]].to_dict("records")
    for sample_idx, ts in enumerate(test_split.target_timestamps):
        for node_info in node_records:
            node_idx = int(node_info["window_node_index"])
            prediction_rows.append(
                {
                    "ts_hour": ts,
                    "window_node_index": node_idx,
                    "node_key": node_info["node_key"],
                    "segment_id": int(node_info["segment_id"]),
                    "direction": node_info["direction"],
                    "predicted_volume": float(test_predictions[sample_idx, node_idx]),
                    "actual_volume": float(test_targets[sample_idx, node_idx]),
                    "target_observed": int(test_masks[sample_idx, node_idx]),
                    "abs_error": float(abs(test_predictions[sample_idx, node_idx] - test_targets[sample_idx, node_idx])),
                }
            )
    predictions_out = processed_dir / predictions_output_name
    pd.DataFrame(prediction_rows).to_parquet(predictions_out, index=False)
    summary["artifacts"]["test_predictions_path"] = str(predictions_out)

    summary_out = reports_dir / summary_output_name
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a missingness-aware STGCN baseline on the relaxed graph window.")
    parser.add_argument("--config", default="configs/datasets.yaml", help="Path to the YAML configuration file.")
    parser.add_argument("--epochs", type=int, default=6, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=8, help="Mini-batch size.")
    parser.add_argument("--input-length", type=int, default=12, help="Number of historical hours per sample.")
    parser.add_argument("--horizon", type=int, default=1, help="Forecast horizon in hours.")
    parser.add_argument("--hidden-channels", type=int, default=24, help="Hidden channel width.")
    args = parser.parse_args()

    summary = train_stgcn_relaxed_baseline(
        args.config,
        input_length=args.input_length,
        horizon=args.horizon,
        epochs=args.epochs,
        batch_size=args.batch_size,
        hidden_channels=args.hidden_channels,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
