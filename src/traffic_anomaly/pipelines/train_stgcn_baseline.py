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
from traffic_anomaly.models.stgcn import STGCNForecast


@dataclass(frozen=True)
class WindowedSplit:
    x: np.ndarray
    y: np.ndarray
    target_timestamps: list[str]


class TrafficWindowDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[index], self.y[index]


def _build_samples(panel_df: pd.DataFrame, input_length: int = 12, horizon: int = 1) -> tuple[np.ndarray, np.ndarray, list[str]]:
    timestamps = pd.to_datetime(panel_df["ts_hour"])
    values = panel_df.drop(columns=["ts_hour"]).to_numpy(dtype=np.float32)
    xs, ys, target_ts = [], [], []
    for start in range(0, len(values) - input_length - horizon + 1):
        end = start + input_length
        target_idx = end + horizon - 1
        xs.append(values[start:end, :, None])
        ys.append(values[target_idx])
        target_ts.append(str(timestamps.iloc[target_idx]))
    return np.stack(xs), np.stack(ys), target_ts


def _split_samples(
    x: np.ndarray,
    y: np.ndarray,
    timestamps: list[str],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
) -> tuple[WindowedSplit, WindowedSplit, WindowedSplit]:
    total = len(x)
    train_end = int(total * train_ratio)
    val_end = int(total * (train_ratio + val_ratio))
    return (
        WindowedSplit(x[:train_end], y[:train_end], timestamps[:train_end]),
        WindowedSplit(x[train_end:val_end], y[train_end:val_end], timestamps[train_end:val_end]),
        WindowedSplit(x[val_end:], y[val_end:], timestamps[val_end:]),
    )


def _standardize_splits(
    train: WindowedSplit,
    val: WindowedSplit,
    test: WindowedSplit,
) -> tuple[WindowedSplit, WindowedSplit, WindowedSplit, np.ndarray, np.ndarray]:
    mean = train.x.mean(axis=(0, 1), keepdims=True)
    std = train.x.std(axis=(0, 1), keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)

    target_mean = train.y.mean(axis=0, keepdims=True)
    target_std = train.y.std(axis=0, keepdims=True)
    target_std = np.where(target_std < 1e-6, 1.0, target_std)

    def normalize(split: WindowedSplit) -> WindowedSplit:
        x_norm = (split.x - mean) / std
        y_norm = (split.y - target_mean) / target_std
        return WindowedSplit(x_norm, y_norm, split.target_timestamps)

    return normalize(train), normalize(val), normalize(test), target_mean.squeeze(0), target_std.squeeze(0)


def _edge_tensors(edge_df: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
    edge_index = torch.tensor(
        edge_df[["src_window_node_index", "dst_window_node_index"]].to_numpy().T,
        dtype=torch.long,
    )
    edge_weight = torch.tensor(edge_df["weight"].to_numpy(dtype=np.float32), dtype=torch.float32)
    return edge_index, edge_weight


def _evaluate(
    model: STGCNForecast,
    loader: DataLoader,
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor,
    target_mean: np.ndarray,
    target_std: np.ndarray,
    device: torch.device,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            pred = model(batch_x, edge_index, edge_weight)
            preds.append(pred.cpu().numpy())
            targets.append(batch_y.cpu().numpy())

    pred_arr = np.concatenate(preds, axis=0) * target_std + target_mean
    target_arr = np.concatenate(targets, axis=0) * target_std + target_mean
    mae = float(np.mean(np.abs(pred_arr - target_arr)))
    rmse = float(np.sqrt(np.mean((pred_arr - target_arr) ** 2)))
    denom = np.clip(np.abs(target_arr), 1.0, None)
    mape = float(np.mean(np.abs(pred_arr - target_arr) / denom))
    return {"mae": mae, "rmse": rmse, "mape": mape}, pred_arr, target_arr


def _naive_last_value_metrics(split: WindowedSplit) -> dict[str, float]:
    pred_arr = split.x[:, -1, :, 0]
    target_arr = split.y
    mae = float(np.mean(np.abs(pred_arr - target_arr)))
    rmse = float(np.sqrt(np.mean((pred_arr - target_arr) ** 2)))
    denom = np.clip(np.abs(target_arr), 1.0, None)
    mape = float(np.mean(np.abs(pred_arr - target_arr) / denom))
    return {"mae": mae, "rmse": rmse, "mape": mape}


def train_stgcn_baseline(
    config_path: str | Path,
    *,
    input_length: int = 12,
    horizon: int = 1,
    epochs: int = 8,
    batch_size: int = 16,
    learning_rate: float = 1e-3,
) -> dict:
    config = load_config(config_path)
    processed_dir = config.outputs.processed_dir
    reports_dir = config.outputs.manifest_path.parent
    model_dir = Path("models")
    model_dir.mkdir(parents=True, exist_ok=True)

    panel = pd.read_parquet(processed_dir / "traffic_graph_window_panel.parquet")
    edges = pd.read_parquet(processed_dir / "traffic_graph_window_edges.parquet")
    window_nodes = pd.read_parquet(processed_dir / "traffic_graph_window_nodes.parquet")

    x, y, target_timestamps = _build_samples(panel, input_length=input_length, horizon=horizon)
    train_split, val_split, test_split = _split_samples(x, y, target_timestamps)
    train_norm, val_norm, test_norm, target_mean, target_std = _standardize_splits(train_split, val_split, test_split)

    train_loader = DataLoader(TrafficWindowDataset(train_norm.x, train_norm.y), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TrafficWindowDataset(val_norm.x, val_norm.y), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(TrafficWindowDataset(test_norm.x, test_norm.y), batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    edge_index, edge_weight = _edge_tensors(edges)
    edge_index = edge_index.to(device)
    edge_weight = edge_weight.to(device)

    model = STGCNForecast(input_features=1, hidden_channels=32, kernel_size=3).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()

    best_val = float("inf")
    best_state = None
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        batch_count = 0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            pred = model(batch_x, edge_index, edge_weight)
            loss = loss_fn(pred, batch_y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())
            batch_count += 1

        avg_train_loss = running_loss / max(batch_count, 1)
        model.eval()
        val_loss = 0.0
        val_batches = 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                pred = model(batch_x, edge_index, edge_weight)
                val_loss += float(loss_fn(pred, batch_y).item())
                val_batches += 1
        avg_val_loss = val_loss / max(val_batches, 1)
        history.append({"epoch": epoch, "train_loss": avg_train_loss, "val_loss": avg_val_loss})
        if avg_val_loss < best_val:
            best_val = avg_val_loss
            best_state = model.state_dict()

    if best_state is not None:
        model.load_state_dict(best_state)

    val_metrics, _, _ = _evaluate(model, val_loader, edge_index, edge_weight, target_mean, target_std, device)
    test_metrics, test_predictions, test_targets = _evaluate(
        model,
        test_loader,
        edge_index,
        edge_weight,
        target_mean,
        target_std,
        device,
    )
    naive_val_metrics = _naive_last_value_metrics(val_split)
    naive_test_metrics = _naive_last_value_metrics(test_split)

    model_path = model_dir / "stgcn_baseline.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_length": input_length,
            "horizon": horizon,
            "node_count": int(len(window_nodes)),
            "target_mean": target_mean,
            "target_std": target_std,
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
            "train_samples": int(len(train_norm.x)),
            "val_samples": int(len(val_norm.x)),
            "test_samples": int(len(test_norm.x)),
            "node_count": int(len(window_nodes)),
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
        },
    }

    prediction_rows = []
    window_node_records = window_nodes[["window_node_index", "node_key", "segment_id", "direction"]].to_dict("records")
    for sample_idx, ts in enumerate(test_split.target_timestamps):
        for node_info in window_node_records:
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
                    "abs_error": float(abs(test_predictions[sample_idx, node_idx] - test_targets[sample_idx, node_idx])),
                }
            )
    predictions_out = processed_dir / "stgcn_test_predictions.parquet"
    pd.DataFrame(prediction_rows).to_parquet(predictions_out, index=False)
    summary["artifacts"]["test_predictions_path"] = str(predictions_out)

    summary_out = reports_dir / "stgcn_training_summary.json"
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a first STGCN baseline on the stable traffic graph window.")
    parser.add_argument("--config", default="configs/datasets.yaml", help="Path to the YAML configuration file.")
    parser.add_argument("--epochs", type=int, default=8, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=16, help="Mini-batch size.")
    parser.add_argument("--input-length", type=int, default=12, help="Number of historical hours per sample.")
    parser.add_argument("--horizon", type=int, default=1, help="Forecast horizon in hours.")
    args = parser.parse_args()

    summary = train_stgcn_baseline(
        args.config,
        input_length=args.input_length,
        horizon=args.horizon,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
