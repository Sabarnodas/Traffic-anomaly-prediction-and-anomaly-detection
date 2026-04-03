from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from traffic_anomaly.config import load_config
from traffic_anomaly.models.dcrnn import DCRNNForecast, build_random_walk_supports
from traffic_anomaly.pipelines.train_stgcn_baseline import (
    TrafficWindowDataset,
    _build_samples,
    _evaluate,
    _naive_last_value_metrics,
    _split_samples,
    _standardize_splits,
)


def train_dcrnn_baseline(
    config_path: str | Path,
    *,
    input_length: int = 12,
    horizon: int = 1,
    epochs: int = 8,
    batch_size: int = 16,
    learning_rate: float = 1e-3,
    hidden_dim: int = 32,
    max_diffusion_step: int = 2,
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
    edge_index = torch.tensor(
        edges[["src_window_node_index", "dst_window_node_index"]].to_numpy().T,
        dtype=torch.long,
        device=device,
    )
    edge_weight = torch.tensor(edges["weight"].to_numpy(), dtype=torch.float32, device=device)
    forward_support, backward_support = build_random_walk_supports(
        edge_index,
        edge_weight,
        num_nodes=int(len(window_nodes)),
        device=device,
    )

    model = DCRNNForecast(input_dim=1, hidden_dim=hidden_dim, max_diffusion_step=max_diffusion_step).to(device)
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
            pred = model(batch_x, forward_support, backward_support)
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
                pred = model(batch_x, forward_support, backward_support)
                val_loss += float(loss_fn(pred, batch_y).item())
                val_batches += 1
        avg_val_loss = val_loss / max(val_batches, 1)
        history.append({"epoch": epoch, "train_loss": avg_train_loss, "val_loss": avg_val_loss})
        if avg_val_loss < best_val:
            best_val = avg_val_loss
            best_state = model.state_dict()

    if best_state is not None:
        model.load_state_dict(best_state)

    val_metrics, _, _ = _evaluate(model, val_loader, forward_support, backward_support, target_mean, target_std, device)
    test_metrics, test_predictions, test_targets = _evaluate(
        model,
        test_loader,
        forward_support,
        backward_support,
        target_mean,
        target_std,
        device,
    )
    naive_val_metrics = _naive_last_value_metrics(val_split)
    naive_test_metrics = _naive_last_value_metrics(test_split)

    model_path = model_dir / "dcrnn_baseline.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_length": input_length,
            "horizon": horizon,
            "node_count": int(len(window_nodes)),
            "target_mean": target_mean,
            "target_std": target_std,
            "hidden_dim": hidden_dim,
            "max_diffusion_step": max_diffusion_step,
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
            "hidden_dim": hidden_dim,
            "max_diffusion_step": max_diffusion_step,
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
    predictions_out = processed_dir / "dcrnn_test_predictions.parquet"
    pd.DataFrame(prediction_rows).to_parquet(predictions_out, index=False)
    summary["artifacts"]["test_predictions_path"] = str(predictions_out)

    summary_out = reports_dir / "dcrnn_training_summary.json"
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a DCRNN baseline on the stable traffic graph window.")
    parser.add_argument("--config", default="configs/datasets.yaml", help="Path to the YAML configuration file.")
    parser.add_argument("--epochs", type=int, default=8, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=16, help="Mini-batch size.")
    parser.add_argument("--input-length", type=int, default=12, help="Number of historical hours per sample.")
    parser.add_argument("--horizon", type=int, default=1, help="Forecast horizon in hours.")
    parser.add_argument("--hidden-dim", type=int, default=32, help="Hidden dimension.")
    parser.add_argument("--max-diffusion-step", type=int, default=2, help="Number of diffusion hops.")
    args = parser.parse_args()

    summary = train_dcrnn_baseline(
        args.config,
        input_length=args.input_length,
        horizon=args.horizon,
        epochs=args.epochs,
        batch_size=args.batch_size,
        hidden_dim=args.hidden_dim,
        max_diffusion_step=args.max_diffusion_step,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
