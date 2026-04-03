from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


def _load_summary(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _metric_block(summary: dict, prefix: str) -> dict[str, float]:
    metrics = summary["metrics"][prefix]
    return {
        "mae": float(metrics["mae"]),
        "rmse": float(metrics["rmse"]),
        "mape": float(metrics["mape"]),
    }


def compare_graph_models(
    stgcn_summary_path: str | Path = "reports/stgcn_training_summary.json",
    dcrnn_summary_path: str | Path = "reports/dcrnn_training_summary.json",
    output_path: str | Path = "reports/graph_model_comparison.json",
) -> dict:
    stgcn = _load_summary(Path(stgcn_summary_path))
    dcrnn = _load_summary(Path(dcrnn_summary_path))

    comparison = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "shared_training_context": {
            "device_stgcn": stgcn["device"],
            "device_dcrnn": dcrnn["device"],
            "node_count": stgcn["training"]["node_count"],
            "train_samples": stgcn["training"]["train_samples"],
            "val_samples": stgcn["training"]["val_samples"],
            "test_samples": stgcn["training"]["test_samples"],
            "input_length": stgcn["training"]["input_length"],
            "horizon": stgcn["training"]["horizon"],
        },
        "models": {
            "stgcn": {
                "validation": _metric_block(stgcn, "validation"),
                "test": _metric_block(stgcn, "test"),
                "naive_test": _metric_block(stgcn, "naive_last_value_test"),
            },
            "dcrnn": {
                "validation": _metric_block(dcrnn, "validation"),
                "test": _metric_block(dcrnn, "test"),
                "naive_test": _metric_block(dcrnn, "naive_last_value_test"),
            },
        },
    }

    comparison["winner_by_test_metric"] = {
        "mae": "dcrnn" if comparison["models"]["dcrnn"]["test"]["mae"] < comparison["models"]["stgcn"]["test"]["mae"] else "stgcn",
        "rmse": "dcrnn" if comparison["models"]["dcrnn"]["test"]["rmse"] < comparison["models"]["stgcn"]["test"]["rmse"] else "stgcn",
        "mape": "dcrnn" if comparison["models"]["dcrnn"]["test"]["mape"] < comparison["models"]["stgcn"]["test"]["mape"] else "stgcn",
    }
    comparison["dcrnn_minus_stgcn_test"] = {
        metric: comparison["models"]["dcrnn"]["test"][metric] - comparison["models"]["stgcn"]["test"][metric]
        for metric in ("mae", "rmse", "mape")
    }

    Path(output_path).write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    return comparison


def main() -> None:
    comparison = compare_graph_models()
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
