from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from traffic_anomaly.config import load_config
from traffic_anomaly.features.tabular_baseline import build_tabular_baseline_features, regression_metrics
from traffic_anomaly.pipelines.train_stgcn_relaxed_baseline import (
    _build_masked_samples,
    _split_masked_samples,
)


FEATURE_COLUMNS = [
    "window_node_index",
    "hour",
    "day_of_week",
    "lag_1_volume",
    "lag_2_volume",
    "lag_3_volume",
    "lag_6_volume",
    "lag_12_volume",
    "rolling_mean_3",
    "rolling_mean_6",
    "rolling_mean_12",
    "rolling_std_6",
    "rolling_std_12",
    "observed_frac_3",
    "observed_frac_6",
    "observed_frac_12",
]

CATEGORICAL_COLUMNS = ["window_node_index", "hour", "day_of_week"]
NUMERIC_COLUMNS = [column for column in FEATURE_COLUMNS if column not in CATEGORICAL_COLUMNS]


def train_tabular_relaxed_baseline(
    config_path: str | Path,
    *,
    max_iter: int = 250,
    max_depth: int = 6,
    learning_rate: float = 0.05,
    min_samples_leaf: int = 40,
) -> dict[str, object]:
    # Force single-threaded execution so sklearn does not open worker pools that
    # are blocked by the desktop sandbox on Windows.
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"

    config = load_config(config_path)
    processed_dir = config.outputs.processed_dir
    reports_dir = config.outputs.manifest_path.parent
    reports_dir.mkdir(parents=True, exist_ok=True)

    panel = pd.read_parquet(processed_dir / "traffic_relaxed_graph_panel.parquet")
    mask = pd.read_parquet(processed_dir / "traffic_relaxed_graph_mask.parquet")
    split_definition_df = pd.read_parquet(processed_dir / "traffic_relaxed_benchmark_split.parquet")

    input_length = int(split_definition_df["input_length"].iloc[0])
    horizon = int(split_definition_df["horizon"].iloc[0])

    x, y, y_mask, target_timestamps = _build_masked_samples(
        panel,
        mask,
        input_length=input_length,
        horizon=horizon,
    )
    train_split, val_split, test_split = _split_masked_samples(
        x,
        y,
        y_mask,
        target_timestamps,
        split_definition_df=split_definition_df,
    )

    train_tabular = build_tabular_baseline_features(train_split)
    val_tabular = build_tabular_baseline_features(val_split)
    test_tabular = build_tabular_baseline_features(test_split)

    model = Pipeline(
        steps=[
            (
                "prep",
                ColumnTransformer(
                    transformers=[
                        (
                            "categorical",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                            CATEGORICAL_COLUMNS,
                        ),
                        ("numeric", "passthrough", NUMERIC_COLUMNS),
                    ]
                ),
            ),
            (
                "model",
                HistGradientBoostingRegressor(
                    loss="squared_error",
                    learning_rate=learning_rate,
                    max_iter=max_iter,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    random_state=42,
                ),
            ),
        ]
    )
    with threadpool_limits(limits=1):
        model.fit(train_tabular[FEATURE_COLUMNS], train_tabular["target_volume"])
        train_pred = model.predict(train_tabular[FEATURE_COLUMNS])
        val_pred = model.predict(val_tabular[FEATURE_COLUMNS])
        test_pred = model.predict(test_tabular[FEATURE_COLUMNS])

    train_metrics = regression_metrics(train_tabular["target_volume"], train_pred)
    val_metrics = regression_metrics(val_tabular["target_volume"], val_pred)
    test_metrics = regression_metrics(test_tabular["target_volume"], test_pred)

    naive_train = regression_metrics(train_tabular["target_volume"], train_tabular["lag_1_volume"])
    naive_val = regression_metrics(val_tabular["target_volume"], val_tabular["lag_1_volume"])
    naive_test = regression_metrics(test_tabular["target_volume"], test_tabular["lag_1_volume"])

    test_predictions = test_tabular[
        [
            "sample_index",
            "ts_hour",
            "date",
            "hour",
            "day_of_week",
            "window_node_index",
            "target_volume",
            "lag_1_volume",
        ]
    ].copy()
    test_predictions["predicted_volume"] = test_pred
    test_predictions["abs_error"] = (test_predictions["predicted_volume"] - test_predictions["target_volume"]).abs()
    predictions_out = processed_dir / "tabular_relaxed_baseline_test_predictions.parquet"
    test_predictions.to_parquet(predictions_out, index=False)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "model": {
            "name": "hist_gradient_boosting_regressor",
            "max_iter": int(max_iter),
            "max_depth": int(max_depth),
            "learning_rate": float(learning_rate),
            "min_samples_leaf": int(min_samples_leaf),
        },
        "training": {
            "split_source": "frozen_benchmark",
            "input_length": input_length,
            "horizon": horizon,
            "node_count": int(panel.shape[1] - 1),
            "train_samples": int(len(train_split.x)),
            "val_samples": int(len(val_split.x)),
            "test_samples": int(len(test_split.x)),
        },
        "benchmark": {
            "split_path": str(processed_dir / "traffic_relaxed_benchmark_split.parquet"),
            "input_length": input_length,
            "horizon": horizon,
        },
        "training_rows": {
            "train": int(len(train_tabular)),
            "validation": int(len(val_tabular)),
            "test": int(len(test_tabular)),
        },
        "metrics": {
            "train": train_metrics,
            "validation": val_metrics,
            "test": test_metrics,
            "naive_last_value_train": naive_train,
            "naive_last_value_validation": naive_val,
            "naive_last_value_test": naive_test,
        },
        "artifacts": {
            "test_predictions_path": str(predictions_out),
        },
    }

    summary_out = reports_dir / "tabular_relaxed_baseline_summary.json"
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a non-graph tabular baseline on the frozen relaxed benchmark.")
    parser.add_argument("--config", default="configs/datasets.yaml", help="Path to the YAML configuration file.")
    parser.add_argument("--max-iter", type=int, default=250, help="Number of boosting iterations.")
    parser.add_argument("--max-depth", type=int, default=6, help="Maximum tree depth.")
    parser.add_argument("--learning-rate", type=float, default=0.05, help="Boosting learning rate.")
    parser.add_argument("--min-samples-leaf", type=int, default=40, help="Minimum samples per leaf.")
    args = parser.parse_args()

    summary = train_tabular_relaxed_baseline(
        args.config,
        max_iter=args.max_iter,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        min_samples_leaf=args.min_samples_leaf,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
