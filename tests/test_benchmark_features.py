from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from traffic_anomaly.features.benchmark import (
    BENCHMARK_VERSION,
    build_frozen_benchmark_split,
    split_index_lookup,
    summarize_frozen_benchmark_split,
    validate_frozen_benchmark_split,
)


class BenchmarkFeatureTests(unittest.TestCase):
    def test_build_and_validate_frozen_benchmark_split(self) -> None:
        timestamps = pd.date_range("2025-01-01 00:00:00", periods=20, freq="h").astype(str).tolist()

        split_df = build_frozen_benchmark_split(
            timestamps,
            input_length=12,
            horizon=1,
            train_ratio=0.7,
            val_ratio=0.15,
        )
        validated = validate_frozen_benchmark_split(
            split_df,
            timestamps,
            input_length=12,
            horizon=1,
        )

        self.assertEqual(len(validated), 20)
        self.assertEqual(validated["benchmark_version"].iloc[0], BENCHMARK_VERSION)
        self.assertEqual(validated["split"].value_counts().to_dict(), {"train": 14, "validation": 3, "test": 3})

    def test_split_index_lookup_and_summary(self) -> None:
        timestamps = pd.date_range("2025-01-01 00:00:00", periods=10, freq="h").astype(str).tolist()
        split_df = build_frozen_benchmark_split(
            timestamps,
            input_length=6,
            horizon=1,
            train_ratio=0.6,
            val_ratio=0.2,
        )

        lookup = split_index_lookup(split_df)
        summary = summarize_frozen_benchmark_split(split_df)

        self.assertTrue(np.array_equal(lookup["train"], np.array([0, 1, 2, 3, 4, 5])))
        self.assertTrue(np.array_equal(lookup["validation"], np.array([6, 7])))
        self.assertTrue(np.array_equal(lookup["test"], np.array([8, 9])))
        self.assertEqual(summary["sample_count"], 10)
        self.assertEqual(summary["timestamp_ranges"]["train"]["start"], "2025-01-01 00:00:00")
        self.assertEqual(summary["timestamp_ranges"]["test"]["end"], "2025-01-01 09:00:00")


if __name__ == "__main__":
    unittest.main()
