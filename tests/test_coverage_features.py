from __future__ import annotations

import unittest

import pandas as pd

from traffic_anomaly.features.coverage import compute_time_overlap_summary


class CoverageFeatureTests(unittest.TestCase):
    def test_compute_time_overlap_summary_detects_no_overlap(self) -> None:
        left = pd.DataFrame({"ts_hour": pd.to_datetime(["2021-01-01 10:00:00"])})
        right = pd.DataFrame({"ts_hour": pd.to_datetime(["2025-01-01 10:00:00"])})

        summary = compute_time_overlap_summary(
            left,
            left_name="traffic",
            left_timestamp_column="ts_hour",
            right_df=right,
            right_name="taxi",
            right_timestamp_column="ts_hour",
            normalize_to="hour",
        )

        self.assertFalse(summary["has_overlap"])
        self.assertEqual(summary["overlap_points"], 0)


if __name__ == "__main__":
    unittest.main()

