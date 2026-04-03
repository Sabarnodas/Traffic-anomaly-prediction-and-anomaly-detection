from __future__ import annotations

import unittest

import pandas as pd

from traffic_anomaly.features.baseline import (
    build_baseline_modeling_table,
    build_hierarchical_baseline_profile,
    score_hierarchical_baseline_anomalies,
)


class BaselineFeatureTests(unittest.TestCase):
    def test_baseline_scoring_flags_large_positive_residual(self) -> None:
        traffic = pd.DataFrame(
            {
                "count_id": [1, 2, 3, 4, 5],
                "segment_id": [10, 10, 10, 10, 10],
                "roadway_name": ["Main"] * 5,
                "from_street": ["A"] * 5,
                "to_street": ["B"] * 5,
                "direction": ["NB"] * 5,
                "date": pd.to_datetime(["2021-01-04", "2021-01-11", "2021-01-18", "2021-01-25", "2021-02-01"]),
                "hour_label": ["8:00-9:00AM"] * 5,
                "volume": [100.0, 102.0, 98.0, 101.0, 200.0],
                "hour": [8] * 5,
                "ts_hour": pd.to_datetime(
                    ["2021-01-04 08:00:00", "2021-01-11 08:00:00", "2021-01-18 08:00:00", "2021-01-25 08:00:00", "2021-02-01 08:00:00"]
                ),
                "day_of_week": [0] * 5,
                "is_weekend": [False] * 5,
                "month": [1, 1, 1, 1, 2],
            }
        )
        registry = pd.DataFrame(
            {
                "segment_id": [10],
                "directions_present": ["NB"],
                "avg_hourly_volume": [120.0],
                "lion_match": [True],
                "left_borough_name": ["Queens"],
                "right_borough_name": ["Queens"],
                "number_travel_lanes": [2],
                "number_total_lanes": [3],
                "posted_speed": [25],
                "shape_length": [100.0],
            }
        )
        dfai = pd.DataFrame(
            {
                "segment_id": [10] * 5,
                "ts_hour": traffic["ts_hour"],
                "dfai": [None] * 5,
                "has_bidirectional_pair": [False] * 5,
            }
        )

        modeling = build_baseline_modeling_table(traffic, registry, dfai)
        profile = build_hierarchical_baseline_profile(
            modeling,
            min_samples_dow_hour=4,
            min_samples_hour=4,
            min_samples_segment=4,
        )
        scored = score_hierarchical_baseline_anomalies(modeling, profile, anomaly_z_threshold=3.0)

        final_row = scored.iloc[-1]
        self.assertEqual(final_row["baseline_level"], "segment_direction_dow_hour")
        self.assertTrue(bool(final_row["is_anomaly"]))
        self.assertEqual(final_row["anomaly_direction"], "high_volume")


if __name__ == "__main__":
    unittest.main()
