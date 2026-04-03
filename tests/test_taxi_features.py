from __future__ import annotations

import unittest

import pandas as pd

from traffic_anomaly.features.taxi import build_zone_taxi_features


class TaxiFeatureTests(unittest.TestCase):
    def test_zone_taxi_features_include_expected_columns(self) -> None:
        taxi = pd.DataFrame(
            {
                "tpep_pickup_datetime": pd.to_datetime(
                    [
                        "2025-01-01 08:05:00",
                        "2025-01-01 08:10:00",
                        "2025-01-01 09:00:00",
                        "2025-01-01 09:15:00",
                    ]
                ),
                "PULocationID": [1, 1, 2, 2],
                "DOLocationID": [2, 3, 1, 1],
                "trip_distance": [1.0, 2.0, 1.5, 1.2],
                "fare_amount": [10.0, 20.0, 15.0, 30.0],
            }
        )

        result = build_zone_taxi_features(taxi, rolling_window_hours=2, fare_anomaly_zscore=1.0)

        expected = {
            "zone_id",
            "ts_hour",
            "pickups",
            "dropoffs",
            "net_flow",
            "flow_baseline",
            "tdsd",
            "fare_anomaly_rate",
            "avg_fare_per_mile",
        }
        self.assertTrue(expected.issubset(result.columns))
        self.assertGreater(len(result), 0)


if __name__ == "__main__":
    unittest.main()
