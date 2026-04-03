from __future__ import annotations

import unittest

import pandas as pd

from traffic_anomaly.features.traffic import build_traffic_hourly, compute_dfai


class TrafficFeatureTests(unittest.TestCase):
    def test_build_traffic_hourly_unpivots_24_hour_columns(self) -> None:
        row = {
            "ID": 1,
            "SegmentID": 100,
            "Roadway Name": "Main St",
            "From": "A",
            "To": "B",
            "Direction": "NB",
            "Date": "2025-01-01",
        }
        for hour in range(24):
            column = [
                "12:00-1:00 AM",
                "1:00-2:00AM",
                "2:00-3:00AM",
                "3:00-4:00AM",
                "4:00-5:00AM",
                "5:00-6:00AM",
                "6:00-7:00AM",
                "7:00-8:00AM",
                "8:00-9:00AM",
                "9:00-10:00AM",
                "10:00-11:00AM",
                "11:00-12:00PM",
                "12:00-1:00PM",
                "1:00-2:00PM",
                "2:00-3:00PM",
                "3:00-4:00PM",
                "4:00-5:00PM",
                "5:00-6:00PM",
                "6:00-7:00PM",
                "7:00-8:00PM",
                "8:00-9:00PM",
                "9:00-10:00PM",
                "10:00-11:00PM",
                "11:00-12:00AM",
            ][hour]
            row[column] = hour

        hourly = build_traffic_hourly(pd.DataFrame([row]))

        self.assertEqual(len(hourly), 24)
        self.assertEqual(hourly.iloc[0]["ts_hour"].hour, 0)
        self.assertEqual(hourly.iloc[-1]["ts_hour"].hour, 23)
        self.assertEqual(hourly.iloc[-1]["volume"], 23)

    def test_compute_dfai_requires_bidirectional_pair(self) -> None:
        hourly = pd.DataFrame(
            {
                "segment_id": [1, 1, 1],
                "direction": ["NB", "SB", "NB"],
                "ts_hour": pd.to_datetime(
                    ["2025-01-01 08:00:00", "2025-01-01 08:00:00", "2025-01-01 09:00:00"]
                ),
                "volume": [60, 40, 30],
            }
        )

        dfai = compute_dfai(hourly)

        first = dfai.loc[dfai["ts_hour"] == pd.Timestamp("2025-01-01 08:00:00")].iloc[0]
        second = dfai.loc[dfai["ts_hour"] == pd.Timestamp("2025-01-01 09:00:00")].iloc[0]
        self.assertTrue(bool(first["has_bidirectional_pair"]))
        self.assertAlmostEqual(first["dfai"], 0.2, places=3)
        self.assertFalse(bool(second["has_bidirectional_pair"]))


if __name__ == "__main__":
    unittest.main()
