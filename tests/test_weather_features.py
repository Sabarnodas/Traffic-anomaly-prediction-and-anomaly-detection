from __future__ import annotations

import unittest

import pandas as pd

from traffic_anomaly.features.weather import compute_srdf


class WeatherFeatureTests(unittest.TestCase):
    def test_srdf_uses_snow_depth_decay_and_rain_multiplier(self) -> None:
        weather = pd.DataFrame(
            {
                "date": pd.to_datetime(["2025-01-18", "2025-01-19", "2025-01-20", "2025-01-21"]),
                "prcp": [0.0, 0.0, 0.2, 0.0],
                "snow": [0.0, 3.6, 0.0, 0.0],
                "snwd": [0.0, 2.0, 2.0, 1.0],
            }
        )

        result = compute_srdf(weather, lambda_decay=0.3, rain_on_snow_multiplier=1.4)

        self.assertEqual(result.loc[0, "srdf"], 0.0)
        self.assertGreater(result.loc[1, "srdf"], result.loc[3, "srdf"])
        self.assertTrue(bool(result.loc[2, "rain_on_snow"]))
        self.assertGreater(result.loc[2, "srdf"], result.loc[3, "srdf"])


if __name__ == "__main__":
    unittest.main()

