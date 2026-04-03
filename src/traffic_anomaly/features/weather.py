from __future__ import annotations

import numpy as np
import pandas as pd


def compute_srdf(
    weather_df: pd.DataFrame,
    lambda_decay: float = 0.3,
    rain_on_snow_multiplier: float = 1.4,
) -> pd.DataFrame:
    required_columns = {"date", "prcp", "snow", "snwd"}
    missing = required_columns.difference(weather_df.columns)
    if missing:
        raise ValueError(f"weather_df is missing required columns: {sorted(missing)}")

    df = weather_df.copy().sort_values("date").reset_index(drop=True)
    df["rain_on_snow"] = (df["prcp"] > 0) & (df["snwd"] > 0)
    df["days_since_peak_snow"] = pd.NA
    df["srdf"] = 0.0

    if (df["snow"] > 0).any():
        peak_idx = df["snow"].idxmax()
        peak_date = pd.Timestamp(df.loc[peak_idx, "date"])
        days_since_peak = (pd.to_datetime(df["date"]) - peak_date).dt.days
        active_mask = days_since_peak >= 0
        df.loc[active_mask, "days_since_peak_snow"] = days_since_peak[active_mask]
        df.loc[active_mask, "srdf"] = (
            df.loc[active_mask, "snwd"]
            * np.exp(-lambda_decay * days_since_peak[active_mask])
        )
    else:
        df["days_since_peak_snow"] = -1

    df.loc[df["rain_on_snow"], "srdf"] *= rain_on_snow_multiplier
    return df

