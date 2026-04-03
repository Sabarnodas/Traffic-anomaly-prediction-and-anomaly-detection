from __future__ import annotations

import pandas as pd


PRIORITY_LABELS = {
    "directional_candidate": 1,
    "weather_like_candidate": 1,
    "demand_surge_candidate": 1,
    "localized_high_volume_candidate": 2,
    "localized_low_volume_candidate": 2,
    "isolated_high_volume_candidate": 3,
    "isolated_low_volume_candidate": 3,
}


def build_gold_label_scaffold(case_study_df: pd.DataFrame) -> pd.DataFrame:
    required = {
        "case_id",
        "split",
        "ts_hour",
        "segment_id",
        "primary_borough",
        "route_label",
        "directions_involved_text",
        "attribution_label",
        "attribution_confidence",
        "peak_direction",
        "peak_anomaly_direction",
        "peak_anomaly_severity",
        "peak_residual",
        "max_abs_residual_robust_zscore",
        "dfai",
        "dfai_robust_zscore",
        "dfai_regime",
        "case_rank_score",
        "case_narrative",
    }
    missing = required.difference(case_study_df.columns)
    if missing:
        raise ValueError(f"case_study_df is missing required columns: {sorted(missing)}")

    frame = case_study_df.copy()
    frame["ts_hour"] = pd.to_datetime(frame["ts_hour"])
    frame["review_priority_tier"] = frame["attribution_label"].map(PRIORITY_LABELS).fillna(4).astype(int)
    frame = frame.sort_values(
        ["review_priority_tier", "case_rank_score", "ts_hour"],
        ascending=[True, False, True],
    ).reset_index(drop=True)
    frame["review_order"] = frame.index + 1

    scaffold = pd.DataFrame(
        {
            "review_order": frame["review_order"].astype(int),
            "review_priority_tier": frame["review_priority_tier"].astype(int),
            "case_id": frame["case_id"],
            "split": frame["split"],
            "ts_hour": frame["ts_hour"].dt.strftime("%Y-%m-%d %H:%M:%S"),
            "segment_id": frame["segment_id"].astype(int),
            "primary_borough": frame["primary_borough"].fillna("Unknown"),
            "route_label": frame["route_label"],
            "directions_involved_text": frame["directions_involved_text"],
            "candidate_label": frame["attribution_label"],
            "candidate_confidence": frame["attribution_confidence"],
            "peak_direction": frame["peak_direction"],
            "peak_anomaly_direction": frame["peak_anomaly_direction"],
            "peak_anomaly_severity": frame["peak_anomaly_severity"],
            "peak_residual": frame["peak_residual"].round(3),
            "residual_robust_zscore": frame["max_abs_residual_robust_zscore"].round(3),
            "dfai": frame["dfai"].round(6),
            "dfai_robust_zscore": frame["dfai_robust_zscore"].round(3),
            "dfai_regime": frame["dfai_regime"],
            "case_rank_score": frame["case_rank_score"].round(3),
            "case_narrative": frame["case_narrative"],
            "review_status": "pending",
            "reviewer_id": "",
            "review_date": "",
            "true_anomaly": "",
            "likely_type": "",
            "reviewer_confidence": "",
            "candidate_label_match": "",
            "review_notes": "",
        }
    )
    return scaffold


def summarize_gold_label_scaffold(scaffold_df: pd.DataFrame) -> dict[str, object]:
    required = {"review_order", "review_priority_tier", "candidate_label", "split", "review_status"}
    missing = required.difference(scaffold_df.columns)
    if missing:
        raise ValueError(f"scaffold_df is missing required columns: {sorted(missing)}")

    summary = {
        "row_count": int(len(scaffold_df)),
        "by_candidate_label": scaffold_df["candidate_label"].value_counts().to_dict(),
        "by_split": scaffold_df["split"].value_counts().to_dict(),
        "by_priority_tier": scaffold_df["review_priority_tier"].value_counts().sort_index().to_dict(),
        "pending_count": int(scaffold_df["review_status"].eq("pending").sum()),
    }
    return summary
