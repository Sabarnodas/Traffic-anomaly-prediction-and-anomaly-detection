from __future__ import annotations

from typing import Iterable

import pandas as pd


DIRECTION_ORDER = {
    "NB": 0,
    "SB": 1,
    "EB": 2,
    "WB": 3,
}


def _clean_text(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return " ".join(str(value).strip().split())


def _format_signed_volume(value: float) -> str:
    return f"{value:+,.1f}"


def _format_optional_metric(value: object, digits: int = 2) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{float(value):.{digits}f}"


def _join_directions(values: Iterable[str]) -> str:
    directions = [value for value in values if value]
    if not directions:
        return "unknown directions"
    if len(directions) == 1:
        return directions[0]
    if len(directions) == 2:
        return f"{directions[0]} and {directions[1]}"
    return ", ".join(directions[:-1]) + f", and {directions[-1]}"


def _ordered_directions(values: Iterable[str]) -> list[str]:
    unique = list(dict.fromkeys(values))
    return sorted(unique, key=lambda value: (DIRECTION_ORDER.get(str(value), 99), str(value)))


def _route_label(row: pd.Series) -> str:
    roadway = _clean_text(row.get("roadway_name"))
    from_street = _clean_text(row.get("from_street"))
    to_street = _clean_text(row.get("to_street"))
    if roadway and from_street and to_street:
        return f"{roadway} ({from_street} to {to_street})"
    if roadway:
        return roadway
    return f"segment {int(row['segment_id'])}"


def _build_direction_summary(group: pd.DataFrame) -> str:
    ordered = (
        group.assign(direction_order=group["direction"].map(lambda value: DIRECTION_ORDER.get(str(value), 99)))
        .sort_values(["direction_order", "abs_residual"], ascending=[True, False])
        .drop(columns=["direction_order"])
    )
    parts = [
        f"{row.direction} {_format_signed_volume(float(row.residual))} vehicles"
        for row in ordered.itertuples(index=False)
    ]
    return "; ".join(parts)


def build_case_study_table(
    anomaly_attribution_df: pd.DataFrame,
    segment_registry_df: pd.DataFrame,
) -> pd.DataFrame:
    required = {
        "split",
        "ts_hour",
        "segment_id",
        "direction",
        "primary_borough",
        "residual",
        "abs_residual",
        "residual_robust_zscore",
        "anomaly_direction",
        "anomaly_severity",
        "pair_pattern",
        "pairing_status",
        "dfai",
        "dfai_robust_zscore",
        "dfai_imbalance_threshold",
        "dfai_regime",
        "attribution_label",
        "attribution_family",
        "attribution_confidence",
        "attribution_basis",
    }
    missing = required.difference(anomaly_attribution_df.columns)
    if missing:
        raise ValueError(f"anomaly_attribution_df is missing required columns: {sorted(missing)}")

    frame = anomaly_attribution_df.copy()
    frame = frame[frame["is_anomaly"].eq(True)].copy()
    frame["ts_hour"] = pd.to_datetime(frame["ts_hour"])

    registry_columns = ["segment_id", "roadway_name", "from_street", "to_street", "directions_present"]
    enriched = frame.merge(segment_registry_df[registry_columns], on="segment_id", how="left")

    case_rows: list[dict[str, object]] = []
    group_columns = ["split", "ts_hour", "segment_id", "attribution_label", "attribution_family"]
    for _, group in enriched.groupby(group_columns, dropna=False):
        ordered = group.sort_values(
            ["residual_robust_zscore", "abs_residual"],
            key=lambda s: s.abs() if s.name == "residual_robust_zscore" else s,
            ascending=False,
        ).reset_index(drop=True)
        lead = ordered.iloc[0]
        directions = _ordered_directions(ordered["direction"].tolist())
        case_rows.append(
            {
                "case_id": f"{lead['ts_hour']:%Y%m%d%H}_{int(lead['segment_id'])}_{lead['attribution_label']}",
                "split": lead["split"],
                "ts_hour": lead["ts_hour"],
                "date": str(pd.Timestamp(lead["ts_hour"]).date()),
                "hour": int(pd.Timestamp(lead["ts_hour"]).hour),
                "segment_id": int(lead["segment_id"]),
                "primary_borough": lead.get("primary_borough"),
                "roadway_name": lead.get("roadway_name"),
                "from_street": lead.get("from_street"),
                "to_street": lead.get("to_street"),
                "route_label": _route_label(lead),
                "directions_present": lead.get("directions_present"),
                "direction_count": int(ordered["direction"].nunique()),
                "rows_in_case": int(len(ordered)),
                "directions_involved": "|".join(directions),
                "directions_involved_text": _join_directions(directions),
                "anomaly_directions": "|".join(ordered["anomaly_direction"].astype(str).tolist()),
                "pair_pattern": lead["pair_pattern"],
                "pairing_status": lead["pairing_status"],
                "dfai": lead.get("dfai"),
                "dfai_robust_zscore": lead.get("dfai_robust_zscore"),
                "dfai_regime": lead.get("dfai_regime"),
                "dfai_imbalance_threshold": lead.get("dfai_imbalance_threshold"),
                "attribution_label": lead["attribution_label"],
                "attribution_family": lead["attribution_family"],
                "attribution_confidence": lead["attribution_confidence"],
                "attribution_basis": lead["attribution_basis"],
                "peak_direction": lead["direction"],
                "peak_anomaly_direction": lead["anomaly_direction"],
                "peak_anomaly_severity": lead["anomaly_severity"],
                "peak_residual": float(lead["residual"]),
                "peak_abs_residual": float(lead["abs_residual"]),
                "peak_residual_robust_zscore": float(lead["residual_robust_zscore"]),
                "total_abs_residual": float(ordered["abs_residual"].sum()),
                "mean_abs_residual": float(ordered["abs_residual"].mean()),
                "max_abs_residual_robust_zscore": float(ordered["residual_robust_zscore"].abs().max()),
                "directional_evidence_rows": int(ordered["dfai_robust_zscore"].notna().sum()),
                "case_rank_score": float(
                    ordered["residual_robust_zscore"].abs().max()
                    + ordered["dfai_robust_zscore"].abs().fillna(0.0).max() * 0.25
                    + (len(ordered) - 1) * 0.5
                ),
                "direction_residual_summary": _build_direction_summary(ordered),
            }
        )

    return pd.DataFrame(case_rows).sort_values(
        ["case_rank_score", "max_abs_residual_robust_zscore", "ts_hour"],
        ascending=[False, False, True],
    ).reset_index(drop=True)


def build_case_narrative(case_row: pd.Series) -> str:
    ts_hour = pd.Timestamp(case_row["ts_hour"])
    route = case_row["route_label"]
    borough = _clean_text(case_row.get("primary_borough")) or "unknown borough"
    label = case_row["attribution_label"]
    directions_text = case_row["directions_involved_text"]
    dfai_text = _format_optional_metric(case_row.get("dfai"), digits=3)
    dfai_z_text = _format_optional_metric(case_row.get("dfai_robust_zscore"), digits=2)
    threshold_text = _format_optional_metric(case_row.get("dfai_imbalance_threshold"), digits=2)
    lead_delta = _format_signed_volume(float(case_row["peak_residual"]))
    direction_summary = case_row["direction_residual_summary"]

    if label == "directional_candidate":
        counterpart_text = "the opposite direction remained within the normal band"
        return (
            f"On {ts_hour:%Y-%m-%d %H:%M}, {route} in {borough} showed a directional candidate on "
            f"{directions_text}. The lead movement was {case_row['peak_direction']} at {lead_delta} vehicles "
            f"versus forecast, while {counterpart_text}. DFAI was {dfai_text} with a robust z-score of "
            f"{dfai_z_text} against a directional threshold of {threshold_text}, which supports a one-sided flow imbalance."
        )

    if label == "weather_like_candidate":
        return (
            f"On {ts_hour:%Y-%m-%d %H:%M}, {route} in {borough} was tagged as a weather-like candidate because "
            f"both directions moved down together ({direction_summary}). DFAI stayed balanced at {dfai_text} "
            f"(robust z {dfai_z_text}), below the imbalance threshold of {threshold_text}, so the drop looked corridor-wide rather than directional."
        )

    if label == "demand_surge_candidate":
        return (
            f"On {ts_hour:%Y-%m-%d %H:%M}, {route} in {borough} was tagged as a demand-surge candidate because "
            f"both directions ran above forecast ({direction_summary}). DFAI was {dfai_text} with robust z "
            f"{dfai_z_text}, below the directional cutoff of {threshold_text}, which makes the surge look symmetric."
        )

    if label == "localized_high_volume_candidate":
        return (
            f"On {ts_hour:%Y-%m-%d %H:%M}, {route} in {borough} showed a localized high-volume candidate. "
            f"{case_row['peak_direction']} ran {lead_delta} vehicles above forecast while the opposite direction was observed but not flagged. "
            f"DFAI remained {case_row['dfai_regime']}, so this looks more local than corridor-wide."
        )

    if label == "localized_low_volume_candidate":
        return (
            f"On {ts_hour:%Y-%m-%d %H:%M}, {route} in {borough} showed a localized low-volume candidate. "
            f"{case_row['peak_direction']} ran {lead_delta} vehicles below forecast while the opposite direction stayed normal. "
            f"DFAI remained {case_row['dfai_regime']}, so the drop appears localized."
        )

    if label == "isolated_high_volume_candidate":
        return (
            f"On {ts_hour:%Y-%m-%d %H:%M}, {route} in {borough} showed an isolated high-volume candidate on "
            f"{case_row['peak_direction']} with {lead_delta} vehicles versus forecast. No opposite-direction context was available in the relaxed graph for this incident."
        )

    if label == "isolated_low_volume_candidate":
        return (
            f"On {ts_hour:%Y-%m-%d %H:%M}, {route} in {borough} showed an isolated low-volume candidate on "
            f"{case_row['peak_direction']} with {lead_delta} vehicles versus forecast. No opposite-direction context was available in the relaxed graph for this incident."
        )

    return (
        f"On {ts_hour:%Y-%m-%d %H:%M}, {route} in {borough} produced an attributed anomaly case. "
        f"The lead direction was {case_row['peak_direction']} with residual {lead_delta} vehicles and attribution label {label}."
    )


def attach_case_narratives(case_study_df: pd.DataFrame) -> pd.DataFrame:
    required = {
        "case_id",
        "ts_hour",
        "segment_id",
        "route_label",
        "primary_borough",
        "peak_direction",
        "peak_residual",
        "attribution_label",
    }
    missing = required.difference(case_study_df.columns)
    if missing:
        raise ValueError(f"case_study_df is missing required columns: {sorted(missing)}")

    frame = case_study_df.copy()
    frame["case_title"] = frame.apply(
        lambda row: (
            f"{pd.Timestamp(row['ts_hour']):%Y-%m-%d %H:%M} | "
            f"{_clean_text(row.get('primary_borough')) or 'Unknown'} | "
            f"segment {int(row['segment_id'])} | {row['attribution_label']}"
        ),
        axis=1,
    )
    frame["case_narrative"] = frame.apply(build_case_narrative, axis=1)
    return frame


def build_case_study_markdown(
    case_study_df: pd.DataFrame,
    *,
    report_title: str = "Relaxed STGCN Anomaly Case Studies",
    top_n_per_label: int = 5,
) -> str:
    required = {
        "case_title",
        "case_narrative",
        "attribution_label",
        "case_rank_score",
        "attribution_confidence",
    }
    missing = required.difference(case_study_df.columns)
    if missing:
        raise ValueError(f"case_study_df is missing required columns: {sorted(missing)}")

    lines = [f"# {report_title}", ""]
    lines.append("## Overview")
    lines.append("")
    lines.append(f"- Event-level anomaly cases: {len(case_study_df)}")
    label_counts = case_study_df["attribution_label"].value_counts().to_dict()
    for label, count in label_counts.items():
        lines.append(f"- {label}: {int(count)}")
    lines.append("")
    lines.append(
        "These narratives are attribution candidates based on directional pairing and DFAI evidence only. "
        "They are not exogenously confirmed by overlapping weather, taxi, or event data yet."
    )
    lines.append("")

    focus_labels = [
        ("directional_candidate", "Directional Candidates"),
        ("weather_like_candidate", "Weather-Like Candidates"),
        ("demand_surge_candidate", "Demand-Surge Candidates"),
    ]
    for label, heading in focus_labels:
        lines.append(f"## {heading}")
        lines.append("")
        subset = case_study_df[case_study_df["attribution_label"].eq(label)].copy()
        if subset.empty:
            lines.append("No cases were found for this label in the current relaxed-window run.")
            lines.append("")
            continue

        ranked = subset.sort_values(["case_rank_score", "ts_hour"], ascending=[False, True]).head(top_n_per_label)
        for index, row in enumerate(ranked.itertuples(index=False), start=1):
            lines.append(f"{index}. **{row.case_title}**")
            lines.append(f"   Confidence: `{row.attribution_confidence}`")
            lines.append(f"   Narrative: {row.case_narrative}")
        lines.append("")

    return "\n".join(lines).strip() + "\n"
