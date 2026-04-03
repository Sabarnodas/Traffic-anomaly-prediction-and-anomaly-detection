from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from traffic_anomaly.config import load_config
from traffic_anomaly.features.case_studies import (
    attach_case_narratives,
    build_case_study_markdown,
    build_case_study_table,
)


def _value_counts(frame: pd.DataFrame, column: str) -> dict[str, int]:
    counts = frame[column].value_counts(dropna=False)
    return {str(key): int(value) for key, value in counts.items()}


def _top_case_records(case_study_df: pd.DataFrame, label: str, top_n: int) -> list[dict[str, object]]:
    subset = case_study_df[case_study_df["attribution_label"].eq(label)].copy()
    if subset.empty:
        return []
    ranked = subset.sort_values(["case_rank_score", "ts_hour"], ascending=[False, True]).head(top_n)
    columns = [
        "case_id",
        "split",
        "ts_hour",
        "segment_id",
        "route_label",
        "primary_borough",
        "directions_involved_text",
        "attribution_label",
        "attribution_confidence",
        "case_rank_score",
        "case_narrative",
    ]
    records = ranked[columns].copy()
    records["ts_hour"] = records["ts_hour"].astype(str)
    return records.to_dict("records")


def build_stgcn_relaxed_case_studies(
    config_path: str | Path,
    *,
    top_n_per_label: int = 5,
) -> dict:
    config = load_config(config_path)
    processed_dir = config.outputs.processed_dir
    reports_dir = config.outputs.manifest_path.parent
    reports_dir.mkdir(parents=True, exist_ok=True)

    anomaly_attribution = pd.read_parquet(processed_dir / "stgcn_relaxed_anomaly_attribution.parquet")
    segment_registry = pd.read_parquet(processed_dir / "segment_registry.parquet")

    case_studies = build_case_study_table(anomaly_attribution, segment_registry)
    case_studies = attach_case_narratives(case_studies)

    case_study_table_out = processed_dir / "stgcn_relaxed_case_studies.parquet"
    case_studies.to_parquet(case_study_table_out, index=False)

    markdown = build_case_study_markdown(case_studies, top_n_per_label=top_n_per_label)
    markdown_out = reports_dir / "stgcn_relaxed_case_studies.md"
    markdown_out.write_text(markdown, encoding="utf-8")

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "top_n_per_label": int(top_n_per_label),
        "outputs": {
            "case_study_table": str(case_study_table_out),
            "markdown_report": str(markdown_out),
        },
        "summary": {
            "case_count": int(len(case_studies)),
            "by_split": _value_counts(case_studies, "split"),
            "by_attribution_label": _value_counts(case_studies, "attribution_label"),
            "by_attribution_family": _value_counts(case_studies, "attribution_family"),
            "by_attribution_confidence": _value_counts(case_studies, "attribution_confidence"),
            "top_directional_cases": _top_case_records(case_studies, "directional_candidate", top_n_per_label),
            "top_weather_like_cases": _top_case_records(case_studies, "weather_like_candidate", top_n_per_label),
            "top_demand_surge_cases": _top_case_records(case_studies, "demand_surge_candidate", top_n_per_label),
        },
    }

    summary_out = reports_dir / "stgcn_relaxed_case_studies.json"
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build human-readable case studies from relaxed STGCN anomaly attribution outputs."
    )
    parser.add_argument("--config", default="configs/datasets.yaml", help="Path to the YAML configuration file.")
    parser.add_argument(
        "--top-n-per-label",
        type=int,
        default=5,
        help="Number of top case studies to surface for each focus attribution label.",
    )
    args = parser.parse_args()

    summary = build_stgcn_relaxed_case_studies(
        args.config,
        top_n_per_label=args.top_n_per_label,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
