from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from traffic_anomaly.config import load_config
from traffic_anomaly.features.gold_labels import build_gold_label_scaffold, summarize_gold_label_scaffold


def build_stgcn_relaxed_gold_label_scaffold(
    config_path: str | Path,
) -> dict[str, object]:
    config = load_config(config_path)
    processed_dir = config.outputs.processed_dir
    reports_dir = config.outputs.manifest_path.parent
    manual_review_dir = processed_dir.parent / "manual_review"
    reports_dir.mkdir(parents=True, exist_ok=True)
    manual_review_dir.mkdir(parents=True, exist_ok=True)

    case_studies_path = processed_dir / "stgcn_relaxed_case_studies.parquet"
    if not case_studies_path.exists():
        raise FileNotFoundError(
            "Missing stgcn_relaxed_case_studies.parquet. Run the case-study pipeline before building the gold-label scaffold."
        )

    case_studies = pd.read_parquet(case_studies_path)
    scaffold = build_gold_label_scaffold(case_studies)

    csv_out = manual_review_dir / "stgcn_relaxed_gold_labels_scaffold.csv"
    xlsx_out = manual_review_dir / "stgcn_relaxed_gold_labels_scaffold.xlsx"
    scaffold.to_csv(csv_out, index=False)
    scaffold.to_excel(xlsx_out, index=False)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "outputs": {
            "csv_scaffold": str(csv_out),
            "xlsx_scaffold": str(xlsx_out),
        },
        "summary": summarize_gold_label_scaffold(scaffold),
    }

    summary_out = reports_dir / "stgcn_relaxed_gold_label_scaffold_summary.json"
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the manual gold-label anomaly scaffold for the relaxed STGCN benchmark."
    )
    parser.add_argument("--config", default="configs/datasets.yaml", help="Path to the YAML configuration file.")
    args = parser.parse_args()

    summary = build_stgcn_relaxed_gold_label_scaffold(args.config)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
