from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from traffic_anomaly.config import load_config
from traffic_anomaly.features.dashboard import build_dashboard_payload, render_case_dashboard_html


def build_stgcn_relaxed_dashboard(
    config_path: str | Path,
) -> dict[str, object]:
    config = load_config(config_path)
    processed_dir = config.outputs.processed_dir
    reports_dir = config.outputs.manifest_path.parent
    reports_dir.mkdir(parents=True, exist_ok=True)

    case_studies_path = processed_dir / "stgcn_relaxed_case_studies.parquet"
    if not case_studies_path.exists():
        raise FileNotFoundError(
            "Missing stgcn_relaxed_case_studies.parquet. Run the case-study pipeline first."
        )

    case_studies = pd.read_parquet(case_studies_path)
    payload = build_dashboard_payload(case_studies)
    html_report = render_case_dashboard_html(payload)

    payload_out = processed_dir / "stgcn_relaxed_dashboard_payload.json"
    dashboard_out = reports_dir / "stgcn_relaxed_case_dashboard.html"
    summary_out = reports_dir / "stgcn_relaxed_dashboard_summary.json"

    payload_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    dashboard_out.write_text(html_report, encoding="utf-8")

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "outputs": {
            "payload_json": str(payload_out),
            "html_dashboard": str(dashboard_out),
        },
        "summary": payload["summary"],
    }
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a self-contained analyst dashboard from relaxed STGCN case studies."
    )
    parser.add_argument("--config", default="configs/datasets.yaml", help="Path to the YAML configuration file.")
    args = parser.parse_args()

    summary = build_stgcn_relaxed_dashboard(args.config)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
