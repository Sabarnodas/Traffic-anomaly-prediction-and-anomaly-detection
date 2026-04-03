# Traffic Anomaly Prediction and Anomaly Detection

This repository starts Milestone 1 of the project:

- ingest the currently available raw data sources
- compute the first research-aligned feature tables
- build a processed feature store that later models can consume
- keep explicit placeholders for the missing traffic, events, and road-graph data

## Current data status

Available now:

- weather observations for January 2025
- NYC yellow taxi trips for January 2025
- taxi zone lookup metadata
- historical NYC traffic volume counts
- NYC LION road-network geodatabase

Still missing for full event-aware modeling:

- a non-empty permitted-events historical dataset
- a segment-to-zone or geometry bridge for finer taxi-to-road joins

## Repository layout

- `configs/` dataset and output configuration
- `docs/PAPER_SCOPE.md` frozen paper scope for the clean publishable version
- `docs/GOLD_LABEL_PROTOCOL.md` manual annotation protocol for the gold-label set
- `data/raw/` canonically named local copies of the raw inputs
- `data/manual_review/` reviewer-facing gold-label scaffolds
- `src/traffic_anomaly/` source package
- `scripts/build_feature_store.py` entrypoint
- `tests/` unit tests using the standard library `unittest`

## Canonical raw dataset names

- `data/raw/weather/noaa_laguardia_weather_daily_2025_01.csv`
- `data/raw/taxi/nyc_yellow_taxi_tripdata_2025_01.parquet`
- `data/raw/taxi/nyc_taxi_zone_lookup.csv`
- `data/raw/traffic/nyc_traffic_volume_counts_historical.csv`
- `data/raw/road_network/nyc_lion_26a/lion/lion.gdb`
- `data/raw/events/nyc_permitted_events_historical_empty_placeholder.csv`

## Implemented in this pass

- weather feature engineering with Snow Residue Decay Function (SRDF)
- zone-based taxi feature engineering with lookup enrichment for borough and zone names
- traffic count normalization from wide hourly columns into canonical hourly records
- DFAI computation from directional traffic counts
- LION segment reference extraction and traffic-to-LION segment registry generation
- manifest output that records generated files, summaries, and blocking inputs
- baseline traffic anomaly artifacts with:
  - temporal coverage audit
  - modeling table
  - hierarchical seasonal baseline profile
  - robust anomaly scores
- a frozen benchmark split for the relaxed graph regime
- graph artifacts for STGCN/DCRNN-style modeling
- a first STGCN baseline training pipeline on the best complete traffic campaign
- a DCRNN baseline on the same campaign plus a direct model comparison report
- a relaxed missing-data-capable graph pipeline with richer adjacency and masked STGCN training
- residual anomaly scoring from the relaxed STGCN forecaster
- directional pairing plus DFAI/CDAS-style candidate attribution labels for flagged segment-hours
- event-level case studies and Markdown narratives for the strongest directional, weather-like, and demand-surge candidates
- a self-contained analyst-facing HTML dashboard for browsing case studies by borough, label, split, confidence, and severity
- a manual gold-label scaffold for reviewing all relaxed-benchmark case studies
- a unified baseline comparison report that combines anomaly and forecasting references
- a strict ablation suite covering regime, edge enrichment, and attribution-layer variants
- a final paper-artifact builder that exports publication-ready tables, figures, and a reproducibility script

## Run

```powershell
python scripts/build_feature_store.py --config configs/datasets.yaml
python scripts/build_baseline_artifacts.py --config configs/datasets.yaml
python scripts/build_graph_artifacts.py --config configs/datasets.yaml
python scripts/build_relaxed_benchmark_split.py --config configs/datasets.yaml
python scripts/train_stgcn_baseline.py --config configs/datasets.yaml
python scripts/train_dcrnn_baseline.py --config configs/datasets.yaml
python scripts/compare_graph_models.py
python scripts/build_relaxed_graph_artifacts.py --config configs/datasets.yaml --min-days 14 --min-presence-ratio 0.5
python scripts/train_stgcn_relaxed_baseline.py --config configs/datasets.yaml
python scripts/train_tabular_relaxed_baseline.py --config configs/datasets.yaml
python scripts/compare_stgcn_regimes.py
python scripts/build_stgcn_relaxed_anomalies.py --config configs/datasets.yaml
python scripts/build_stgcn_relaxed_attribution.py --config configs/datasets.yaml
python scripts/build_stgcn_relaxed_case_studies.py --config configs/datasets.yaml
python scripts/build_stgcn_relaxed_dashboard.py --config configs/datasets.yaml
python scripts/build_stgcn_relaxed_gold_label_scaffold.py --config configs/datasets.yaml
python scripts/build_unified_baseline_comparison.py --config configs/datasets.yaml
python scripts/build_strict_ablation_suite.py --config configs/datasets.yaml
python scripts/build_final_paper_artifacts.py --config configs/datasets.yaml
```

Outputs are written to `data/processed/` by default.

For a single end-to-end rebuild of the paper outputs on Windows, run:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/rebuild_final_paper_artifacts.ps1
```
