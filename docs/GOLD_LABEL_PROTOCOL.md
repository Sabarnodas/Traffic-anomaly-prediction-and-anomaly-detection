# Gold Label Protocol

## Purpose

This document defines the manual review protocol for the frozen relaxed-graph benchmark.

The goal is to convert model-generated case studies into a **case-level gold label set**
that can support anomaly validation, attribution evaluation, and paper-quality error analysis.

## Review Unit

The review unit is the **event-level case study**, not the raw anomaly row.

Each review row corresponds to one case in:

- `data/processed/stgcn_relaxed_case_studies.parquet`
- `data/manual_review/stgcn_relaxed_gold_labels_scaffold.csv`

This means paired directional anomalies that belong to the same incident are reviewed once.

## Required Review Fields

Each reviewer should fill in the following fields:

- `review_status`
  Allowed values: `pending`, `reviewed`, `needs_second_pass`
- `reviewer_id`
  Short reviewer name or initials
- `review_date`
  Date of review in `YYYY-MM-DD`
- `true_anomaly`
  Allowed values: `yes`, `no`, `unclear`
- `likely_type`
  Allowed values:
  - `directional`
  - `localized_high`
  - `localized_low`
  - `isolated_high`
  - `isolated_low`
  - `symmetric_drop`
  - `symmetric_surge`
  - `unknown`
- `reviewer_confidence`
  Allowed values: `high`, `medium`, `low`
- `candidate_label_match`
  Allowed values: `yes`, `partial`, `no`
- `review_notes`
  Free text justification

## Review Heuristics

- Mark `true_anomaly = yes` when the residual magnitude and case narrative reflect a meaningful traffic deviation.
- Mark `true_anomaly = no` when the case appears to be model noise, poor baseline fit, or implausible traffic behavior.
- Mark `true_anomaly = unclear` when the evidence is not strong enough to make a reliable decision.

- Use `directional` when one direction looks abnormal and the opposite direction is normal or much weaker.
- Use `symmetric_drop` when both directions drop together.
- Use `symmetric_surge` when both directions rise together.
- Use `localized_high` and `localized_low` when the opposite direction is observed and normal.
- Use `isolated_high` and `isolated_low` when no opposite-direction context exists in the current benchmark.

## Review Order

The scaffold prioritizes cases in this order:

1. high-confidence candidate labels (`directional`, `weather-like`, `demand-surge`)
2. highest-rank localized and isolated cases
3. remaining lower-priority cases

Because the current benchmark contains only `96` event-level cases, the cleanest research setup is to review **all of them**.

## Research Use

This gold label set supports:

- anomaly precision analysis
- attribution agreement analysis
- per-type error analysis
- case-study selection for the paper

## Scope Guardrail

These labels are designed for the **traffic-only directional graph anomaly paper**.
They should not be treated as multi-modal or causally confirmed ground truth.
