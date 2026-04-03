# Paper Scope

## Frozen Research Direction

This project is intentionally scoped as a **traffic-only directional graph anomaly detection paper** built from NYC traffic volume counts and road-network topology.

The paper's core claim is:

> Directional flow asymmetry plus graph-based residual forecasting improves traffic anomaly detection and anomaly interpretation on NYC road segments.

## Working Paper Title

**Directional Graph-Based Traffic Anomaly Detection with Residual Forecasting and Flow Asymmetry in NYC**

## In Scope

- historical NYC traffic volume counts
- directional traffic modeling (`NB`, `SB`, `EB`, `WB`)
- road-graph construction from NYC LION
- graph forecasting baselines:
  - STGCN
  - DCRNN
- relaxed missing-data graph regime
- residual-based anomaly detection
- directional attribution using DFAI and paired-direction logic
- case-study generation
- analyst-facing dashboard for anomaly review

## Official Research Questions

1. Can graph-based forecasting outperform non-graph and naive traffic baselines for hourly NYC segment traffic prediction?
2. Can forecast residuals produce reliable traffic anomaly candidates at segment-hour resolution?
3. Does directional flow asymmetry improve anomaly interpretation beyond plain residual magnitude?
4. Does a relaxed missing-data graph regime provide stronger anomaly modeling value than a strict complete-window regime?

## Required Datasets For This Paper

- NYC Traffic Volume Counts historical data
- NYC LION road-network reference

These are sufficient for the paper scope above.

## Explicitly Out of Scope

The following are **not part of the clean publishable version** unless the scope is explicitly reopened:

- multi-modal ME-STGNN claims
- weather-aware forecasting claims
- taxi-aware forecasting claims
- event-aware forecasting claims
- ECPS as a core modeled feature
- SRDF as a core modeled feature
- TDSD as a core modeled feature
- PCMCI or causal discovery modules
- conformal prediction as a paper requirement
- contrastive learning, mixture-of-experts, or additional deep architectures
- adding new external datasets unless needed to replace the entire paper scope

## Framing Rules

- Present weather-like, demand-surge-like, and directional labels as **candidate attributions**, not confirmed causes.
- Do not claim true multi-modal fusion.
- Do not claim event validation unless a real overlapping events dataset is added and the scope is updated.
- Keep the contribution centered on directional graph anomaly detection and interpretation.

## Minimum Publishable Deliverables

- one frozen benchmark split
- one baseline comparison table
- one ablation table
- one manually reviewed anomaly label set
- one case-study table
- one reproducible end-to-end results pipeline

## Scope Change Policy

Any new feature, dataset, or model should be rejected unless it clearly strengthens one of the in-scope research questions above.

If future work requires weather, taxi, or event overlap, that should be treated as a **new paper scope**, not a small extension of this one.
