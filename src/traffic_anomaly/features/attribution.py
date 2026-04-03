from __future__ import annotations

import numpy as np
import pandas as pd

from traffic_anomaly.features.graph import OPPOSITE_DIRECTIONS, normalize_direction_label


MAD_SCALE = 1.4826


def _robust_mad(values: pd.Series) -> float:
    clean = pd.to_numeric(values, errors="coerce").dropna()
    if clean.empty:
        return np.nan
    median = clean.median()
    mad = (clean - median).abs().median()
    return float(mad)


def build_directional_pair_lookup(nodes_df: pd.DataFrame) -> pd.DataFrame:
    required = {"segment_id", "direction", "window_node_index", "node_key"}
    missing = required.difference(nodes_df.columns)
    if missing:
        raise ValueError(f"nodes_df is missing required columns: {sorted(missing)}")

    nodes = nodes_df.copy()
    nodes["normalized_direction"] = nodes["direction"].map(normalize_direction_label)
    nodes["opposite_direction"] = nodes["normalized_direction"].map(OPPOSITE_DIRECTIONS)

    lookup = nodes[
        ["segment_id", "direction", "normalized_direction", "opposite_direction"]
    ].drop_duplicates()
    counterparts = nodes[
        ["segment_id", "normalized_direction", "window_node_index", "node_key", "direction"]
    ].rename(
        columns={
            "normalized_direction": "opposite_direction",
            "window_node_index": "counterpart_window_node_index",
            "node_key": "counterpart_node_key",
            "direction": "counterpart_direction",
        }
    )
    paired = lookup.merge(counterparts, on=["segment_id", "opposite_direction"], how="left")
    paired["segment_has_opposite_direction"] = paired["counterpart_window_node_index"].notna()
    return paired


def add_directional_pair_context(
    scored_df: pd.DataFrame,
    nodes_df: pd.DataFrame,
) -> pd.DataFrame:
    required = {
        "segment_id",
        "ts_hour",
        "direction",
        "window_node_index",
        "node_key",
        "predicted_volume",
        "actual_volume",
        "target_observed",
        "residual",
        "abs_residual",
        "residual_robust_zscore",
        "is_anomaly",
        "anomaly_direction",
        "anomaly_severity",
    }
    missing = required.difference(scored_df.columns)
    if missing:
        raise ValueError(f"scored_df is missing required columns: {sorted(missing)}")

    base = scored_df.copy()
    base["normalized_direction"] = base["direction"].map(normalize_direction_label)
    base["opposite_direction"] = base["normalized_direction"].map(OPPOSITE_DIRECTIONS)

    pair_lookup = build_directional_pair_lookup(nodes_df)
    contextualized = base.merge(
        pair_lookup,
        on=["segment_id", "direction", "normalized_direction", "opposite_direction"],
        how="left",
    )

    counterpart_lookup = base[
        [
            "segment_id",
            "ts_hour",
            "normalized_direction",
            "window_node_index",
            "node_key",
            "predicted_volume",
            "actual_volume",
            "target_observed",
            "residual",
            "abs_residual",
            "residual_robust_zscore",
            "is_anomaly",
            "anomaly_direction",
            "anomaly_severity",
        ]
    ].rename(
        columns={
            "normalized_direction": "counterpart_direction_norm",
            "window_node_index": "counterpart_observed_window_node_index",
            "node_key": "counterpart_observed_node_key",
            "predicted_volume": "counterpart_predicted_volume",
            "actual_volume": "counterpart_actual_volume",
            "target_observed": "counterpart_target_observed",
            "residual": "counterpart_residual",
            "abs_residual": "counterpart_abs_residual",
            "residual_robust_zscore": "counterpart_residual_robust_zscore",
            "is_anomaly": "counterpart_is_anomaly",
            "anomaly_direction": "counterpart_anomaly_direction",
            "anomaly_severity": "counterpart_anomaly_severity",
        }
    )
    contextualized = contextualized.merge(
        counterpart_lookup,
        left_on=["segment_id", "ts_hour", "opposite_direction"],
        right_on=["segment_id", "ts_hour", "counterpart_direction_norm"],
        how="left",
    )

    contextualized["segment_has_opposite_direction"] = contextualized["segment_has_opposite_direction"].eq(True)
    contextualized["counterpart_observed"] = contextualized["counterpart_target_observed"].eq(1)
    contextualized["counterpart_is_anomaly"] = contextualized["counterpart_is_anomaly"].eq(True)

    contextualized["pairing_status"] = np.select(
        [
            ~contextualized["segment_has_opposite_direction"],
            contextualized["segment_has_opposite_direction"] & ~contextualized["counterpart_observed"],
            contextualized["counterpart_is_anomaly"],
            contextualized["counterpart_observed"],
        ],
        [
            "segment_unpaired",
            "pair_unobserved_at_hour",
            "counterpart_anomalous",
            "counterpart_normal",
        ],
        default="segment_unpaired",
    )

    contextualized["pair_pattern"] = np.select(
        [
            ~contextualized["is_anomaly"],
            ~contextualized["segment_has_opposite_direction"],
            contextualized["segment_has_opposite_direction"] & ~contextualized["counterpart_observed"],
            contextualized["counterpart_is_anomaly"]
            & contextualized["anomaly_direction"].eq("high_volume")
            & contextualized["counterpart_anomaly_direction"].eq("high_volume"),
            contextualized["counterpart_is_anomaly"]
            & contextualized["anomaly_direction"].eq("low_volume")
            & contextualized["counterpart_anomaly_direction"].eq("low_volume"),
            contextualized["counterpart_is_anomaly"]
            & contextualized["anomaly_direction"].ne(contextualized["counterpart_anomaly_direction"]),
            contextualized["counterpart_observed"],
        ],
        [
            "normal",
            "no_segment_pair",
            "pair_unobserved_at_hour",
            "paired_same_sign_high",
            "paired_same_sign_low",
            "paired_opposing_sign",
            "one_sided_with_normal_counterpart",
        ],
        default="no_segment_pair",
    )
    return contextualized


def build_dfai_profile(
    train_dfai_df: pd.DataFrame,
    *,
    min_segment_hour_samples: int = 4,
    min_segment_samples: int = 24,
) -> dict[str, pd.DataFrame | dict[str, float]]:
    required = {"segment_id", "hour", "dfai"}
    missing = required.difference(train_dfai_df.columns)
    if missing:
        raise ValueError(f"train_dfai_df is missing required columns: {sorted(missing)}")

    train = train_dfai_df.copy()
    if "has_bidirectional_pair" in train.columns:
        train = train[train["has_bidirectional_pair"].eq(True)].copy()
    train = train.dropna(subset=["dfai"])

    if train.empty:
        return {
            "segment_overall": pd.DataFrame(
                columns=[
                    "segment_id",
                    "segment_dfai_n",
                    "segment_dfai_median",
                    "segment_dfai_std",
                    "segment_dfai_mad",
                    "segment_profile_ready",
                ]
            ),
            "segment_hour": pd.DataFrame(
                columns=[
                    "segment_id",
                    "hour",
                    "segment_hour_dfai_n",
                    "segment_hour_dfai_median",
                    "segment_hour_dfai_std",
                    "segment_hour_dfai_mad",
                    "segment_hour_profile_ready",
                ]
            ),
            "global": {
                "global_dfai_n": 0,
                "global_dfai_median": np.nan,
                "global_dfai_mad": np.nan,
            },
        }

    segment_overall = (
        train.groupby("segment_id")["dfai"]
        .agg(segment_dfai_n="size", segment_dfai_median="median", segment_dfai_std="std")
        .reset_index()
    )
    segment_overall["segment_dfai_mad"] = train.groupby("segment_id")["dfai"].apply(_robust_mad).values
    segment_overall["segment_profile_ready"] = segment_overall["segment_dfai_n"] >= min_segment_samples

    segment_hour = (
        train.groupby(["segment_id", "hour"])["dfai"]
        .agg(
            segment_hour_dfai_n="size",
            segment_hour_dfai_median="median",
            segment_hour_dfai_std="std",
        )
        .reset_index()
    )
    segment_hour["segment_hour_dfai_mad"] = (
        train.groupby(["segment_id", "hour"])["dfai"].apply(_robust_mad).values
    )
    segment_hour["segment_hour_profile_ready"] = (
        segment_hour["segment_hour_dfai_n"] >= min_segment_hour_samples
    )

    global_profile = {
        "global_dfai_n": int(len(train)),
        "global_dfai_median": float(train["dfai"].median()),
        "global_dfai_mad": float(_robust_mad(train["dfai"])),
    }
    return {
        "segment_overall": segment_overall,
        "segment_hour": segment_hour,
        "global": global_profile,
    }


def flatten_dfai_profile(profile: dict[str, pd.DataFrame | dict[str, float]]) -> pd.DataFrame:
    segment_overall = profile["segment_overall"].copy()
    segment_overall["profile_level"] = "segment_overall"

    segment_hour = profile["segment_hour"].copy()
    segment_hour["profile_level"] = "segment_hour"

    global_profile = pd.DataFrame([profile["global"]])
    global_profile["profile_level"] = "global"
    return pd.concat([segment_overall, segment_hour, global_profile], ignore_index=True, sort=False)


def score_dfai_context(
    rows_df: pd.DataFrame,
    profile: dict[str, pd.DataFrame | dict[str, float]],
) -> pd.DataFrame:
    required = {"segment_id", "hour", "dfai"}
    missing = required.difference(rows_df.columns)
    if missing:
        raise ValueError(f"rows_df is missing required columns: {sorted(missing)}")

    scored = rows_df.copy()
    scored = scored.merge(profile["segment_overall"], on="segment_id", how="left")
    scored = scored.merge(profile["segment_hour"], on=["segment_id", "hour"], how="left")

    global_profile = profile["global"]
    dfai_available = scored["dfai"].notna() & scored["has_bidirectional_pair"].eq(True)
    segment_hour_ready = dfai_available & scored["segment_hour_profile_ready"].eq(True)
    segment_ready = dfai_available & scored["segment_profile_ready"].eq(True)

    scored["dfai_available"] = dfai_available
    scored["dfai_profile_level"] = np.select(
        [
            ~dfai_available,
            segment_hour_ready,
            segment_ready,
        ],
        [
            "unavailable",
            "segment_hour",
            "segment_overall",
        ],
        default="global",
    )

    scored["expected_dfai"] = np.select(
        [
            scored["dfai_profile_level"].eq("segment_hour"),
            scored["dfai_profile_level"].eq("segment_overall"),
            scored["dfai_profile_level"].eq("global"),
        ],
        [
            scored["segment_hour_dfai_median"],
            scored["segment_dfai_median"],
            global_profile["global_dfai_median"],
        ],
        default=np.nan,
    )
    scored["dfai_mad"] = np.select(
        [
            scored["dfai_profile_level"].eq("segment_hour"),
            scored["dfai_profile_level"].eq("segment_overall"),
            scored["dfai_profile_level"].eq("global"),
        ],
        [
            scored["segment_hour_dfai_mad"],
            scored["segment_dfai_mad"],
            global_profile["global_dfai_mad"],
        ],
        default=np.nan,
    )
    scored["dfai_scale"] = scored["dfai_mad"].fillna(0.0) * MAD_SCALE
    scored["centered_dfai"] = scored["dfai"] - scored["expected_dfai"]
    scored["dfai_robust_zscore"] = np.where(
        scored["dfai_available"] & (scored["dfai_scale"] > 0),
        scored["centered_dfai"] / scored["dfai_scale"],
        np.nan,
    )
    return scored


def classify_anomaly_attribution(
    scored_df: pd.DataFrame,
    *,
    dfai_imbalance_threshold: float,
) -> pd.DataFrame:
    required = {
        "is_anomaly",
        "anomaly_direction",
        "pair_pattern",
        "dfai_available",
        "dfai_robust_zscore",
    }
    missing = required.difference(scored_df.columns)
    if missing:
        raise ValueError(f"scored_df is missing required columns: {sorted(missing)}")

    attributed = scored_df.copy()
    attributed["dfai_imbalance_threshold"] = float(dfai_imbalance_threshold)

    attributed["dfai_regime"] = np.select(
        [
            ~attributed["is_anomaly"],
            ~attributed["dfai_available"],
            attributed["dfai_robust_zscore"].abs() >= dfai_imbalance_threshold,
        ],
        [
            "normal",
            "unknown",
            "directionally_skewed",
        ],
        default="balanced",
    )

    attributed["attribution_label"] = np.select(
        [
            ~attributed["is_anomaly"],
            attributed["pair_pattern"].eq("paired_same_sign_high")
            & attributed["dfai_regime"].ne("directionally_skewed"),
            attributed["pair_pattern"].eq("paired_same_sign_low")
            & attributed["dfai_regime"].ne("directionally_skewed"),
            attributed["pair_pattern"].eq("paired_opposing_sign"),
            attributed["pair_pattern"].eq("one_sided_with_normal_counterpart")
            & attributed["dfai_regime"].eq("directionally_skewed"),
            attributed["pair_pattern"].isin(["paired_same_sign_high", "paired_same_sign_low"])
            & attributed["dfai_regime"].eq("directionally_skewed"),
            attributed["pair_pattern"].eq("one_sided_with_normal_counterpart")
            & attributed["anomaly_direction"].eq("high_volume"),
            attributed["pair_pattern"].eq("one_sided_with_normal_counterpart")
            & attributed["anomaly_direction"].eq("low_volume"),
            attributed["pair_pattern"].isin(["no_segment_pair", "pair_unobserved_at_hour"])
            & attributed["anomaly_direction"].eq("high_volume"),
            attributed["pair_pattern"].isin(["no_segment_pair", "pair_unobserved_at_hour"])
            & attributed["anomaly_direction"].eq("low_volume"),
        ],
        [
            "normal",
            "demand_surge_candidate",
            "weather_like_candidate",
            "directional_candidate",
            "directional_candidate",
            "directional_candidate",
            "localized_high_volume_candidate",
            "localized_low_volume_candidate",
            "isolated_high_volume_candidate",
            "isolated_low_volume_candidate",
        ],
        default="unattributed_candidate",
    )

    family_map = {
        "normal": "normal",
        "demand_surge_candidate": "demand_surge",
        "weather_like_candidate": "weather_like",
        "directional_candidate": "directional",
        "localized_high_volume_candidate": "localized_volume",
        "localized_low_volume_candidate": "localized_volume",
        "isolated_high_volume_candidate": "isolated_volume",
        "isolated_low_volume_candidate": "isolated_volume",
        "unattributed_candidate": "unattributed",
    }
    attributed["attribution_family"] = attributed["attribution_label"].map(family_map).fillna("unattributed")
    attributed["cdas_label"] = attributed["attribution_label"]

    attributed["attribution_confidence"] = np.select(
        [
            ~attributed["is_anomaly"],
            attributed["pair_pattern"].isin(
                ["paired_same_sign_high", "paired_same_sign_low", "paired_opposing_sign"]
            ),
            attributed["attribution_label"].eq("directional_candidate"),
            attributed["attribution_label"].str.startswith("localized_"),
        ],
        [
            "normal",
            "high",
            "moderate",
            "low",
        ],
        default="low",
    )

    attributed["attribution_basis"] = np.select(
        [
            ~attributed["is_anomaly"],
            attributed["attribution_label"].eq("demand_surge_candidate"),
            attributed["attribution_label"].eq("weather_like_candidate"),
            attributed["attribution_label"].eq("directional_candidate")
            & attributed["pair_pattern"].eq("paired_opposing_sign"),
            attributed["attribution_label"].eq("directional_candidate")
            & attributed["dfai_regime"].eq("directionally_skewed"),
            attributed["attribution_label"].str.startswith("localized_"),
            attributed["attribution_label"].str.startswith("isolated_"),
        ],
        [
            "not_an_anomaly",
            "paired_same_sign_high_with_balanced_dfai",
            "paired_same_sign_low_with_balanced_dfai",
            "paired_opposing_anomaly_directions",
            "one_sided_or_skewed_dfai_pattern",
            "counterpart_observed_without_matching_anomaly",
            "no_opposite_direction_context",
        ],
        default="insufficient_directional_evidence",
    )
    attributed["exogenous_confirmation_available"] = False
    return attributed
