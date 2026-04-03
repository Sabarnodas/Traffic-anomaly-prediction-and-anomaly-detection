from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd


OPPOSITE_DIRECTIONS = {
    "NB": "SB",
    "SB": "NB",
    "EB": "WB",
    "WB": "EB",
}


def normalize_direction_label(value: str | None) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip().upper()
    for token in ("NB", "SB", "EB", "WB"):
        if text.startswith(token):
            return token
    return text or None


def normalize_street_label(value: str | None) -> str:
    if value is None or pd.isna(value):
        return ""
    return " ".join(str(value).strip().upper().split())


def build_graph_node_catalog(
    traffic_hourly_df: pd.DataFrame,
    segment_registry_df: pd.DataFrame,
) -> pd.DataFrame:
    nodes = traffic_hourly_df[["segment_id", "direction"]].drop_duplicates().copy()
    nodes["normalized_direction"] = nodes["direction"].map(normalize_direction_label)
    nodes["node_key"] = (
        nodes["segment_id"].astype(str) + "__" + nodes["normalized_direction"].fillna(nodes["direction"])
    )
    registry_columns = [
        "segment_id",
        "roadway_name",
        "from_street",
        "to_street",
        "lion_match",
        "node_id_from",
        "node_id_to",
        "left_borough_name",
        "right_borough_name",
        "number_travel_lanes",
        "number_total_lanes",
        "posted_speed",
        "shape_length",
    ]
    nodes = nodes.merge(segment_registry_df[registry_columns], on="segment_id", how="left")
    nodes["primary_borough"] = nodes["left_borough_name"].fillna(nodes["right_borough_name"])
    nodes = nodes.sort_values(["segment_id", "normalized_direction", "direction"]).reset_index(drop=True)
    nodes["node_index"] = nodes.index.astype(int)
    return nodes


def _make_undirected_edge_rows(src: int, dst: int, weight: float, edge_type: str) -> list[dict[str, Any]]:
    return [
        {"src_node_index": src, "dst_node_index": dst, "weight": float(weight), "edge_type": edge_type},
        {"src_node_index": dst, "dst_node_index": src, "weight": float(weight), "edge_type": edge_type},
    ]


def build_graph_edges(node_catalog_df: pd.DataFrame) -> pd.DataFrame:
    edge_rows: list[dict[str, Any]] = []

    for node_index in node_catalog_df["node_index"]:
        edge_rows.append(
            {
                "src_node_index": int(node_index),
                "dst_node_index": int(node_index),
                "weight": 1.0,
                "edge_type": "self_loop",
            }
        )

    for _, group in node_catalog_df.groupby("segment_id"):
        if len(group) < 2:
            continue
        opposite_pairs = set()
        for _, row in group.iterrows():
            opposite = OPPOSITE_DIRECTIONS.get(row["normalized_direction"])
            if opposite is None:
                continue
            matches = group[group["normalized_direction"] == opposite]
            for _, match in matches.iterrows():
                pair = tuple(sorted((int(row["node_index"]), int(match["node_index"]))))
                opposite_pairs.add(pair)
        if opposite_pairs:
            for src, dst in sorted(opposite_pairs):
                edge_rows.extend(_make_undirected_edge_rows(src, dst, 0.6, "same_segment_opposite_direction"))
        else:
            for left, right in combinations(group["node_index"].tolist(), 2):
                edge_rows.extend(
                    _make_undirected_edge_rows(int(left), int(right), 0.35, "same_segment_multi_direction")
                )

    matched = node_catalog_df[node_catalog_df["lion_match"].fillna(False)].copy()
    endpoint_membership: dict[str, set[int]] = {}
    segment_lookup = matched.set_index("node_index")["segment_id"].to_dict()
    for _, row in matched.iterrows():
        endpoints = {row.get("node_id_from"), row.get("node_id_to")}
        for endpoint in endpoints:
            if pd.isna(endpoint):
                continue
            endpoint_membership.setdefault(str(endpoint), set()).add(int(row["node_index"]))

    pair_shared_counts: dict[tuple[int, int], int] = {}
    for members in endpoint_membership.values():
        if len(members) < 2:
            continue
        for src, dst in combinations(sorted(members), 2):
            if int(segment_lookup[src]) == int(segment_lookup[dst]):
                continue
            pair_shared_counts[(src, dst)] = pair_shared_counts.get((src, dst), 0) + 1

    for (src, dst), shared_count in sorted(pair_shared_counts.items()):
        weight = 1.0 if shared_count == 1 else 1.2
        edge_rows.extend(_make_undirected_edge_rows(src, dst, weight, "shared_endpoint"))

    edges = pd.DataFrame(edge_rows)
    if edges.empty:
        return edges

    edge_type_priority = {
        "self_loop": 0,
        "same_segment_opposite_direction": 1,
        "same_segment_multi_direction": 2,
        "shared_endpoint": 3,
    }
    edges["edge_type_priority"] = edges["edge_type"].map(edge_type_priority).fillna(99)
    edges = (
        edges.sort_values(
            ["src_node_index", "dst_node_index", "weight", "edge_type_priority"],
            ascending=[True, True, False, True],
        )
        .drop_duplicates(subset=["src_node_index", "dst_node_index"], keep="first")
        .drop(columns=["edge_type_priority"])
        .reset_index(drop=True)
    )
    return edges


@dataclass(frozen=True)
class GraphWindow:
    start_date: str
    end_date: str
    days: int
    complete_node_count: int
    score: int
    avg_presence_ratio: float = 1.0


def select_best_complete_window(
    traffic_hourly_df: pd.DataFrame,
    *,
    min_days: int = 7,
) -> GraphWindow:
    traffic = traffic_hourly_df.copy()
    traffic["date"] = pd.to_datetime(traffic["ts_hour"]).dt.normalize()
    daily = traffic.groupby("date").size().reset_index(name="rows").sort_values("date").reset_index(drop=True)
    daily["gap"] = daily["date"].diff().dt.days.fillna(1).astype(int)
    daily["block_id"] = (daily["gap"] != 1).cumsum()

    candidates: list[GraphWindow] = []
    for _, block in daily.groupby("block_id"):
        block_days = len(block)
        if block_days < min_days:
            continue
        block_dates = block["date"].tolist()
        counts = traffic[traffic["date"].isin(block_dates)].groupby(["segment_id", "direction"]).size() / 24
        complete_nodes = int((counts == block_days).sum())
        score = int(complete_nodes * block_days)
        candidates.append(
            GraphWindow(
                start_date=str(block["date"].min().date()),
                end_date=str(block["date"].max().date()),
                days=block_days,
                complete_node_count=complete_nodes,
                score=score,
            )
        )

    if not candidates:
        raise ValueError("No contiguous traffic window satisfies the minimum day requirement.")
    return sorted(
        candidates,
        key=lambda item: (item.score, item.complete_node_count, item.days, item.start_date),
        reverse=True,
    )[0]


def build_complete_window_panel(
    traffic_hourly_df: pd.DataFrame,
    node_catalog_df: pd.DataFrame,
    window: GraphWindow,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    start = pd.Timestamp(window.start_date)
    end = pd.Timestamp(window.end_date) + pd.Timedelta(hours=23)
    subset = traffic_hourly_df[
        (traffic_hourly_df["ts_hour"] >= start) & (traffic_hourly_df["ts_hour"] <= end)
    ].copy()
    subset["date"] = pd.to_datetime(subset["ts_hour"]).dt.normalize()

    counts = subset.groupby(["segment_id", "direction"]).size() / 24
    complete_keys = counts[counts == window.days].reset_index()[["segment_id", "direction"]]
    selected_nodes = node_catalog_df.merge(complete_keys, on=["segment_id", "direction"], how="inner").copy()
    selected_nodes = selected_nodes.sort_values("node_index").reset_index(drop=True)
    selected_nodes["window_node_index"] = selected_nodes.index.astype(int)

    subset = subset.merge(
        selected_nodes[["segment_id", "direction", "window_node_index", "node_key"]],
        on=["segment_id", "direction"],
        how="inner",
    )
    panel = (
        subset.pivot_table(index="ts_hour", columns="window_node_index", values="volume", aggfunc="first")
        .sort_index()
        .sort_index(axis=1)
    )
    if panel.isna().any().any():
        raise ValueError("Selected graph window panel is not complete.")
    panel.columns = [f"node_{int(col)}" for col in panel.columns]
    panel = panel.reset_index()
    return selected_nodes, panel


def select_best_relaxed_window(
    traffic_hourly_df: pd.DataFrame,
    *,
    min_days: int = 14,
    min_presence_ratio: float = 0.5,
) -> GraphWindow:
    traffic = traffic_hourly_df.copy()
    traffic["date"] = pd.to_datetime(traffic["ts_hour"]).dt.normalize()
    daily = traffic.groupby("date").size().reset_index(name="rows").sort_values("date").reset_index(drop=True)
    daily["gap"] = daily["date"].diff().dt.days.fillna(1).astype(int)
    daily["block_id"] = (daily["gap"] != 1).cumsum()

    candidates: list[GraphWindow] = []
    for _, block in daily.groupby("block_id"):
        block_days = len(block)
        if block_days < min_days:
            continue
        block_dates = block["date"].tolist()
        coverage = (
            traffic[traffic["date"].isin(block_dates)].groupby(["segment_id", "direction"]).size() / 24
        )
        kept = coverage[coverage >= block_days * min_presence_ratio]
        if kept.empty:
            continue
        avg_presence_ratio = float((kept / block_days).mean())
        candidates.append(
            GraphWindow(
                start_date=str(block["date"].min().date()),
                end_date=str(block["date"].max().date()),
                days=block_days,
                complete_node_count=int(len(kept)),
                score=int(len(kept) * block_days * avg_presence_ratio),
                avg_presence_ratio=avg_presence_ratio,
            )
        )

    if not candidates:
        raise ValueError("No relaxed traffic window satisfies the configured coverage requirement.")
    return sorted(
        candidates,
        key=lambda item: (item.score, item.complete_node_count, item.days, item.avg_presence_ratio, item.start_date),
        reverse=True,
    )[0]


def _build_hourly_panel(
    subset: pd.DataFrame,
    selected_nodes: pd.DataFrame,
) -> pd.DataFrame:
    subset = subset.merge(
        selected_nodes[["segment_id", "direction", "window_node_index", "node_key"]],
        on=["segment_id", "direction"],
        how="inner",
    )
    panel = (
        subset.pivot_table(index="ts_hour", columns="window_node_index", values="volume", aggfunc="first")
        .sort_index()
        .sort_index(axis=1)
    )
    panel.columns = [f"node_{int(col)}" for col in panel.columns]
    return panel


def _impute_panel_values(panel: pd.DataFrame) -> pd.DataFrame:
    frame = panel.copy()
    hour_of_day = frame.index.hour

    for column in frame.columns:
        series = frame[column]
        hour_medians = series.groupby(hour_of_day).transform("median")
        frame[column] = series.fillna(hour_medians)
        frame[column] = frame[column].fillna(series.median())

    global_hour_medians = frame.groupby(hour_of_day).transform("median")
    frame = frame.fillna(global_hour_medians)
    global_median = float(np.nanmedian(frame.to_numpy(dtype=float)))
    frame = frame.fillna(global_median)
    return frame


def build_relaxed_window_panel(
    traffic_hourly_df: pd.DataFrame,
    node_catalog_df: pd.DataFrame,
    window: GraphWindow,
    *,
    min_presence_ratio: float = 0.5,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    start = pd.Timestamp(window.start_date)
    end = pd.Timestamp(window.end_date) + pd.Timedelta(hours=23)
    subset = traffic_hourly_df[
        (traffic_hourly_df["ts_hour"] >= start) & (traffic_hourly_df["ts_hour"] <= end)
    ].copy()
    subset["date"] = pd.to_datetime(subset["ts_hour"]).dt.normalize()

    coverage = (subset.groupby(["segment_id", "direction"]).size() / 24).rename("days_present").reset_index()
    coverage["coverage_ratio"] = coverage["days_present"] / window.days
    selected_keys = coverage[coverage["coverage_ratio"] >= min_presence_ratio][
        ["segment_id", "direction", "days_present", "coverage_ratio"]
    ]
    selected_nodes = node_catalog_df.merge(selected_keys, on=["segment_id", "direction"], how="inner").copy()
    selected_nodes = selected_nodes.sort_values("node_index").reset_index(drop=True)
    selected_nodes["window_node_index"] = selected_nodes.index.astype(int)

    full_index = pd.date_range(start=start, end=end, freq="h")
    raw_panel = _build_hourly_panel(subset, selected_nodes).reindex(full_index)
    mask_panel = raw_panel.notna().astype("int8")
    imputed_panel = _impute_panel_values(raw_panel)

    raw_node_columns = [column for column in raw_panel.columns if column.startswith("node_")]
    selected_nodes["observed_hours"] = mask_panel[raw_node_columns].sum(axis=0).to_numpy()
    selected_nodes["expected_hours"] = len(full_index)
    selected_nodes["coverage_ratio_hours"] = selected_nodes["observed_hours"] / selected_nodes["expected_hours"]

    mask_panel = mask_panel.reset_index().rename(columns={"index": "ts_hour"})
    imputed_panel = imputed_panel.reset_index().rename(columns={"index": "ts_hour"})
    return selected_nodes, imputed_panel, mask_panel


def filter_edges_for_window(
    edge_df: pd.DataFrame,
    selected_nodes_df: pd.DataFrame,
) -> pd.DataFrame:
    remap = selected_nodes_df.set_index("node_index")["window_node_index"].to_dict()
    mask = edge_df["src_node_index"].isin(remap) & edge_df["dst_node_index"].isin(remap)
    filtered = edge_df[mask].copy()
    filtered["src_window_node_index"] = filtered["src_node_index"].map(remap)
    filtered["dst_window_node_index"] = filtered["dst_node_index"].map(remap)
    return filtered.sort_values(["src_window_node_index", "dst_window_node_index"]).reset_index(drop=True)


def _merge_window_edge_sets(edge_frames: list[pd.DataFrame]) -> pd.DataFrame:
    merged = pd.concat(edge_frames, ignore_index=True)
    if merged.empty:
        return merged
    edge_type_priority = {
        "self_loop": 0,
        "same_segment_opposite_direction": 1,
        "same_segment_multi_direction": 2,
        "shared_endpoint": 3,
        "roadway_continuation": 4,
        "two_hop_topology": 5,
        "training_similarity": 6,
    }
    merged["edge_type_priority"] = merged["edge_type"].map(edge_type_priority).fillna(99)
    merged = (
        merged.sort_values(
            ["src_window_node_index", "dst_window_node_index", "weight", "edge_type_priority"],
            ascending=[True, True, False, True],
        )
        .drop_duplicates(subset=["src_window_node_index", "dst_window_node_index"], keep="first")
        .drop(columns=["edge_type_priority"])
        .reset_index(drop=True)
    )
    return merged


def build_roadway_continuation_edges(selected_nodes_df: pd.DataFrame) -> pd.DataFrame:
    nodes = selected_nodes_df.copy()
    nodes["roadway_name_norm"] = nodes["roadway_name"].map(normalize_street_label)
    nodes["from_street_norm"] = nodes["from_street"].map(normalize_street_label)
    nodes["to_street_norm"] = nodes["to_street"].map(normalize_street_label)
    nodes["direction_norm"] = nodes["normalized_direction"].fillna(nodes["direction"])

    edge_rows: list[dict[str, Any]] = []
    for _, group in nodes.groupby(["roadway_name_norm", "direction_norm", "primary_borough"]):
        if len(group) < 2:
            continue
        records = group.to_dict("records")
        for left, right in combinations(records, 2):
            continuation = (
                left["to_street_norm"]
                and right["from_street_norm"]
                and left["to_street_norm"] == right["from_street_norm"]
            ) or (
                right["to_street_norm"]
                and left["from_street_norm"]
                and right["to_street_norm"] == left["from_street_norm"]
            )
            if continuation:
                edge_rows.extend(
                    [
                        {
                            "src_window_node_index": int(left["window_node_index"]),
                            "dst_window_node_index": int(right["window_node_index"]),
                            "weight": 0.45,
                            "edge_type": "roadway_continuation",
                        },
                        {
                            "src_window_node_index": int(right["window_node_index"]),
                            "dst_window_node_index": int(left["window_node_index"]),
                            "weight": 0.45,
                            "edge_type": "roadway_continuation",
                        },
                    ]
                )
    return pd.DataFrame(edge_rows)


def build_two_hop_topology_edges(window_edges_df: pd.DataFrame) -> pd.DataFrame:
    if window_edges_df.empty:
        return pd.DataFrame()
    graph = nx.Graph()
    topology_edges = window_edges_df[
        window_edges_df["edge_type"].isin(["shared_endpoint", "roadway_continuation"])
    ]
    graph.add_edges_from(
        topology_edges[["src_window_node_index", "dst_window_node_index"]].itertuples(index=False, name=None)
    )
    edge_rows: list[dict[str, Any]] = []
    for node in graph.nodes:
        neighbors = set(graph.neighbors(node))
        two_hop = set()
        for neighbor in neighbors:
            two_hop.update(graph.neighbors(neighbor))
        two_hop.discard(node)
        two_hop.difference_update(neighbors)
        for target in sorted(two_hop):
            if node < target:
                edge_rows.extend(
                    [
                        {
                            "src_window_node_index": int(node),
                            "dst_window_node_index": int(target),
                            "weight": 0.25,
                            "edge_type": "two_hop_topology",
                        },
                        {
                            "src_window_node_index": int(target),
                            "dst_window_node_index": int(node),
                            "weight": 0.25,
                            "edge_type": "two_hop_topology",
                        },
                    ]
                )
    return pd.DataFrame(edge_rows)


def enrich_window_edges(
    base_window_edges_df: pd.DataFrame,
    selected_nodes_df: pd.DataFrame,
) -> pd.DataFrame:
    roadway_edges = build_roadway_continuation_edges(selected_nodes_df)
    preliminary = _merge_window_edge_sets([base_window_edges_df, roadway_edges])
    two_hop_edges = build_two_hop_topology_edges(preliminary)
    return _merge_window_edge_sets([preliminary, two_hop_edges])


def build_similarity_edges(
    panel_df: pd.DataFrame,
    *,
    train_ratio: float = 0.7,
    corr_threshold: float = 0.9,
    top_k: int = 2,
) -> pd.DataFrame:
    value_frame = panel_df.drop(columns=["ts_hour"]).copy()
    if value_frame.empty:
        return pd.DataFrame()
    train_end = max(int(len(value_frame) * train_ratio), 2)
    corr = value_frame.iloc[:train_end].corr()

    edge_rows: list[dict[str, Any]] = []
    for column in corr.columns:
        column_idx = int(column.replace("node_", ""))
        ranked = corr[column].drop(labels=[column]).dropna()
        ranked = ranked[ranked >= corr_threshold].sort_values(ascending=False).head(top_k)
        for other_column, score in ranked.items():
            other_idx = int(other_column.replace("node_", ""))
            edge_rows.append(
                {
                    "src_window_node_index": column_idx,
                    "dst_window_node_index": other_idx,
                    "weight": float(score),
                    "edge_type": "training_similarity",
                }
            )
    return pd.DataFrame(edge_rows)


def summarize_graph_connectivity(
    node_catalog_df: pd.DataFrame,
    edge_df: pd.DataFrame,
    *,
    node_column: str,
    src_column: str,
    dst_column: str,
) -> dict[str, Any]:
    graph = nx.Graph()
    graph.add_nodes_from(node_catalog_df[node_column].tolist())
    graph.add_edges_from(edge_df[[src_column, dst_column]].itertuples(index=False, name=None))

    components = list(nx.connected_components(graph))
    component_sizes = sorted((len(component) for component in components), reverse=True)
    degree_values = [degree for _, degree in graph.degree()]
    return {
        "node_count": int(graph.number_of_nodes()),
        "edge_count_undirected": int(graph.number_of_edges()),
        "component_count": int(nx.number_connected_components(graph)),
        "largest_component_size": int(component_sizes[0]) if component_sizes else 0,
        "isolated_node_count": int(sum(1 for degree in degree_values if degree == 0)),
        "mean_degree": float(sum(degree_values) / len(degree_values)) if degree_values else 0.0,
    }
