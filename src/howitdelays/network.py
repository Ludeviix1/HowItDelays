"""Build airport-network metrics and structural resilience comparisons."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Iterable

import duckdb
import matplotlib.pyplot as plt
from matplotlib import font_manager
import networkx as nx
import pandas as pd


def _build_graph(airports: pd.DataFrame, edges: pd.DataFrame) -> nx.DiGraph:
    """Build a directed graph while retaining airports with no observed flights."""
    required_airports = {"iata", "airport_name", "latitude_deg", "longitude_deg"}
    required_edges = {"origin_iata", "dest_iata", "flight_count"}
    if missing := required_airports - set(airports.columns):
        raise ValueError(f"Airport table is missing columns: {sorted(missing)}")
    if missing := required_edges - set(edges.columns):
        raise ValueError(f"Edge table is missing columns: {sorted(missing)}")

    graph = nx.DiGraph()
    for row in airports.itertuples(index=False):
        graph.add_node(
            str(row.iata),
            airport_name=getattr(row, "airport_name", None),
            latitude=getattr(row, "latitude_deg", None),
            longitude=getattr(row, "longitude_deg", None),
        )
    for row in edges.itertuples(index=False):
        origin, destination, count = str(row.origin_iata), str(row.dest_iata), int(row.flight_count)
        if origin not in graph or destination not in graph:
            raise ValueError(f"Flight edge references airport absent from dimension: {origin}->{destination}")
        if count <= 0:
            raise ValueError("Flight-count edge weights must be positive")
        if origin == destination:
            continue
        graph.add_edge(origin, destination, weight=count, distance=1.0 / count)
    return graph


def _directed_global_efficiency(graph: nx.DiGraph) -> float:
    """Mean inverse directed hop distance over ordered pairs of active nodes."""
    node_count = graph.number_of_nodes()
    if node_count < 2:
        return 0.0
    efficiency_sum = 0.0
    for source, distances in nx.all_pairs_shortest_path_length(graph):
        efficiency_sum += sum(1.0 / distance for target, distance in distances.items() if target != source)
    return efficiency_sum / (node_count * (node_count - 1))


def _network_state(
    graph: nx.DiGraph, initial_node_count: int | None = None
) -> tuple[int, float, float]:
    node_count = graph.number_of_nodes()
    if node_count == 0:
        return 0, 0.0, 0.0
    denominator = initial_node_count if initial_node_count is not None else node_count
    if denominator < 1:
        raise ValueError("initial_node_count must be positive")
    largest = max((len(component) for component in nx.weakly_connected_components(graph)), default=0)
    return largest, largest / denominator, _directed_global_efficiency(graph)


def _resilience_curve(
    graph: nx.DiGraph,
    airport_order: Iterable[str],
    strategy: str,
    checkpoints: list[int],
) -> list[dict[str, float | int | str]]:
    working = graph.copy()
    initial_node_count = working.number_of_nodes()
    ordered = [node for node in airport_order if node in working]
    rows = []
    checkpoints_by_removed = {round(len(ordered) * pct / 100): pct for pct in checkpoints}

    def record(removed: int, pct: int) -> None:
        largest, largest_fraction, efficiency = _network_state(working, initial_node_count)
        rows.append(
            {
                "strategy": strategy,
                "removed_airports": removed,
                "removed_fraction_pct": pct,
                "remaining_airports": working.number_of_nodes(),
                "largest_weak_component_airports": largest,
                "largest_weak_component_fraction": largest_fraction,
                "directed_global_efficiency": efficiency,
            }
        )

    record(0, 0)
    remove_count = 0
    for target in sorted(checkpoints_by_removed):
        while remove_count < target and ordered:
            working.remove_node(ordered[remove_count])
            remove_count += 1
        pct = checkpoints_by_removed[target]
        if pct != 0:
            record(remove_count, pct)
    return rows


def _plot_network(graph: nx.DiGraph, output_path: Path) -> None:
    """Draw airport locations and a readable subset of the densest route map."""
    valid_nodes = [
        node
        for node, attrs in graph.nodes(data=True)
        if attrs.get("latitude") is not None and attrs.get("longitude") is not None
    ]
    positions = {
        node: (float(graph.nodes[node]["longitude"]), float(graph.nodes[node]["latitude"]))
        for node in valid_nodes
    }
    for font_name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "WenQuanYi Zen Hei"):
        try:
            font_manager.findfont(font_name, fallback_to_default=False)
        except ValueError:
            continue
        plt.rcParams["font.family"] = [font_name]
        break
    plt.rcParams["axes.unicode_minus"] = False
    figure, axis = plt.subplots(figsize=(15, 9), constrained_layout=True)
    weights = [data["weight"] for _, _, data in graph.edges(data=True)]
    threshold = sorted(weights)[max(0, math.ceil(0.98 * len(weights)) - 1)] if weights else 0
    shown_edges = [(u, v) for u, v, data in graph.edges(data=True) if data["weight"] >= threshold]
    for origin, destination in shown_edges:
        if origin in positions and destination in positions:
            x1, y1 = positions[origin]
            x2, y2 = positions[destination]
            axis.plot([x1, x2], [y1, y2], color="#6688aa", alpha=0.16, linewidth=0.65, zorder=1)

    strengths = {node: graph.in_degree(node, weight="weight") + graph.out_degree(node, weight="weight") for node in valid_nodes}
    max_strength = max(strengths.values(), default=1) or 1
    for node in valid_nodes:
        x, y = positions[node]
        axis.scatter(x, y, s=14 + 100 * strengths[node] / max_strength, color="#d06b35", alpha=0.76, zorder=2)
    labels = sorted(valid_nodes, key=lambda node: strengths[node], reverse=True)[:12]
    for node in labels:
        x, y = positions[node]
        axis.annotate(node, (x, y), xytext=(3, 3), textcoords="offset points", fontsize=8, zorder=3)
    axis.set(
        title="美国机场有向航班网络（仅显示航班量最高约 2% 的航线）",
        xlabel="经度（°）",
        ylabel="纬度（°）",
    )
    axis.grid(alpha=0.2)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def run_airport_network(
    processed_dir: Path,
    output_dir: Path,
    random_repeats: int = 100,
    seed: int = 42,
) -> dict:
    """Generate Step 6 airport graph metrics and removal sensitivity curves."""
    if random_repeats < 1:
        raise ValueError("random_repeats must be at least 1")
    processed_dir = Path(processed_dir)
    output_dir = Path(output_dir)
    airport_path = processed_dir / "dim_airports.parquet"
    flights_path = processed_dir / "flights_model.parquet"
    if not airport_path.is_file() or not flights_path.is_file():
        raise FileNotFoundError("Step 6 requires dim_airports.parquet and flights_model.parquet")

    airports = pd.read_parquet(airport_path, columns=["iata", "airport_name", "latitude_deg", "longitude_deg"])
    conn = duckdb.connect(":memory:")
    conn.execute("SET threads TO 4")
    conn.execute("SET memory_limit='2GB'")
    literal = str(flights_path.resolve()).replace("'", "''").replace("\\", "/")
    edges = conn.execute(
        "SELECT origin_iata, dest_iata, COUNT(*)::BIGINT AS flight_count "
        f"FROM read_parquet('{literal}') "
        "WHERE origin_iata IS NOT NULL AND dest_iata IS NOT NULL "
        "GROUP BY origin_iata, dest_iata ORDER BY origin_iata, dest_iata"
    ).fetchdf()
    flight_rows = int(conn.execute(f"SELECT COUNT(*) FROM read_parquet('{literal}')").fetchone()[0])
    conn.close()
    graph = _build_graph(airports, edges)
    weighted_betweenness = nx.betweenness_centrality(graph, weight="distance", normalized=True)

    node_rows = []
    for node, attrs in graph.nodes(data=True):
        node_rows.append(
            {
                "iata": node,
                "airport_name": attrs.get("airport_name"),
                "in_degree": graph.in_degree(node),
                "out_degree": graph.out_degree(node),
                "in_strength_flights": graph.in_degree(node, weight="weight"),
                "out_strength_flights": graph.out_degree(node, weight="weight"),
                "total_strength_flights": graph.in_degree(node, weight="weight") + graph.out_degree(node, weight="weight"),
                "weighted_betweenness": weighted_betweenness[node],
            }
        )
    node_metrics = pd.DataFrame(node_rows).sort_values(
        ["total_strength_flights", "iata"], ascending=[False, True], ignore_index=True
    )
    edge_summary = edges.rename(columns={"flight_count": "flight_count_weight"})
    edge_summary["weight_definition"] = "number of eligible flight records for directed origin_iata -> dest_iata"

    checkpoints = list(range(0, 101, 10))
    centrality_order = sorted(graph.nodes, key=lambda node: (-weighted_betweenness[node], node))
    resilience_rows = _resilience_curve(graph, centrality_order, "weighted_betweenness_priority", checkpoints)
    initial = sorted(graph.nodes)
    random_rows = []
    for repeat in range(random_repeats):
        repeat_seed = seed + repeat
        order = initial.copy()
        random.Random(repeat_seed).shuffle(order)
        for row in _resilience_curve(graph, order, f"random_{repeat + 1:03d}", checkpoints):
            row["repeat"] = repeat + 1
            row["repeat_seed"] = repeat_seed
            random_rows.append(row)
            resilience_rows.append(row)
    resilience = pd.DataFrame(resilience_rows)
    random_summary = (
        resilience[resilience.strategy.str.startswith("random_")]
        .groupby(["removed_airports", "removed_fraction_pct"], as_index=False)
        .agg(
            random_lcc_fraction_mean=("largest_weak_component_fraction", "mean"),
            random_lcc_fraction_std=("largest_weak_component_fraction", "std"),
            random_efficiency_mean=("directed_global_efficiency", "mean"),
            random_efficiency_std=("directed_global_efficiency", "std"),
            random_lcc_fraction_ci95_half_width=(
                "largest_weak_component_fraction",
                lambda values: 1.96 * values.std(ddof=1) / math.sqrt(values.count())
                if values.count() > 1
                else 0.0,
            ),
            random_efficiency_ci95_half_width=(
                "directed_global_efficiency",
                lambda values: 1.96 * values.std(ddof=1) / math.sqrt(values.count())
                if values.count() > 1
                else 0.0,
            ),
        )
    )
    attack = resilience[resilience.strategy == "weighted_betweenness_priority"].copy()
    curve = attack.merge(random_summary, on=["removed_airports", "removed_fraction_pct"], how="left")
    curve = curve.drop(columns=["repeat", "repeat_seed"], errors="ignore")
    curve.loc[curve.removed_fraction_pct == 0, "random_lcc_fraction_std"] = curve.loc[curve.removed_fraction_pct == 0, "random_lcc_fraction_std"].fillna(0)
    curve.loc[curve.removed_fraction_pct == 0, "random_efficiency_std"] = curve.loc[curve.removed_fraction_pct == 0, "random_efficiency_std"].fillna(0)
    for metric in ("random_lcc_fraction", "random_efficiency"):
        curve[f"{metric}_ci95_low"] = (
            curve[f"{metric}_mean"] - curve[f"{metric}_ci95_half_width"]
        ).clip(lower=0)
        curve[f"{metric}_ci95_high"] = (
            curve[f"{metric}_mean"] + curve[f"{metric}_ci95_half_width"]
        ).clip(upper=1)

    metrics_dir = output_dir / "metrics"
    network_dir = output_dir / "network"
    figures_dir = output_dir / "figures"
    for directory in (metrics_dir, network_dir, figures_dir):
        directory.mkdir(parents=True, exist_ok=True)
    node_path = network_dir / "airport_node_metrics.csv"
    edge_path = network_dir / "airport_edge_summary.csv"
    curve_path = network_dir / "airport_resilience_curve.csv"
    figure_path = figures_dir / "step6_airport_network.png"
    report_path = metrics_dir / "step6_network_report.json"
    random_runs_path = network_dir / "airport_random_removal_runs.csv"
    node_metrics.to_csv(node_path, index=False, encoding="utf-8-sig")
    edge_summary.to_csv(edge_path, index=False, encoding="utf-8-sig")
    curve.to_csv(curve_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(random_rows).to_csv(random_runs_path, index=False, encoding="utf-8-sig")
    _plot_network(graph, figure_path)

    baseline_largest, baseline_lcc_ratio, baseline_efficiency = _network_state(graph)
    report = {
        "step": "Step 6 airport network analysis",
        "source_rows": flight_rows,
        "node_count": graph.number_of_nodes(),
        "directed_edge_count": graph.number_of_edges(),
        "total_edge_weight": int(edge_summary.flight_count_weight.sum()),
        "baseline_largest_weak_component_airports": baseline_largest,
        "baseline_largest_weak_component_ratio": baseline_lcc_ratio,
        "baseline_directed_global_efficiency": baseline_efficiency,
        "validation": {
            "node_count_matches_airport_dimension": graph.number_of_nodes() == len(airports),
            "edge_weight_sum_matches_flight_rows": int(edge_summary.flight_count_weight.sum()) == flight_rows,
            "no_self_loops": nx.number_of_selfloops(graph) == 0,
            "sum_total_strength_equals_twice_edge_weight": int(node_metrics.total_strength_flights.sum()) == 2 * int(edge_summary.flight_count_weight.sum()),
            "all_curves_have_zero_remaining_ratio_at_100_percent": bool((curve.loc[curve.removed_fraction_pct == 100, "largest_weak_component_fraction"] == 0).all()),
            "all_curves_have_zero_efficiency_at_100_percent": bool((curve.loc[curve.removed_fraction_pct == 100, "directed_global_efficiency"] == 0).all()),
            "curve_contains_no_missing_values": bool(not curve.isna().any().any()),
        },
        "edge_direction": "origin_iata -> dest_iata",
        "edge_weight": "number of eligible flight records in flights_model.parquet for each directed airport pair",
        "isolated_airports": sorted(node for node in graph if graph.degree(node) == 0),
        "centrality_attack_order": "descending directed weighted betweenness, with distance=1/flight_count; static ordering from the original graph",
        "largest_component": "largest weakly connected component; ratio uses the fixed initial airport count",
        "directed_global_efficiency": "sum(1/d_ij) / (N_remaining * (N_remaining - 1)) over ordered pairs using directed unweighted hop distance; unreachable pairs contribute zero and N_remaining < 2 gives zero",
        "random_removal": {
            "repeats": random_repeats,
            "seed": seed,
            "repeat_seeds": [seed + repeat for repeat in range(random_repeats)],
            "sampling": "uniform node permutation without replacement",
            "summary_interval": "normal-approximation 95% confidence interval",
            "checkpoints_pct": checkpoints,
        },
        "outputs": {
            "node_metrics": str(node_path),
            "edge_summary": str(edge_path),
            "resilience_curve": str(curve_path),
            "random_removal_runs": str(random_runs_path),
            "network_figure": str(figure_path),
        },
        "caveats": [
            "This is a structural sensitivity simulation on aggregated historical flight counts, not a prediction of real disruptions or operational consequences.",
            "The plotted map displays only approximately the top 2% of directed routes by flight count for readability; the edge CSV includes all routes.",
            "Weighted betweenness uses inverse flight count as route distance; removal order is fixed from the original graph and is not recalculated after removals.",
            "Random-removal confidence intervals summarize sampled removal orders and do not represent uncertainty in real-world disruptions.",
        ],
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
