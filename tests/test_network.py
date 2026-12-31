from pathlib import Path

import networkx as nx
import pandas as pd
import pytest

from howitdelays.network import _build_graph, _directed_global_efficiency, _network_state, _resilience_curve


def _small_graph() -> nx.DiGraph:
    airports = pd.DataFrame(
        {
            "iata": ["AAA", "BBB", "CCC", "DDD"],
            "airport_name": ["A", "B", "C", "D"],
            "latitude_deg": [1.0, 2.0, 3.0, 4.0],
            "longitude_deg": [10.0, 20.0, 30.0, 40.0],
        }
    )
    edges = pd.DataFrame(
        {"origin_iata": ["AAA", "BBB", "AAA"], "dest_iata": ["BBB", "CCC", "CCC"], "flight_count": [10, 8, 3]}
    )
    return _build_graph(airports, edges)


def test_build_graph_preserves_isolates_and_directed_weights():
    graph = _small_graph()

    assert graph.number_of_nodes() == 4
    assert graph.number_of_edges() == 3
    assert graph["AAA"]["BBB"]["weight"] == 10
    assert graph["AAA"]["BBB"]["distance"] == pytest.approx(0.1)
    assert graph.in_degree("AAA") == 0
    assert graph.out_degree("AAA") == 2
    assert graph.degree("DDD") == 0


def test_graph_rejects_unknown_airports_and_non_positive_weights():
    airports = pd.DataFrame({"iata": ["AAA"], "airport_name": ["A"], "latitude_deg": [1], "longitude_deg": [2]})
    unknown = pd.DataFrame({"origin_iata": ["AAA"], "dest_iata": ["BBB"], "flight_count": [1]})
    with pytest.raises(ValueError, match="absent from dimension"):
        _build_graph(airports, unknown)
    bad_weight = pd.DataFrame({"origin_iata": ["AAA"], "dest_iata": ["AAA"], "flight_count": [0]})
    with pytest.raises(ValueError, match="positive"):
        _build_graph(airports, bad_weight)


def test_directed_efficiency_and_largest_weak_component_are_explicit():
    graph = _small_graph()

    largest, fraction, efficiency = _network_state(graph)

    assert largest == 3
    assert fraction == pytest.approx(0.75)
    # Reachable directed pairs: A->B, A->C, B->C at hop distances 1, 1, 1.
    assert _directed_global_efficiency(graph) == pytest.approx(3 / 12)
    assert efficiency == pytest.approx(0.25)
    graph.remove_node("DDD")
    largest, fraction, _ = _network_state(graph, initial_node_count=4)
    assert largest == 3
    assert fraction == pytest.approx(0.75)


def test_resilience_curve_is_reproducible_and_keeps_metric_definitions():
    graph = _small_graph()
    first = _resilience_curve(graph, ["AAA", "BBB", "CCC", "DDD"], "attack", [0, 50, 100])
    second = _resilience_curve(graph, ["AAA", "BBB", "CCC", "DDD"], "attack", [0, 50, 100])

    assert first == second
    assert [row["removed_fraction_pct"] for row in first] == [0, 50, 100]
    assert first[0]["largest_weak_component_airports"] == 3
    assert first[-1]["remaining_airports"] == 0
    assert first[-1]["directed_global_efficiency"] == 0
    assert first[-1]["largest_weak_component_fraction"] == 0
